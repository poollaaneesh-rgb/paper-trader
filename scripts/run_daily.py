"""Nightly live paper-trading run (GitHub Actions, about 9 PM Arizona). Fake money only."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_trader import challengers, data, decisions, engines, live, metrics, report
from paper_trader.config import DATA_START, LIVE_START, MARKETS, START_CASH

RES = ROOT / "results"
LIVE = RES / "live"


def _append(path: Path, rows: list[dict]):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def settings_summary() -> dict:
    """Each account's current setting and the log of changes, from results/live/settings.csv."""
    path = LIVE / "settings.csv"
    if not path.exists():
        return {"current": {}, "changes": []}
    rows = pd.read_csv(path).sort_values("date")
    current = {
        r["account"]: {"variant": r["variant"], "description": r["description"], "since": r["date"]}
        for r in rows.to_dict("records")
    }
    return {"current": current, "changes": rows.iloc[::-1].head(20).to_dict("records")}


def markets_to_fetch(today) -> list[str]:
    """The markets with an account still trading; a market whose accounts have all retired is not downloaded."""
    return [k for k in MARKETS if not engines.market_retired(k, today)]


def usable_days(panel, market: str, today, stored=None):
    """What a night may trade on: finished days only, and for stocks regular sessions only (data.regular_days).

    `stored` is the price history already kept from earlier nights; only days after its last one are judged.
    """
    after = stored.dates.max() if stored is not None and not stored.close.empty else None
    return data.regular_days(data.complete_days(panel, today), market, after=after)


def live_summary(skips, states: dict | None = None, today=None) -> dict:
    eq = pd.read_csv(LIVE / "equity.csv", parse_dates=["date"]) if (LIVE / "equity.csv").exists() else None
    tr = pd.read_csv(LIVE / "trades.csv") if (LIVE / "trades.csv").exists() else pd.DataFrame()
    out = {"phase": "live paper", "start": LIVE_START, "start_cash": START_CASH, "accounts": {}, "skips": skips}
    out["settings"] = settings_summary()
    today = pd.Timestamp.now(tz="UTC").tz_localize(None) if today is None else pd.Timestamp(today)
    for name, (mkey, kind) in engines.ACCOUNTS.items():
        series = eq[eq.account == name].set_index("date")["equity"] if eq is not None else pd.Series(dtype=float)
        trades = tr[tr.account == name] if len(tr) else pd.DataFrame(columns=["realized_pnl"])
        s = metrics.summary(series, trades, 252 if mkey == "stocks" else 365, START_CASH)
        s.update({"market": mkey, "engine": kind, "bankrupt": (states or {}).get(name, {}).get("bankrupt")})
        s["return_30d"] = metrics.trailing_return(series)
        # The weights it holds from the next open, so the live account can copy it when it holds the seat.
        pending = (states or {}).get(name, {}).get("pending") or {}
        s["targets"] = {t: round(float(w), 4) for t, w in pending.items() if w and w > 0}
        # A retired account keeps its final values; it holds no weights and has no 30-day return for a seat to rank.
        gone = engines.retirement(name, today)
        s["retired"] = gone["date"] if gone else None
        s["retired_cause"] = gone["cause"] if gone else None
        s["last_date"] = series.index.max().date().isoformat() if len(series) else None
        if gone:
            s["targets"], s["return_30d"] = {}, None
        out["accounts"][name] = s
    return out


def main():
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    LIVE.mkdir(parents=True, exist_ok=True)
    state_path = LIVE / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else live.init_state()
    panels, splits, dropped_days = {}, {}, {}
    for k, m in MARKETS.items():
        if k not in markets_to_fetch(today):
            print(f"{k}: every account has retired; no prices fetched")
            continue
        # The days already used are kept as first downloaded (see data.freeze); only new days are added.
        path = LIVE / f"prices_{k}.csv"
        raw, scale = data.load_frozen(path)
        try:
            fresh, dropped_days[k] = usable_days(data.fetch(m, DATA_START), k, today, stored=raw)
            for line in dropped_days[k]:
                print(f"{k}: not a regular session, left out: {line}")
        except Exception as exc:  # a failed source skips that market; it never trades on bad data
            print(f"{k}: fetch failed: {exc}")
            panels[k] = None
            continue
        _, raw, scale, splits[k] = data.freeze(fresh, raw, scale)
        data.save_frozen(path, raw, scale)
        # Trade on the prices as stored (a CSV round trip moves the last digit), so a replay reads exactly them.
        stored, scale = data.load_frozen(path)
        panels[k] = data._scaled(stored, scale)
        if splits[k]:
            print(f"{k}: split detected: {splits[k]}")
    live.apply_splits(state, splits, today)
    # Challengers written by the nightly review; a broken file starts no new ones, and those running carry on.
    book_path = LIVE / "challengers.json"
    try:
        entries = challengers.load(book_path)
    except ValueError as exc:
        print(f"challengers.json unreadable, no new challengers tonight: {exc}")
        entries = None
    book = challengers.Book(entries or [])
    decision_rows: list[dict] = []
    state, eq_rows, trade_rows, setting_rows = live.run(state, panels, today, book=book, decisions=decision_rows)
    code = decisions.code_version(ROOT)
    decided_at = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    for r in decision_rows:
        r["code"] = code
        r["decided_at"] = decided_at
    _append(LIVE / "equity.csv", eq_rows)
    _append(LIVE / "trades.csv", trade_rows)
    _append(LIVE / "settings.csv", setting_rows)
    _append(LIVE / "challengers.csv", book.rows)
    if decision_rows:
        decisions.widen(LIVE / "decisions.csv")  # rows written before 2026-11-12 get the record fields, blank
    _append(LIVE / "decisions.csv", [{c: r.get(c, "") for c in decisions.FIELDS} for r in decision_rows])
    if entries is not None and book.sync(state):
        challengers.save(book_path, book.entries)
    for line in book.events:
        print(line)
    state_path.write_text(json.dumps(state, indent=2, default=str))
    backtest = json.loads((RES / "backtest" / "summary.json").read_text())
    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"),
        "live": {
            **live_summary(state["skips"], state["accounts"], today),
            "challengers": challengers.summary(state),
            # Price rows left out tonight because they were not a regular stock session; empty on a normal night.
            "dropped_days": {k: v for k, v in dropped_days.items() if v},
        },
        "backtest": backtest,
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    report.build(RES, ROOT / "site")
    print(
        f"processed {len(eq_rows)} account-days, {len(trade_rows)} trades, {len(setting_rows)} setting changes, "
        f"{len(book.rows)} challenger-days"
    )


if __name__ == "__main__":
    main()
