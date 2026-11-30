import importlib.util
from pathlib import Path

from paper_trader import engines

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("run_daily", ROOT / "scripts" / "run_daily.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_carries_each_accounts_next_weights(tmp_path, monkeypatch):
    rd = _load()
    monkeypatch.setattr(rd, "LIVE", tmp_path)
    name = next(iter(engines.ACCOUNTS))
    states = {name: {"pending": {"SPY": 0.6, "QQQ": 0.0, "TLT": 0.123456}, "bankrupt": None}}
    out = rd.live_summary([], states)
    assert out["accounts"][name]["targets"] == {"SPY": 0.6, "TLT": 0.1235}
    other = next(n for n in engines.ACCOUNTS if n != name)
    assert out["accounts"][other]["targets"] == {}


def test_a_night_trades_on_finished_regular_sessions_only():
    # Monday 04:17 UTC under the 23-hour day: a row dated Sunday (the night session, stamped by calendar date) and a
    # row dated today (the next trade date, still forming) both stay out; Friday is the last day traded on.
    import pandas as pd

    from paper_trader.data import Panel
    from tests.conftest import make_panel

    rd = _load()
    p = make_panel(n_days=40, freq="B")
    friday = p.dates[p.dates.dayofweek == 4].max()
    p = p.truncate(friday)
    sunday, monday = friday + pd.Timedelta(days=2), friday + pd.Timedelta(days=3)
    frames = []
    for f in (p.open, p.close, p.volume):
        f = f.copy()
        f.loc[sunday] = f.iloc[-1]
        f.loc[monday] = f.iloc[-1]
        frames.append(f)
    out, dropped = rd.usable_days(Panel(*frames), "stocks", monday)
    assert out.dates.max() == friday
    assert dropped == [f"{sunday.date()}: dated on a weekend"]
    # Coins trade every day: the same rows are a finished Sunday and a forming Monday.
    out, dropped = rd.usable_days(Panel(*frames), "crypto", monday)
    assert out.dates.max() == sunday and dropped == []


def test_a_night_judges_only_days_newer_than_its_stored_prices():
    import pandas as pd

    from paper_trader.data import Panel
    from tests.conftest import make_panel

    rd = _load()
    p = make_panel(n_days=40, freq="B")
    odd = Panel(p.open, p.close, p.volume.copy())
    odd.volume.loc[p.dates[30]] = odd.volume.loc[p.dates[30]] * 0.02
    today = p.dates.max() + pd.Timedelta(days=1)
    out, notes = rd.usable_days(
        odd, "stocks", today, stored=Panel(p.open.iloc[:36], p.close.iloc[:36], p.volume.iloc[:36])
    )
    assert notes == [] and out.dates.max() == p.dates.max()
    out, notes = rd.usable_days(odd, "stocks", today, stored=None)
    assert out.dates.max() == p.dates[29] and len(notes) == 1
