# Design

## Question

Do simple automated strategies beat holding an index after trading costs, in US stocks and in crypto? The project answers it with a backtest and, from 2026-10-01, a live paper record. Fake money only: no brokerage connection, no order API, no secrets in the repo.

## Accounts

Eight accounts, each starting at $400. A bot "wins" only if it beats its market's buy-and-hold benchmark after costs. The two equal-weight accounts (added 2026-10-07, starting 2026-10-01 like the other benchmarks) ask a second question: does a bot beat simply owning the whole universe?

| Account | Universe | Engine |
|---|---|---|
| `tournament_stocks` / `tournament_crypto` (retired 2026-11-16) | 30 US stocks and ETFs / 6 coins | Strategy tournament |
| `ml_stocks` / `ml_crypto` | same | Gradient-boosted trees |
| `bench_spy` / `bench_btc` | SPY / BTC | Buy and hold |
| `bench_eq_stocks` / `bench_eq_crypto` | same 30 names / same 6 coins | Every name bought in equal amounts on the first live day, never rebalanced |

## Retired accounts (2026-11-16)

On 2026-11-16 Aneesh retired every crypto account. His words: "retire all crypto bots, i do not want to invest in crypto anymore at all." `tournament_crypto`, `ml_crypto`, `bench_btc` and `bench_eq_crypto` are retired from that date; the two crypto benchmarks only existed to measure the crypto accounts, so they go too. The stock accounts and their rules are unchanged, and so is `CRYPTO_GATE`.

- **Declared in `config.RETIRED`** (account to date and cause). From its date an account is never stepped again (`live.run`), and a market whose accounts have all retired is not downloaded at all (`scripts/run_daily.py`), so the nightly run fetches no crypto prices and computes no crypto engine or ML model. A missing crypto download is not recorded as a skip.
- **Frozen, not sold.** The record ends at the account's last mark: the last close it was valued at before the retirement took effect, with whatever it held then (`last_date` in the summary says which day). No sale is recorded, because a sale needs a price after retirement and that day is never fetched; bankruptcy, by contrast, sells at the next open because the market is still being fetched. On 2026-11-15 the two crypto bots held only cash (the Bitcoin trend gate had them out), so for them frozen and sold are the same; the two benchmarks keep their coins at their last marks.
- **Kept, not deleted.** The accounts stay in `engines.ACCOUNTS` and in every published file, because live records are append-only. `summary.json` and the site feed carry `retired` (date), `retired_cause` and `last_date` for every account (null while trading). A retired account publishes no `targets` and no `return_30d`, so no weekly seat can rank or copy it. Its challengers end, and the review cannot start new ones on it.

## Engines

Every engine is a function from price history to a table of target weights (dates x tickers). Keeping engines pure is what makes look-ahead testable: run the engine on data truncated at day *t* and the row for *t* must not change.

**Strategy tournament** (`strategies.py`, `tournament.py`)

- Momentum: the top names by 3-month return, skipping the latest week (the short-term reversal effect).
- Mean reversion: buy when 5-day RSI falls below 30, sell once it recovers above 50.
- Trend: hold names above their 50-day average while the 50-day is above the 200-day.
- On the first trading day of each month, capital moves toward the strategies with the best trailing 63-day Sharpe ratio. Each keeps a 10% floor so none is switched off by one bad quarter.

**ML model** (`features.py`, `ml.py`)

- Nine features per asset per day, all from data up to that close: 1, 5, 20 and 60-day returns, 20-day volatility, 14-day RSI, distance from the 50 and 200-day averages, volume change.
- Label: whether the open-to-open return from *t+1* to *t+2* is positive, which is exactly the holding period of a decision made at the close of *t*.
- scikit-learn `HistGradientBoostingClassifier`, retrained every week on an expanding window. The last training row is two trading days before the retrain date, because its label needs those two opens. A logistic regression is fitted alongside as a baseline and only reported.
- Holds up to the top N names whose predicted probability is above 0.55, equal weight.

## Self-tuning layer (2026-10-05)

Each engine's rules are one point in a small menu of settings (`variants.py`), and every menu entry is a full table of target weights, so it can be scored as a shadow account on the same prices. The layer (`selftune.py`) scores every entry on its trailing WINDOW (126 trading days) return after costs, where the daily return of weights decided at close *t* is their open *t+1* to open *t+2* return less the cost rate times the turnover from the previous row. It moves to the leader only when the leader is ahead of the current choice by MARGIN (2%, log return over the window). The review runs every night; on the 2018 to 2026 prices it changed settings every 3 to 11 weeks.

- **ML menu (38):** the original re-rank rule (top N above 55% odds, re-ranked daily); an entry line in {52, 55, 58, 62}% with an exit line 0, 3 or 7 points below it and a minimum hold of 1, 5 or 10 days; and cash. The band rule enters when the odds pass the entry line and keeps the name until the odds fall below the exit line and the hold is served.
- **Tournament menu (37):** the original rules (monthly, 63-day lookback, gross scoring); and the original, slower and faster strategy settings crossed with a 21, 63, 126 or 252 day lookback and monthly, weekly or daily re-weighting, scored net of each strategy's own costs.
- **Purity:** both the variants and the layer are functions of price history, so the truncation tests apply to the self-tuned engines as they did to the fixed ones. Live, the ML odds are computed from WARMUP (252 trading days) before the live start so the first live choice rests on a real shadow record; the first live choice is therefore path-dependent and may differ from the backtest's choice on the same date.
- **Record:** `results/live/settings.csv` holds every change (date, account, variant, description, reason). The live equity and trade records are never recomputed.
- **Backtest and controls:** `scripts/backtest.py` simulates each tuned account and, from the same menu, its original fixed rules (`*_fixed`). `scripts/controls.py` adds the bars a tuned result must clear: the universe held at equal weight from day one, and the model's odds shuffled across names each day through the same menu and layer (five runs).
- **Why the three numbers are fixed:** the window, margin and menus were set before any result was seen, so the layer itself is not tuned on the test period. Changing them after seeing results would turn the backtest into a fit.

## Review-written challengers (2026-10-29)

Every bot's trades are reviewed each night; a defect is fixed in code with a test, and a change of strategy goes into `results/live/challengers.json` as a challenger (`challengers.py`), written in the menus' own parameters, at most two active per account. The menu layer's trailing window would judge a setting written after seeing the losses on the very days its author studied, so a challenger has no past: it starts from a copy of its account's book at the close of the day it was added, trades its own targets on the same prices and costs from the next day, and its state and daily equity (`results/live/challengers.csv`) begin there. Since 2026-11-05 (the loss replay rule) the bar is: after at least 20 trading days of its own, one that leads the live account by more than 25% in return per dollar over exactly those days, with at least a 90% chance of being better by a fixed-seed bootstrap of its daily return gaps, takes over through the settings log, and from then on the account follows it instead of the menu layer; one 25% behind after 20 days, or short of the bar after 120, is retired. The version it replaced runs on as a shadow, and if the adopted one trails it by 25% over its next 30 days the account goes back to it. One change at a time per account. The earlier bar was a 2% log-return lead after 30 days.

- **Refused:** an entry that sets cash, costs, slippage, sizing, the universe or the gate, names a setting the menus do not vary, starts before its account's last recorded day (that would be a backfill), or would make a third active challenger. The reason is kept in `state.json` and printed by the run; `python -m paper_trader.challengers` checks the file before it is committed.
- **Fixed once started:** the run keeps its own copy of each challenger's setting, so a later edit to the file does not change it; the review can only withdraw it (status `retired`).

## Crypto trend gate (2026-10-25)

After three live weeks the crypto tournament (-9.7%) and ML (-13.2%) accounts trailed Bitcoin held (-3.6%), tracking the equal-weight coin basket (-10%) down. Their worst backtest years were the same failure at scale: holding alt coins through the 2018 and 2022 bear markets. From 2026-10-25 both hold coins only while Bitcoin is in an uptrend (`config.CRYPTO_GATE`): in after a close 3% above its 100-day average, out to cash after a close 3% below it. The gate multiplies the tuned weights after the self-tuning layer has chosen, so the layer's scoring is unchanged, and it is a function of closes alone, so the truncation tests cover it (`tests/test_gate.py`).

- **How it was picked:** 100 and 50 days were tied on 2018-2021 Sharpe for the ML account; 100 days with a 3% band had the higher return, and the 50-day gate failed out of sample on the tournament (-4%). Every 100 to 200 day setting beat no gate on 2022 to Sep 2026 for both engines.
- **2022 to Sep 2026, after costs:** ML -11% ungated, +181% gated; tournament -51% ungated, +8% gated; Bitcoin held +77%; the six coins at equal weight +24%.
- **What it does not do:** it would not have changed October 2026 (Bitcoin stayed above its 100-day average), and in 2024 it trailed holding. It was chosen after the live losses were seen, so the live record from Oct 26 is its real test.

## Simulation

- A decision at the close of *t* fills at the open of *t+1* (`simulate.py`).
- Costs on every trade: 0.05% slippage for stocks; for crypto a 0.25% fee (Alpaca's tier-one taker fee) plus 0.05% slippage since 2026-10-07, and 0.5% plus 0.05% before that. Fractional units allowed. The fee is a constant read when each day is filled, so changing it affects later fills only; the stored trades and balances of earlier days are never recomputed.
- Rebalancing skips trades smaller than 1% of equity (and never under $1), so the account doesn't pay costs to chase rounding.
- A ticker with no usable price that day is left alone and valued at its last close.

## Backtest and live run

- Backtest: walk-forward, 2018-01-01 to 2026-09-30, with history from 2015 for warm-up. Prices are frozen in `results/backtest/` because Yahoo's adjusted prices drift by about 1e-6 between downloads, which was enough to move the ML result by hundreds of dollars.
- Live: GitHub Actions runs `scripts/run_daily.py` every evening. It fetches prices (yfinance, with Coinbase's public candles as the crypto fallback), drops today's still-forming candle, steps each account through any new complete days, and rebuilds the page. A market whose data is missing or stale is skipped for the day and the reason recorded; it never trades on stale data. Re-running on the same data changes nothing.

## Tests

`pytest` covers: no look-ahead in every engine (truncation), fills at the next open, a round trip losing exactly the modelled costs, cash never going negative, the benchmark trading once, the ML training cutoff, and a stale market being skipped. CI runs lint and tests on every push; the daily run also runs the tests before trading.

## Known limits

- **Survivorship bias:** the universe is today's large names, which flatters every backtest here.
- **Tournament scoring ignores costs:** strategies are ranked on gross returns, so a high-turnover strategy is slightly overrated.
- **Sharpe ratios use no risk-free rate**, and crypto annualises over 365 days, stocks over 252.
- **Strategy breadth:** mean reversion and trend can hold more than N names; weights shrink rather than the list being cut.
- **ML turnover:** the original daily re-ranking turned over about 57% of the stock account a day, and costs decided its result; the self-tuning layer's band and hold entries are that experiment, and most of their backtest gain is the fees they save.
- **Self-tuning is fragile:** the result moves a lot with the layer's own window and margin, three of the four tuned accounts fell short of holding their universe at equal weight (ML crypto ended above a five-coin hold), and a shuffled-picks control reproduces much of the stock result. The live record, with its change log, is the only evidence that counts.

## Market hours: regular sessions only (2026-11-30)

From 6 December 2026 US stocks trade an overnight session, 9 PM to 4 AM New York, Sunday night to Friday night, on
Nasdaq, NYSE Arca, Cboe EDGX, MEMX and 24X. The official session, its auctions and the official open and close stay
9:30 AM to 4 PM. This system decides on daily closes and fills at the next official open, so its rules do not change.

What could change is how a price source stamps the new hours. Two checks keep a night's trading out of the record:

- `data.complete_days` keeps days strictly before the run's UTC date. The run fires at 04:17 UTC, 11:17 PM New York,
  when the overnight session is two hours old; its trades carry the next trade date, which is the run's UTC date, so
  that candle is dropped as still forming. This was already true and is now pinned by a test.
- `data.regular_days` (new) leaves out a stock row dated on a weekend, and judges any new row whose volume is under
  10% of its 20-day median. The thinnest real day in the stored history, 2015 to 2026, was a half day at 26%. On a
  market holiday (NYSE's list, 2026 to 2028) a thin row is a night session and is dropped. On any other weekday it
  may be a real day whose volume has not arrived, so the night stops in front of it and that day and the days after
  it wait; skipping it would leave a hole in the stored record for good. Only days newer than the stored history are
  judged. A left-out row is never traded on or stored, the run prints it, and `summary.json` lists it under
  `live.dropped_days`. If a thin trading day never arrives whole, the stock accounts stop getting new days and the
  stale check and the watchdog flag it.

Not checked by code: whether a source ever folds night trades into a weekday's open or close. Yahoo's daily candles
have left out the pre-market and after-hours sessions for years; the first runs after 6 December are the evidence.
The default is the owner's to change: trading the night session would need a night price source and rules for it.
