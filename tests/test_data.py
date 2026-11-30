import pandas as pd

from paper_trader.data import Panel, complete_days, regular_days
from tests.conftest import make_panel


def test_complete_days_drops_today_and_later():
    p = make_panel(n_days=10, freq="D")
    today = p.close.index[7]
    out = complete_days(p, today)
    assert out.close.index.max() == p.close.index[6]
    assert len(out.open) == 7


# From 6 December 2026 US stocks trade an overnight session, 9 PM to 4 AM New York, Sunday night to Friday night.
# The official session and its open and close do not move. These tests pin what the nightly run does with a price
# source that starts counting those hours: only regular-session days are trading days.


def _stock_panel(n_days=40):
    return make_panel(n_days=n_days, freq="B")  # 2020-01-01 is a Wednesday; business days only


def _with_row(p, date, scale_volume=1.0):
    """The panel with one more row at `date`, copied from its last row, its volume scaled."""
    date = pd.Timestamp(date)

    def add(frame, k=1.0):
        out = frame.copy()
        out.loc[date] = frame.iloc[-1] * k
        return out.sort_index()

    return Panel(add(p.open), add(p.close), add(p.volume, scale_volume))


def test_complete_days_drops_the_bar_an_overnight_session_starts():
    # The run fires at 04:17 UTC, 11:17 PM New York the evening before: the overnight session has been trading for
    # two hours and its trades carry the next trade date, which is today's UTC date. That bar is still forming.
    p = _stock_panel()
    today = p.dates.max() + pd.offsets.BDay(1)
    forming = _with_row(p, today, scale_volume=0.02)
    out = complete_days(forming, today)
    assert out.dates.max() == p.dates.max()
    assert len(out.close) == len(p.close)


def test_regular_days_leaves_ordinary_trading_days_alone():
    p = _stock_panel()
    out, dropped = regular_days(p, "stocks")
    assert dropped == []
    assert out.close.equals(p.close) and out.open.equals(p.open) and out.volume.equals(p.volume)


def test_regular_days_drops_a_row_dated_on_a_weekend():
    # A source that stamps Sunday night's session with Sunday's date: the run on Monday at 04:17 UTC would otherwise
    # take it for a finished trading day and trade on it.
    p = _stock_panel()
    sunday = p.dates.max() + pd.offsets.Week(weekday=6)
    assert sunday.dayofweek == 6
    out, dropped = regular_days(_with_row(p, sunday), "stocks")
    assert out.dates.equals(p.dates)
    assert dropped == [f"{sunday.date()}: dated on a weekend"]


def test_regular_days_drops_a_weekday_row_with_only_a_night_sessions_volume():
    # A market holiday on a weekday, or any day a source builds from the overnight session alone: a few percent of a
    # normal day's shares. The thinnest real day in the stored history (a half day) had 26% of the usual volume.
    p = _stock_panel()
    holiday = p.dates.max() + pd.offsets.BDay(1)
    out, dropped = regular_days(_with_row(p, holiday, scale_volume=0.03), "stocks")
    assert out.dates.equals(p.dates)
    assert len(dropped) == 1 and dropped[0].startswith(f"{holiday.date()}: volume is ")


def test_regular_days_keeps_a_half_day_and_the_days_after_a_dropped_one():
    p = _stock_panel()
    half = p.dates.max() + pd.offsets.BDay(1)
    kept, dropped = regular_days(_with_row(p, half, scale_volume=0.3), "stocks")
    assert dropped == [] and kept.dates.max() == half
    # A thin row in the middle is dropped and the real days after it stay.
    thin = p.dates[30]
    mid = Panel(p.open, p.close, p.volume.copy())
    mid.volume.loc[thin] = mid.volume.loc[thin] * 0.02
    out, dropped = regular_days(mid, "stocks")
    assert thin not in out.dates and len(out.close) == len(p.close) - 1 and len(dropped) == 1


def test_regular_days_needs_history_before_it_judges_volume_and_never_touches_crypto():
    short = _stock_panel(n_days=10)
    day = short.dates.max() + pd.offsets.BDay(1)
    out, dropped = regular_days(_with_row(short, day, scale_volume=0.01), "stocks")
    assert dropped == [] and out.dates.max() == day
    coins = make_panel(n_days=40, freq="D")  # coins trade every day of the week
    out, dropped = regular_days(coins, "crypto")
    assert dropped == [] and out.close.equals(coins.close)
