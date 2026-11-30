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
    """The panel with one more row at `date`: the last row's prices, and an ordinary day's volume times the scale."""
    date = pd.Timestamp(date)

    def add(frame, row):
        out = frame.copy()
        out.loc[date] = row
        return out.sort_index()

    return Panel(
        add(p.open, p.open.iloc[-1]), add(p.close, p.close.iloc[-1]), add(p.volume, p.volume.median() * scale_volume)
    )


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


def _ending(end, n_days=40):
    """A stock panel whose last business day is `end`."""
    p = make_panel(n_days=n_days, freq="B")
    days = pd.bdate_range(end=end, periods=n_days)
    return Panel(*(f.set_axis(days) for f in (p.open, p.close, p.volume)))


def test_regular_days_drops_a_market_holiday_that_carries_a_night_sessions_volume():
    # Christmas Day 2026 is a Friday. A source that builds a candle from its night session alone gives it a few
    # percent of a normal day's shares. The thinnest real day in the stored history (a half day) had 26%.
    p = _ending("2026-12-24")
    after = _with_row(_with_row(p, "2026-12-25", scale_volume=0.03), "2026-12-28")
    out, dropped = regular_days(after, "stocks")
    assert pd.Timestamp("2026-12-25") not in out.dates
    assert out.dates.max() == pd.Timestamp("2026-12-28") and len(out.close) == len(p.close) + 1  # Monday stays
    assert len(dropped) == 1 and dropped[0].startswith("2026-12-25: a market holiday; volume is ")


def test_regular_days_waits_at_a_thin_trading_day_until_it_arrives_whole():
    # A thin candle on a day the exchange was open may be a real day whose volume has not arrived. Dropping it and
    # trading the next day would leave a hole in the record for good, so the night stops in front of it.
    p = _ending("2026-12-08")
    thin = pd.Timestamp("2026-12-09")
    first_night = _with_row(p, thin, scale_volume=0.02)
    out, notes = regular_days(first_night, "stocks")
    assert out.dates.max() == pd.Timestamp("2026-12-08")
    assert len(notes) == 1 and notes[0].startswith("2026-12-09: volume is ") and "until it arrives whole" in notes[0]
    # The second night: the day after has arrived, and the thin day is still thin. Nothing past it is used.
    second_night = _with_row(first_night, "2026-12-10")
    out, notes = regular_days(second_night, "stocks")
    assert out.dates.max() == pd.Timestamp("2026-12-08") and len(notes) == 1
    # The third night it arrives whole: both days come through, in order.
    whole = Panel(second_night.open, second_night.close, second_night.volume.copy())
    whole.volume.loc[thin] = whole.volume.loc[pd.Timestamp("2026-12-08")]
    out, notes = regular_days(whole, "stocks")
    assert notes == [] and list(out.dates[-3:]) == list(pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10"]))


def test_regular_days_judges_only_days_newer_than_the_stored_history():
    # Days already in the stored record are kept as first seen (data.freeze); a thin candle among them, however it
    # got there, must not stop every night after it.
    p = _ending("2026-12-08")
    old = p.dates[30]
    odd = Panel(p.open, p.close, p.volume.copy())
    odd.volume.loc[old] = odd.volume.loc[old] * 0.02
    out, notes = regular_days(odd, "stocks", after=p.dates[35])
    assert notes == [] and out.dates.equals(p.dates)
    out, notes = regular_days(odd, "stocks")  # with nothing stored yet, every day is new
    assert out.dates.max() == p.dates[29] and len(notes) == 1


def test_regular_days_keeps_a_half_day_and_waits_past_the_end_of_its_calendar():
    p = _stock_panel()
    half = p.dates.max() + pd.offsets.BDay(1)
    kept, dropped = regular_days(_with_row(p, half, scale_volume=0.3), "stocks")
    assert dropped == [] and kept.dates.max() == half
    # A thin New Year's Day in 2030 is beyond the holiday list (2026 to 2028): it waits like any other weekday.
    late = _ending("2029-12-31")
    out, notes = regular_days(_with_row(late, "2030-01-01", scale_volume=0.02), "stocks")
    assert out.dates.max() == pd.Timestamp("2029-12-31") and "until it arrives whole" in notes[0]


def test_regular_days_needs_history_before_it_judges_volume_and_never_touches_crypto():
    short = _stock_panel(n_days=10)
    day = short.dates.max() + pd.offsets.BDay(1)
    out, dropped = regular_days(_with_row(short, day, scale_volume=0.01), "stocks")
    assert dropped == [] and out.dates.max() == day
    coins = make_panel(n_days=40, freq="D")  # coins trade every day of the week
    out, dropped = regular_days(coins, "crypto")
    assert dropped == [] and out.close.equals(coins.close)
