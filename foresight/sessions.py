"""Trading-session integrity for US NASDAQ-listed daily equity research."""
from __future__ import annotations

import pandas as pd
import pandas_market_calendars as mcal


def sessions(start, end):
    calendar = mcal.get_calendar("NASDAQ")
    return calendar.valid_days(start_date=start, end_date=end).tz_localize(None)


def validate_sessions(prices):
    if prices.empty:
        raise ValueError("No price observations")
    dates = pd.to_datetime(prices.date)
    if dates.isna().any() or (dates != dates.dt.normalize()).any():
        raise ValueError("Expected normalized exchange-session dates")
    if prices.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate equity sessions")
    expected = sessions(dates.min(), dates.max())
    for symbol, g in prices.groupby("symbol", sort=False):
        observed = pd.DatetimeIndex(g.date).sort_values()
        required = expected[(expected >= observed[0]) & (expected <= observed[-1])]
        if not observed.equals(required):
            missing = required.difference(observed)
            extra = observed.difference(required)
            raise ValueError(f"{symbol}: invalid session coverage; missing={list(missing[:5])}, extra={list(extra[:5])}")
    return expected


def target_session(date, horizon):
    date = pd.Timestamp(date).normalize()
    # A generous buffer covers weekends, holidays and unexpected closures
    # listed in the installed exchange calendar.
    future = sessions(date, date + pd.Timedelta(days=3*horizon+30))
    if len(future) <= horizon or future[0] != date:
        raise ValueError("Invalid origin or insufficient calendar range")
    return future[horizon]


def latest_completed(now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("now must have timezone")
    cal = mcal.get_calendar("NASDAQ")
    schedule = cal.schedule(start_date=now.date()-pd.Timedelta(days=15), end_date=now.date())
    completed = schedule.loc[schedule.market_close <= now]
    return pd.Timestamp(completed.index[-1]).normalize()

def origin_window_open(origin, now=None):
    """After the origin close but before the next session opens."""
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("now must have timezone")
    origin=pd.Timestamp(origin).normalize()
    cal=mcal.get_calendar("NASDAQ")
    schedule=cal.schedule(start_date=origin,end_date=origin+pd.Timedelta(days=15))
    if len(schedule)<2 or pd.Timestamp(schedule.index[0]).normalize()!=origin:
        return False
    return bool(schedule.iloc[0].market_close<=now<schedule.iloc[1].market_open)
