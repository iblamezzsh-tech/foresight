"""Explicit observation-time contract for historical and live forecasts."""
import pandas as pd
import pandas_market_calendars as mcal
from .sessions import origin_window_open

def observation_cutoff(origin,requested=None):
    day=pd.Timestamp(origin).normalize()
    schedule=mcal.get_calendar("NASDAQ").schedule(start_date=day,end_date=day)
    if schedule.empty:raise ValueError("Origin is not an exchange session")
    close=schedule.market_close.iloc[0]
    if requested is None:
        # Historical default is the session close, not today's wall clock.
        return close
    t=pd.Timestamp(requested)
    if t.tzinfo is None:raise ValueError("Observation cutoff requires timezone")
    if t>pd.Timestamp.now(tz="UTC") or not origin_window_open(day,t):
        raise ValueError("Observation cutoff outside completed origin window")
    return t.tz_convert("UTC")
