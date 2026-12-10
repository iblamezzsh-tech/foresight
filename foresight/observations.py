"""Optional OHLC observations and trailing intraday structure; no future data."""
import numpy as np
import pandas as pd

OHLC=("open","high","low")
BAR_FEATURES=("overnight_gap","intraday_return","range_pct","close_location",
              "range_ratio5_20","gap_mean5","intraday_mean5","range_vol20",
              "gap_reversal","intraday_pressure3")

def validate_bars(frame):
    present=[c for c in OHLC if c in frame]
    if not present:
        return frame
    if len(present)!=len(OHLC):
        raise ValueError("Provide all of open, high and low or none")
    frame=frame.copy()
    for c in OHLC:
        frame[c]=pd.to_numeric(frame[c],errors="raise")
    values=frame[list(OHLC)+["close"]]
    if not np.isfinite(values).all().all() or (values<=0).any().any():
        raise ValueError("Invalid OHLC values")
    tol=1e-7*frame.high
    if ((frame.low>frame[["open","close"]].min(axis=1)+tol) |
        (frame.high<frame[["open","close"]].max(axis=1)-tol) |
        (frame.high<frame.low)).any():
        raise ValueError("Inconsistent OHLC bar")
    return frame

def add_bar_features(frame):
    if not all(c in frame for c in OHLC):
        return frame,[]
    frame=validate_bars(frame)
    g=frame.groupby("symbol",sort=False)
    prev=g.close.shift(1)
    frame["overnight_gap"]=frame.open/prev-1
    frame["intraday_return"]=frame.close/frame.open-1
    frame["range_pct"]=(frame.high-frame.low)/frame.open
    frame["close_location"]=(frame.close-frame.low)/(frame.high-frame.low).replace(0,np.nan)
    g=frame.groupby("symbol",sort=False)
    frame["range_ratio5_20"]=g.range_pct.transform(lambda x:x.rolling(5).mean()/x.rolling(20).mean().replace(0,np.nan))
    frame["gap_mean5"]=g.overnight_gap.transform(lambda x:x.rolling(5).mean())
    frame["intraday_mean5"]=g.intraday_return.transform(lambda x:x.rolling(5).mean())
    frame["range_vol20"]=g.range_pct.transform(lambda x:x.rolling(20).std())
    frame["gap_reversal"]=frame.overnight_gap*frame.intraday_return
    frame["intraday_pressure3"]=(frame.intraday_return*frame.close_location).groupby(frame.symbol).transform(lambda x:x.rolling(3).mean())
    return frame,list(BAR_FEATURES)
