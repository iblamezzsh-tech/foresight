"""Explicit same-session market context. Context instruments are never targets."""
import numpy as np
import pandas as pd

PREFIX="CTX:"
SUPPORTED=("QQQ","SPY","TLT","HYG","SMH","IWM","XLE","XLF","XLV")

def split_context(prices):
    mask=prices.symbol.str.startswith(PREFIX)
    context=prices.loc[mask].copy()
    targets=prices.loc[~mask].copy()
    if targets.empty:
        raise ValueError("At least one forecast target is required")
    if not context.empty:
        names=set(context.symbol.str[len(PREFIX):])
        if not names.issubset(SUPPORTED):
            raise ValueError("Unknown context instrument")
    return targets,context

def add_context(frame,context):
    cols=[]
    for symbol,g in context.groupby("symbol",sort=True):
        name=symbol[len(PREFIX):].lower()
        g=g.sort_values("date")
        close=g.close
        r=close.pct_change(fill_method=None)
        values=pd.DataFrame({"date":g.date,
          f"ctx_{name}_ret1":r,
          f"ctx_{name}_ret3":close.pct_change(3,fill_method=None),
          f"ctx_{name}_ret5":close.pct_change(5,fill_method=None),
          f"ctx_{name}_ret20":close.pct_change(20,fill_method=None),
          f"ctx_{name}_vol20":r.rolling(20).std()})
        # Match exact origin only. Never forward-fill missing sessions.
        new=[c for c in values if c!="date"]
        frame=frame.merge(values,on="date",how="left",validate="many_to_one",sort=False)
        cols.extend(new)
    if "ctx_qqq_ret1" in frame:
        frame["relative_qqq_ret1"]=frame.ret1-frame.ctx_qqq_ret1
        frame["relative_qqq_ret3"]=frame.ret3-frame.ctx_qqq_ret3
        frame["relative_qqq_ret20"]=frame.ret20-frame.ctx_qqq_ret20
        cols.extend(["relative_qqq_ret1","relative_qqq_ret3","relative_qqq_ret20"])
    if {"ctx_hyg_ret5","ctx_tlt_ret5"}.issubset(frame):
        frame["ctx_credit_duration_proxy"]=frame.ctx_hyg_ret5-frame.ctx_tlt_ret5
        cols.append("ctx_credit_duration_proxy")
    if {"ctx_smh_ret5","ctx_spy_ret5"}.issubset(frame):
        frame["ctx_semiconductor_relative"]=frame.ctx_smh_ret5-frame.ctx_spy_ret5
        cols.append("ctx_semiconductor_relative")
    return frame,cols

def context_complete(frame,cols):
    required=[c for c in cols if c.startswith("ctx_") and c.endswith("_ret1")]
    if not required:
        return pd.Series(True,index=frame.index)
    return frame[required].notna().all(axis=1)
