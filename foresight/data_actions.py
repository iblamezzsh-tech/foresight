"""Explicit raw-price total return policy. Never assume a vendor's basis."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd


def total_returns(values, actions, coverage):
    """Daily gross return from unadjusted close, split and cash distributions.

    Coverage must explicitly attest raw close basis and action coverage for
    every session in the window. Cash is per post-split share; coincident
    split/dividend is rejected to avoid an ambiguous convention.
    An action on the first session does not affect subsequent holding returns.
    """
    if len(values)<2 or values.isna().any() or (values<=0).any():
        return None,"missing_price_window"
    required={"raw_close","corporate_actions"}
    if coverage.empty:
        return None,"action_coverage_unknown"
    c=coverage.pivot(index="effective_on",columns="metric",values="value")
    if not required.issubset(c) or not (c.reindex(values.index)[sorted(required)]==1).all().all():
        return None,"action_coverage_unknown"
    if not actions.empty and not set(actions.effective_on).issubset(values.index):
        return None,"non_session_action_review_required"
    if actions.empty:
        split=pd.Series(1.,index=values.index)
        cash=pd.Series(0.,index=values.index)
    else:
        a=actions.pivot(index="effective_on",columns="metric",values="value").reindex(values.index)
        split=a["split_ratio"].fillna(1.) if "split_ratio" in a else pd.Series(1.,index=values.index)
        cash=a["cash_dividend"].fillna(0.) if "cash_dividend" in a else pd.Series(0.,index=values.index)
    if ((split.iloc[1:]!=1)&(cash.iloc[1:]!=0)).any():
        return None,"ambiguous_same_day_action"
    gross=(split*(values+cash)/values.shift(1)).iloc[1:]
    if not np.isfinite(gross).all() or (gross<=0).any():
        return None,"invalid_adjusted_return"
    if ((gross-1).abs()>.5).any():
        return None,"large_move_review_required"
    return gross-1,"ok"


def summarize(returns):
    return {**{"ret"+str(n):float((1+returns.iloc[-n:]).prod()-1) for n in (1,3,5,20,60)},
            "vol20":float(returns.tail(20).std())}
