"""Observed raw-price/action reconciliation for revised adjusted prices."""
from contextlib import closing
import numpy as np
import pandas as pd
from .data_actions import total_returns
from .sessions import sessions, origin_window_open

def read(store,contract,symbol,start,end,cutoff):
    providers=contract.get("providers",{})
    args={"start":start,"end":end,"instruments":[contract["mapping"][symbol]],"mode":"observed"}
    with closing(store.w.connect()) as db:
        db.execute("BEGIN")
        db.execute("SELECT COUNT(*) FROM record_batches").fetchone()
        p=store.asof(contract["provider"],cutoff,kind="price",_connection=db,**args)
        a=store.asof(providers.get("action",contract["provider"]),cutoff,kind="action",_connection=db,**args)
        c=store.asof(providers.get("coverage",contract["provider"]),cutoff,kind="coverage",_connection=db,**args)
    p=p.loc[p.metric=="close"]
    if p.empty or not (p.unit=="USD").all():raise ValueError("Missing raw USD close")
    dates=[x.date().isoformat() for x in sessions(start,end)]
    values=p.set_index("effective_on").value.reindex(dates).astype(float)
    if c.empty:raise ValueError("Missing raw/action coverage")
    cv=c.pivot(index="effective_on",columns="metric",values="value")
    keys=["raw_close","corporate_actions"]
    if not set(keys).issubset(cv) or not (cv.reindex(dates)[keys]==1).all().all():
        raise ValueError("Incomplete raw/action coverage")
    if not np.isfinite(values).all() or (values<=0).any():raise ValueError("Invalid raw price coverage")
    return values,a,c,sorted(set(p.row_sha)|set(a.row_sha)|set(c.row_sha))

def capture(store,contract,symbol,origin,cutoff):
    if contract["price_policy"]!="raw_total_return" or not origin_window_open(origin,cutoff):
        raise ValueError("Raw reference requires declared basis and valid origin")
    p,_,_,lineage=read(store,contract,symbol,origin,origin,cutoff)
    return {"raw_close":float(p.iloc[0]),"cutoff":pd.Timestamp(cutoff).isoformat(),
            "contract":contract,"lineage":lineage}

def reconcile(store,reference,symbol,origin,target,cutoff,revised_origin,revised_target):
    contract=reference["contract"]
    if capture(store,contract,symbol,origin,reference["cutoff"])!=reference:
        raise ValueError("Original raw reference does not reproduce")
    p,a,c,lineage=read(store,contract,symbol,origin,target,cutoff)
    if not np.isclose(p.iloc[0],reference["raw_close"],rtol=1e-8,atol=1e-10):
        raise ValueError("Raw origin revision requires review")
    returns,status=total_returns(p,a,c)
    if status!="ok":raise ValueError(status)
    raw=float((1+returns).prod()-1)
    adjusted=float(revised_target/revised_origin-1)
    if not np.isfinite(adjusted) or abs(raw-adjusted)>.001 or (raw>0)!=(adjusted>0):
        raise ValueError("Raw/action and adjusted return disagree")
    return adjusted,{"method":"same_vintage_adjusted_corroborated_by_raw_actions",
                     "raw_return":raw,"adjusted_return":adjusted,"cutoff":pd.Timestamp(cutoff).isoformat(),
                     "lineage":lineage,"certification":"provider_declared_not_independently_verified"}
