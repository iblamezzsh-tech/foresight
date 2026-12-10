"""Point-in-time input assembly without modifying the frozen model."""
from __future__ import annotations
import math

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from .data_intelligence import canonical,digest,csv_bytes,utc
from .data_records import RecordStore,identifier


def origins(start,end,delay_minutes=60):
    if not isinstance(delay_minutes,int) or not 0<=delay_minutes<=180:
        raise ValueError("Cutoff delay must be 0..180 minutes")
    cal=mcal.get_calendar("NASDAQ")
    s=cal.schedule(start_date=start,end_date=end)
    if s.empty: raise ValueError("No market sessions")
    return [(d.date().isoformat(),utc(close+pd.Timedelta(minutes=delay_minutes)))
            for d,close in zip(s.index,s.market_close)]


def _latest(f):
    if f.empty: return {}
    return {k:g.iloc[-1] for k,g in f.sort_values("effective_on").groupby("metric")}


def feature_panel(store,provider,instruments,start,end,*,mode="observed",archive_cutoff=None,
                  delay_minutes=60,macro_instruments=(),max_macro_age_days=120,max_financial_age_days=150):
    """One causal feature row per explicit active instrument/session.
    No labels, no fabricated coverage, no automatic promotion.
    Close values must be vendor-consistent; corporate actions in the return
    window block price features unless a separate adjustment policy is proven.
    """
    ids=sorted(set(identifier(x) for x in instruments))
    macro=sorted(set(identifier(x) for x in macro_instruments))
    if not ids or len(ids)>100 or len(macro)>30 or set(ids)&set(macro):
        raise ValueError("Invalid feature scope")
    if not 1<=max_macro_age_days<=366 or not 1<=max_financial_age_days<=366:
        raise ValueError("Invalid freshness policies")
    times=origins(start,end,delay_minutes)
    if len(times)>2500: raise ValueError("Feature range exceeds 2500 sessions")
    cal=mcal.get_calendar("NASDAQ")
    history=cal.valid_days(start_date=pd.Timestamp(start)-pd.Timedelta(days=130),end_date=end)
    history=[d.date().isoformat() for d in history]
    rows=[]; reasons={}; batch_ids=set(); record_hashes=set()
    def count(k): reasons[k]=reasons.get(k,0)+1
    for day,cutoff in times:
        pos=history.index(day)
        window=history[max(0,pos-60):pos+1]
        kwargs={"mode":mode,"archive_cutoff":archive_cutoff}
        membership=store.asof(provider,cutoff,kind="membership",instruments=ids,**kwargs)
        prices=store.asof(provider,cutoff,kind="price",start=window[0],end=day,instruments=ids,**kwargs)
        actions=store.asof(provider,cutoff,kind="action",start=window[0],end=day,instruments=ids,**kwargs)
        financial=store.asof(provider,cutoff,kind="financial",instruments=ids,**kwargs)
        mf=store.asof(provider,cutoff,kind="macro",instruments=macro,**kwargs) if macro else pd.DataFrame()
        for f in (membership,prices,actions,financial,mf):
            if not f.empty:
                batch_ids.update(f.batch_id)
                record_hashes.update(f.row_sha)
        for instrument in ids:
            member=membership.loc[membership.instrument_id==instrument]
            if member.empty: count("membership_unknown");continue
            if member.sort_values("effective_on").iloc[-1].value!=1: count("inactive");continue
            p=prices.loc[(prices.instrument_id==instrument)&(prices.metric=="close")]
            values=p.set_index("effective_on").value.reindex(window).astype(float)
            observed=prices.loc[prices.instrument_id==instrument]
            bar=observed.pivot(index="effective_on",columns="metric",values="value")
            bar_error=False
            if {"open","high","low","close"}.issubset(bar.columns):
                complete=bar[["open","high","low","close"]].dropna()
                bar_error=bool(((complete.low>complete[["open","close"]].min(axis=1)) |
                    (complete.high<complete[["open","close"]].max(axis=1)) |
                    (complete.low>complete.high)).any())
            active_actions=actions.loc[actions.instrument_id==instrument]
            status="ok"
            if len(window)<61 or values.isna().any():
                status="missing_price_window"
            elif bar_error:
                status="inconsistent_ohlc"
            elif not active_actions.empty:
                status="corporate_action_review_required"
            elif (values.pct_change(fill_method=None).abs()>.5).any():
                status="large_move_review_required"
            row={"date":day,"instrument_id":instrument,"cutoff":cutoff,"price_status":status}
            if status=="ok":
                for lag in (1,3,5,20,60):
                    row["ret"+str(lag)]=float(values.iloc[-1]/values.iloc[-1-lag]-1)
                row["vol20"]=float(values.pct_change(fill_method=None).tail(20).std())
            else:
                count(status)
                for key in ("ret1","ret3","ret5","ret20","ret60","vol20"):row[key]=np.nan
            # Current fiscal period only; never combine different periods or
            # source accession IDs in derived ratios.
            f=financial.loc[financial.instrument_id==instrument]
            if not f.empty:
                period=f.effective_on.max()
                same=f.loc[f.effective_on==period]
                if (pd.Timestamp(day)-pd.Timestamp(period)).days<=max_financial_age_days:
                    metrics=_latest(same)
                    rev,profit=metrics.get("revenue"),metrics.get("net_income")
                    if rev is not None and profit is not None and rev.source_id==profit.source_id and rev.unit==profit.unit=="USD" and pd.notna(rev.value) and pd.notna(profit.value) and rev.value>0:
                        # An end date alone is not a fiscal interval. Require
                        # explicit start date in the common accession identity.
                        from datetime import date
                        try:
                            fiscal_start=date.fromisoformat(rev.source_id.rsplit(":",1)[1])
                            fiscal_end=date.fromisoformat(period)
                        except (IndexError,ValueError):
                            pass
                        else:
                            if 75<=(fiscal_end-fiscal_start).days<=105:
                                row["financial_margin"]=float(profit.value/rev.value)
            for mid in macro:
                m=mf.loc[mf.instrument_id==mid] if not mf.empty else mf
                for metric,record in _latest(m).items():
                    age=(pd.Timestamp(day)-pd.Timestamp(record.effective_on)).days
                    row["macro:"+mid+":"+metric]=float(record.value) if age<=max_macro_age_days and pd.notna(record.value) else np.nan
            rows.append(row)
    frame=pd.DataFrame(rows) if rows else pd.DataFrame(columns=["date","instrument_id","cutoff","price_status","ret1","ret3","ret5","ret20","ret60","vol20"])
    report={"schema":2,"provider":provider,"mode":mode,"archive_cutoff":archive_cutoff,
            "start":start,"end":end,"delay_minutes":delay_minutes,"instruments":ids,
            "macro_instruments":macro,"max_macro_age_days":max_macro_age_days,
            "max_financial_age_days":max_financial_age_days,"rows":len(frame),
            "session_count":len(times),"exclusions":reasons,"source_batches":sorted(batch_ids),
            "source_rows":len(record_hashes),"source_rows_sha256":digest(canonical(sorted(record_hashes)).encode()),
            "source_certification":"not_independently_verified",
            "corporate_action_coverage":"not_certified","model_eligible":False,
            "evidence":"actual_receipt_bounded" if mode=="observed" else "provider_timestamp_reconstruction"}
    return frame,report


def quality_gate(frame,report,min_coverage=.99):
    """Fail closed: quality acceptance != independent source certification."""
    if not math.isfinite(min_coverage) or not 0<min_coverage<=1:
        raise ValueError("Invalid minimum coverage")
    expected=len(report["instruments"])*report["session_count"]-report["exclusions"].get("inactive",0)
    valid=int((frame.price_status=="ok").sum()) if not frame.empty else 0
    coverage=valid/max(1,expected)
    blockers=[]
    if not expected or coverage<min_coverage: blockers.append("insufficient_coverage")
    if report["mode"]!="observed": blockers.append("not_observed_time")
    if report["exclusions"].get("membership_unknown",0):blockers.append("unknown_membership")
    if report["source_certification"]!="independently_verified":blockers.append("source_not_certified")
    if report.get("corporate_action_coverage")!="independently_verified":blockers.append("corporate_action_coverage_not_certified")
    return {"coverage":coverage,"valid_rows":valid,"expected_active_or_unknown_rows":expected,
            "passed":not blockers,"blockers":blockers,"data_sha256":digest(csv_bytes(frame))}
