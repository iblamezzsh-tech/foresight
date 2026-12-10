"""Bounded walk-forward parameter refitting and adaptive research strategy.

No automatic champion replacement. Every prediction block is fixed before
its labels are seen; later strategy choices use only matured earlier blocks.
Historical bars are not an immutable real-time ledger.
"""
import hashlib
import json
import numpy as np
import pandas as pd
from . import adaptive_world as aw, neural_world as nw
from .prediction import paired_block_ci,evaluate
from .sessions import validate_sessions

POLICIES=("expanding","rolling252","rolling504")
BLOCK=63
MIN_HISTORY=300
MIN_FEEDBACK=63

def _date_loss(frame,p):
    return float(pd.Series((p-frame.target.to_numpy())**2,index=frame.date).groupby(level=0).mean().mean())

def _choose(history,origin):
    past=[h for h in history if pd.Timestamp(h["label_end"])<origin]
    dates=sum(h["dates"] for h in past)
    if dates<MIN_FEEDBACK:return "expanding",dates
    loss={n:sum(h["loss"][n]*h["dates"] for h in past)/dates for n in POLICIES}
    # Complexity tie break; no holdout-informed manual tuning.
    return min(POLICIES,key=lambda n:(loss[n]+(.001 if n!="expanding" else 0),n)),dates

def run(prices,holdout_start,block=BLOCK,max_blocks=8):
    if not 20<=block<=126 or not 1<=max_blocks<=12:raise ValueError("Invalid research budget")
    f=nw.panel(prices).dropna(subset=[*nw.FEATURES,*nw.OUTPUTS,"target","label_end"]).copy()
    cutoff=pd.Timestamp(holdout_start)
    dates=sorted(f.loc[f.date>=cutoff,"date"].unique())
    if len(dates)<block:raise ValueError("Insufficient holdout history")
    # Keep the earliest fixed blocks; never select the best interval.
    dates=dates[:block*max_blocks]
    blocks=[dates[i:i+block] for i in range(0,len(dates),block) if len(dates[i:i+block])>=20]
    history=[];all_rows=[];initial=None
    for ds in blocks:
        origin=pd.Timestamp(ds[0])
        prior=f[(f.date<origin)&(f.label_end<origin)]
        if prior.date.nunique()<MIN_HISTORY:raise ValueError("Insufficient matured refit history")
        # Architecture is chosen inside each train window. Use the selected
        # architecture in an expanding refit or rolling window challenger.
        cols=list(nw.FEATURES)
        cols.extend(c for c in sorted(prior) if c.startswith("ctx_") and prior[c].notna().mean()>=.98)
        prior=prior.dropna(subset=cols)
        test=f[f.date.isin(ds)].dropna(subset=cols).copy()
        if test.empty:raise ValueError("No matched research test rows")
        policy,matured=_choose(history,origin)
        candidates={}
        for name in POLICIES:
            window=None if name=="expanding" else int(name.removeprefix("rolling"))
            selected=prior if window is None else prior[prior.date.isin(sorted(prior.date.unique())[-window:])]
            # Independent residual calibration inside the window. A compact
            # recurrent ridge is refitted; no reuse of frozen parameters.
            split=sorted(selected.date.unique())[int(.75*selected.date.nunique())]
            train=selected[(selected.date<split)&(selected.label_end<split)]
            cal=selected[selected.date>=split]
            model=aw._fit(train,cols,nw.OUTPUTS,"reservoir_ridge",None)
            residual=cal[list(nw.OUTPUTS)].to_numpy()-aw._predict(model,cal)
            mean=aw._predict(model,test)[:,2]
            # Equal probability mass per session, then Laplace shrinkage.
            w=1/cal.groupby("date").date.transform("size").to_numpy(float);w/=w.sum()
            p=(np.sum((mean[:,None]+residual[None,:,2]>0)*w,axis=1)*100+1)/102
            candidates[name]=p
            if name=="expanding" and initial is None:
                initial=(model,residual[:,2],w)
        model,residual,w=initial
        # Frozen baseline must use the original feature schema. Missing
        # frozen context is fail-closed, not inferred from later values.
        frozen=aw._predict(model,test)[:,2]
        frozen=(np.sum((frozen[:,None]+residual[None,:]>0)*w,axis=1)*100+1)/102
        test["p"]=candidates[policy];test["frozen"]=frozen
        test["neutral"]=.5
        for name,p in candidates.items():test[name]=p
        all_rows.append(test[["symbol","date","label_end","target","p","frozen","neutral",*POLICIES]])
        history.append({"origin":origin.date().isoformat(),"train_label_end":prior.label_end.max().date().isoformat(),
                        "label_end":test.label_end.max().date().isoformat(),"dates":int(test.date.nunique()),
                        "chosen_policy":policy,"matured_strategy_dates":matured,"parameter_refits":len(POLICIES),
                        "loss":{n:_date_loss(test,p) for n,p in candidates.items()}})
    g=pd.concat(all_rows,ignore_index=True)
    p=g.p.to_numpy()
    refs={n:g[n].to_numpy() for n in ("frozen","neutral")}
    return {"protocol":"bounded_prequential_refit_research","synthetic":bool(prices.symbol.str.startswith("DEMO_").any()),
            "prediction_key_sha256":hashlib.sha256(g[["symbol","date","label_end"]].to_csv(index=False).encode()).hexdigest(),
            "dates":int(g.date.nunique()),"rows":len(g),"blocks":history,
            "metrics":evaluate(g.target,p),"references":{n:evaluate(g.target,v) for n,v in refs.items()},
            "paired_brier":{n:paired_block_ci(g,p,v,3,alpha=.025) for n,v in refs.items()},
            "promotion":"disabled","limitations":["historical_bar_revisions_possible","not_prospective_outcomes","no_automatic_champion_replacement"]}

def audit_ledger(path,model_id,origin,cutoff):
    """Read matured immutable experience only. No backfill or policy mutation."""
    from .ledger import connect
    c=pd.Timestamp(cutoff)
    if c.tzinfo is None:raise ValueError("Research clock must be timezone aware")
    db=connect(path)
    try:
        rows=db.execute("""SELECT f.symbol,f.origin,f.target,f.created_at,f.p,o.actual_return,o.settled_at
            FROM forecasts f JOIN outcomes o USING(model_id,symbol,origin,horizon)
            WHERE f.model_id=? AND f.horizon=3 AND f.target<? ORDER BY f.origin,f.symbol""",(model_id,origin)).fetchall()
    finally:db.close()
    accepted=[]
    for symbol,day,target,created,p,ret,settled in rows:
        a,b=pd.Timestamp(created),pd.Timestamp(settled)
        if a.tzinfo is None or b.tzinfo is None or not a<b<c:continue
        accepted.append((symbol,day,target,p,ret,settled))
    if not accepted:return {"status":"collect_experience","dates":0}
    df=pd.DataFrame(accepted,columns=["symbol","date","target_date","p","return","settled_at"])
    df["target"]=(df["return"]>0).astype(int)
    daily=df.assign(loss=(df.p-df.target)**2).groupby("date").loss.mean()
    recent=float(daily.tail(30).mean())
    reference=float(daily.iloc[:-30].mean()) if len(daily)>=60 else None
    return {"status":"research_due" if reference is not None and recent>reference+.015 else "monitor",
            "dates":len(daily),"recent_brier":recent,"older_brier":reference,
            "matured_sha256":hashlib.sha256(json.dumps(accepted,allow_nan=False).encode()).hexdigest(),
            "promotion":"disabled"}

def autonomous_audit(prices,path,model_id,origin,cutoff,output_dir,force=False):
    """Optional bounded, durable research after normal recording. No network."""
    from pathlib import Path
    from .data_intelligence import atomic_write
    health=audit_ledger(path,model_id,origin,cutoff)
    if not force and health["status"]!="research_due":return health
    days=sorted(pd.to_datetime(prices.date.unique()))
    if len(days)<650:return {**health,"status":"insufficient_research_history"}
    boundary=pd.Timestamp(days[-252]).date().isoformat()
    result=run(prices,boundary,max_blocks=4)
    dest=Path(output_dir)/model_id/(origin+".json")
    if dest.exists():return {**health,"status":"already_researched","artifact":str(dest)}
    atomic_write(dest,json.dumps({"ledger":health,"research":result},indent=2,allow_nan=False).encode())
    return {**health,"status":"research_completed","artifact":str(dest),"metrics":result["metrics"]}
