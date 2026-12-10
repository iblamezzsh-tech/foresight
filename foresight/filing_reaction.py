"""Post-filing price reaction research; event timestamps are not earnings surprises."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .sessions import sessions
from .earnings_research import fit, BASE
from .stacking import date_weights, weighted_loss
from .prediction import evaluate, clipped, paired_block_ci
from .evaluation import date_scores

EXTRA=["event_age","event_return","event_residual","event_volume","reaction_shock","event_gap"]

def align(raw,universe,start,end):
    required={"ticker","filing_date","accession","form","date_uncertain"}
    if not required.issubset(raw): raise ValueError("Missing filing schema")
    f=raw.copy()
    f["symbol"]=f.ticker.astype(str).str.upper()
    f=f.loc[f.symbol.isin(universe)&f.form.eq("8-K")&
            f.date_uncertain.astype(str).str.strip().str.lower().isin(["no","false","0","0.0"])].copy()
    f=f.dropna(subset=["filing_date","accession"])
    f=f.drop_duplicates("accession")
    f["filed"]=pd.to_datetime(f.filing_date,errors="raise").dt.normalize()
    cal=sessions(pd.Timestamp(start)-pd.Timedelta(days=10),pd.Timestamp(end)+pd.Timedelta(days=10))
    pos=cal.searchsorted(f.filed,side="right")
    f=f.loc[pos<len(cal)].copy()
    f["event_date"]=cal[pos[pos<len(cal)]]
    f=f.loc[f.event_date.between(pd.Timestamp(start),pd.Timestamp(end))]
    return f[["symbol","event_date"]].drop_duplicates().reset_index(drop=True)

def panel_events(panel,events):
    parts=[]
    for sym,g in panel.groupby("symbol",sort=True):
        g=g.sort_values("date").copy()
        event_dates=set(events.loc[events.symbol==sym,"event_date"])
        flag=g.date.isin(event_dates).to_numpy()
        idx=np.arange(len(g))
        last=np.maximum.accumulate(np.where(flag,idx,-1))
        age=idx-last
        keep=(last>0)&(age<=2)
        rows=g.iloc[np.flatnonzero(keep)].copy()
        if rows.empty: continue
        origins=last[keep]; positions=idx[keep]
        rows["event_age"]=age[keep]
        rows["event_return"]=g.close.to_numpy()[positions]/g.close.to_numpy()[origins-1]-1
        cumulative=np.r_[0.,np.cumsum(g.resid1.fillna(0).to_numpy())]
        rows["event_residual"]=cumulative[positions+1]-cumulative[origins]
        rows["event_volume"]=g.volume_z20.to_numpy()[origins]
        rows["event_gap"]=g.overnight.to_numpy()[origins]
        # Scale against PRE-event volatility, not the shock itself.
        rows["reaction_shock"]=(rows.event_residual.to_numpy()/g.resid_vol20.to_numpy()[origins-1]).clip(-12,12)
        parts.append(rows)
    if not parts: raise ValueError("No covered filing events")
    return pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan)

def experiment(frame,train_symbols,test_symbols,dev_start,test_start):
    if set(train_symbols)&set(test_symbols):raise ValueError("Symbol overlap")
    d,t=pd.Timestamp(dev_start),pd.Timestamp(test_start)
    f=frame.dropna(subset=["target","label_end","beta60","resid_vol20"])
    tr=f.loc[f.symbol.isin(train_symbols)&(f.date<d)&(f.label_end<d)]
    dev=f.loc[f.symbol.isin(train_symbols)&(f.date>=d)&(f.label_end<t)]
    test=f.loc[f.symbol.isin(test_symbols)&(f.date>=t)]
    for g in (tr,dev,test):
        if len(g)<150 or g.date.nunique()<50 or g.target.nunique()!=2:
            raise ValueError("Insufficient filing rows")
    cols=BASE+EXTRA
    with threadpool_limits(limits=1):
        price=fit(tr,BASE); joint=fit(tr,cols)
        tree=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=40,
             l2_regularization=5,early_stopping=False,random_state=42).fit(tr[cols],tr.target.astype(int),
             sample_weight=date_weights(tr)*len(tr))
        prior=float(np.sum(date_weights(tr)*tr.target.to_numpy()))
        def pred(g):
            p={"neutral":np.full(len(g),.5),"historical":np.full(len(g),prior),
               "trailing":clipped(g.trailing_frequency.fillna(prior)),
               "price":clipped(price.predict_proba(g[BASE])[:,1]),
               "filing_linear":clipped(joint.predict_proba(g[cols])[:,1]),
               "filing_tree":clipped(tree.predict_proba(g[cols])[:,1])}
            for n in ("filing_linear","filing_tree"):p[n+"_shrink"]=.25+.5*p[n]
            return p
        dp=pred(dev)
        losses={k:weighted_loss(dev.target.to_numpy(),v,date_weights(dev)) for k,v in dp.items()}
        winner=min(losses,key=lambda k:(losses[k]+(.002 if k.startswith("filing") else 0),k))
        p=pred(test); final=p[winner]
        scores={k:{**evaluate(test.target,v),**date_scores(test,v)} for k,v in p.items()}
        comparisons={k:paired_block_ci(test,final,p[k],3,replicates=2000,alpha=.0125)
                     for k in ("neutral","historical","trailing","price")}
        gate=all(v["ci95"] is not None and v["ci95"][1]<0 and
                 scores[winner]["date_log_loss"]<scores[k]["date_log_loss"] for k,v in comparisons.items())
        return {"selected":winner,"development_loss":losses,"metrics":scores,
                "train_rows":len(tr),"development_rows":len(dev),"test_rows":len(test),
                "test_dates":int(test.date.nunique()),"test_symbols":sorted(test.symbol.unique()),
                "paired_brier":comparisons,"statistical_gate":bool(gate),"status":"research_only"}
