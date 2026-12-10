"""Post-publication earnings surprise research. No external model scores."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .sessions import sessions
from .factor_research import COLS
from .stacking import date_weights,weighted_loss
from .prediction import clipped,evaluate,paired_block_ci
from .evaluation import date_scores

EARN=["eps_relative_surprise","eps_beat","eps_positive","earnings_reaction","earnings_volume",
      "earnings_gap","surprise_reaction","reaction_volatility"]
BASE=["s_ret1","s_ret3","s_ret20","s_vol20","m_ret3","m_ret20","resid1","volume_z20"]

def align_earnings(raw,universe,start,end):
    # The vendor repeats a quarterly result across weekly records, including
    # dates BEFORE publication. Never use those weekly timestamps as availability.
    required=["ticker","date_pub","actual_earning_result","estimated_earning"]
    if not set(required).issubset(raw): raise ValueError("Missing earnings columns")
    f=raw[required].copy()
    f["symbol"]=f.ticker.astype(str).str.upper()
    f=f.loc[f.symbol.isin(universe)].dropna(subset=required)
    f["published"]=pd.to_datetime(f.date_pub,utc=True,errors="raise").dt.tz_convert(None).dt.normalize()
    f["actual"]=pd.to_numeric(f.actual_earning_result,errors="raise")
    f["estimate"]=pd.to_numeric(f.estimated_earning,errors="raise")
    f=f.loc[np.isfinite(f.actual)&np.isfinite(f.estimate)]
    f=f.loc[(f.actual.abs()<=1000)&(f.estimate.abs()<=1000)]
    # Conflicting later vendor snapshots cannot be resolved as of publication.
    g=f.groupby(["symbol","published"])
    valid=g.actual.transform("nunique").eq(1)&g.estimate.transform("nunique").eq(1)
    f=f.loc[valid].drop_duplicates(["symbol","published"])
    calendar=sessions(pd.Timestamp(start)-pd.Timedelta(days=10),pd.Timestamp(end)+pd.Timedelta(days=10))
    pos=calendar.searchsorted(f.published,side="right")
    f=f.loc[pos<len(calendar)].copy()
    f["date"]=calendar[pos[pos<len(calendar)]]
    f=f.loc[f.date.between(pd.Timestamp(start),pd.Timestamp(end))]
    # Ambiguous multiple distinct releases assigned to one session are excluded.
    f=f.loc[~f.duplicated(["symbol","date"],keep=False)]
    f["eps_relative_surprise"]=((f.actual-f.estimate)/f.estimate.abs().clip(lower=.1)).clip(-3,3)
    f["eps_beat"]=(f.actual>f.estimate).astype(float)
    f["eps_positive"]=(f.actual>0).astype(float)
    return f[["symbol","date","published"]+EARN[:3]].reset_index(drop=True)

def merge_events(panel,events):
    f=panel.merge(events,on=["symbol","date"],how="inner",validate="one_to_one")
    f["earnings_reaction"]=(f.resid1/f.resid_vol20.replace(0,np.nan)).clip(-8,8)
    f["earnings_volume"]=f.volume_z20.clip(-8,8)
    f["earnings_gap"]=(f.overnight/f.s_vol20.replace(0,np.nan)).clip(-8,8)
    f["surprise_reaction"]=f.eps_relative_surprise*f.earnings_reaction
    f["reaction_volatility"]=f.earnings_reaction*f.m_vol_ratio
    return f.replace([np.inf,-np.inf],np.nan)

def fit(frame,cols):
    model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
                        LogisticRegression(C=.025,max_iter=1000,random_state=42))
    model.fit(frame[cols],frame.target.astype(int),logisticregression__sample_weight=date_weights(frame)*len(frame))
    return model

def preds(state,f):
    p={"neutral":np.full(len(f),.5),"historical":np.full(len(f),state["prior"]),
       "trailing":clipped(f.trailing_frequency.fillna(state["prior"]).to_numpy()),
       "surprise_rule":.5+.05*np.sign(f.eps_relative_surprise.to_numpy())}
    for name,cols in (("price",BASE),("earnings",EARN),("joint",BASE+EARN)):
        p[name]=clipped(state[name].predict_proba(f[cols])[:,1])
    for k in ("earnings","joint"):
        p[k+"_shrink"]=.5*p[k]+.25
    return p

def experiment(frame,train_symbols,test_symbols,dev_start,test_start):
    if set(train_symbols)&set(test_symbols): raise ValueError("Symbol overlap")
    d,t=pd.Timestamp(dev_start),pd.Timestamp(test_start)
    f=frame.dropna(subset=["target","label_end","beta60","resid_vol20"])
    tr=f.loc[f.symbol.isin(train_symbols)&(f.date<d)&(f.label_end<d)]
    dev=f.loc[f.symbol.isin(train_symbols)&(f.date>=d)&(f.label_end<t)]
    test=f.loc[f.symbol.isin(test_symbols)&(f.date>=t)]
    for name,part,minimum in (("train",tr,100),("development",dev,60),("test",test,100)):
        if len(part)<minimum or part.date.nunique()<40 or part.target.nunique()!=2:
            raise ValueError("Insufficient "+name+" event observations")
    with threadpool_limits(limits=1):
        state={name:fit(tr,cols) for name,cols in (("price",BASE),("earnings",EARN),("joint",BASE+EARN))}
        state["prior"]=float(np.sum(date_weights(tr)*tr.target.to_numpy()))
        devp=preds(state,dev)
        loss={k:weighted_loss(dev.target.to_numpy(),v,date_weights(dev)) for k,v in devp.items()}
        winner=min(loss,key=lambda k:(loss[k]+(.002 if k not in ("neutral","historical","trailing") else 0),k))
        p=preds(state,test); final=p[winner]
        scores={k:{**evaluate(test.target,v),**date_scores(test,v)} for k,v in p.items()}
        ci={k:paired_block_ci(test,final,p[k],3,replicates=2000,alpha=.01)
            for k in ("neutral","historical","trailing","price","surprise_rule")}
        passed=all(ci[k]["ci95"] is not None and ci[k]["ci95"][1]<0 and
                   scores[winner]["date_log_loss"]<scores[k]["date_log_loss"] for k in ci)
        # Coverage is explicit; a high score on rare cases cannot become
        # all-session accuracy. Confidence threshold is fixed pre-test.
        selective=np.abs(final-.5)>=.10
        return {"selected":winner,"development_log_loss":loss,"metrics":scores,
                "train_rows":len(tr),"development_rows":len(dev),"test_rows":len(test),
                "test_dates":int(test.date.nunique()),"test_symbols":sorted(test.symbol.unique()),
                "test_start":test.date.min().date().isoformat(),"test_end":test.label_end.max().date().isoformat(),
                "paired_brier":ci,"statistical_gate":bool(passed),
                "selective":{"threshold":.10,"rows":int(selective.sum()),"coverage":float(selective.mean()),
                   "metrics":evaluate(test.target.to_numpy()[selective],final[selective]) if selective.any() else None},
                "status":"research_only"}
