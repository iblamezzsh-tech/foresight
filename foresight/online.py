"""Delayed-feedback prequential mixture. Base estimators remain frozen.

At each origin only earlier predictions whose labels matured strictly before
that origin can change expert weights. The replay is a research experiment,
not a prospective live record. No learned weight is fit on future labels.
"""
import heapq
import numpy as np
import pandas as pd

from .prediction import clipped
from .stacking import weighted_loss, date_weights

POLICIES={"fast":(20.,35.),"slow":(80.,35.)}
MIN_IMPROVEMENT=.001

def delayed_mix(frame,pred,half_life,temperature):
    if frame.empty or not frame.index.is_unique:
        raise ValueError("Replay requires nonempty unique row indices")
    if half_life<=0 or temperature<=0:
        raise ValueError("Invalid online parameters")
    names=tuple(pred)
    matrix=np.column_stack([clipped(pred[k]) for k in names])
    if matrix.shape[0]!=len(frame) or not np.isfinite(matrix).all():
        raise ValueError("Invalid expert prediction matrix")
    losses=np.zeros(len(names))
    decay=np.exp2(-1./half_life)
    result=np.empty(len(frame))
    spread=np.empty(len(frame))
    all_weights=np.empty_like(matrix)
    count=np.zeros(len(frame),dtype=int)
    queue=[]
    serial=0; updates=0
    labels=frame.target.to_numpy(dtype=float)
    ends=pd.to_datetime(frame.label_end)
    for origin,positions in frame.groupby("date",sort=True).indices.items():
        origin=pd.Timestamp(origin)
        # Group by maturity date to give each completed cohort equal weight.
        while queue and queue[0][0]<origin:
            maturity=queue[0][0]
            batch=[]
            while queue and queue[0][0]==maturity:
                _,_,loss=heapq.heappop(queue)
                batch.append(loss)
            losses=decay*losses+(1-decay)*np.mean(batch,axis=0)
            updates+=1
        logits=-temperature*(losses-losses.min())
        w=np.exp(logits)
        w=.9*w/w.sum()+.1/len(names)
        result[positions]=matrix[positions]@w
        spread[positions]=np.sqrt(np.sum(w*(matrix[positions]-result[positions,None])**2,axis=1))
        all_weights[positions]=w
        count[positions]=updates
        available=positions[np.isfinite(labels[positions]) & ends.iloc[positions].notna().to_numpy()]
        for maturity,indices in pd.Series(available,index=ends.iloc[available]).groupby(level=0):
            if pd.Timestamp(maturity)<=origin:
                raise ValueError("Label maturity must follow origin")
            idx=indices.to_numpy(dtype=int)
            y=labels[idx,None]
            a=matrix[idx]
            loss=-np.mean(y*np.log(a)+(1-y)*np.log1p(-a),axis=0)
            heapq.heappush(queue,(pd.Timestamp(maturity),serial,loss))
            serial+=1
    return {"p":clipped(result),"spread":spread,"weights":all_weights,
            "expert_names":names,"matured_cohorts":count}

def replay_inputs(bundle,data):
    from .context import context_complete
    start=pd.Timestamp(bundle["replay_start"])
    frame=data.loc[(data.date>=start)&context_complete(data,bundle["features"])].dropna(subset=["ret60","vol20"])
    if frame.empty or frame.date.min()!=start:
        raise ValueError("Missing replay start; provide original history and context")
    from .intelligence import expert_predictions
    pred,_=expert_predictions(bundle,frame)
    return frame,pred

def candidates(bundle,data):
    frame,pred=replay_inputs(bundle,data)
    return frame,{name:delayed_mix(frame,pred,*config) for name,config in POLICIES.items()}

def extract(frame,replay,rows):
    positions=frame.index.get_indexer(rows.index)
    if (positions<0).any():
        raise ValueError("Requested rows are missing from replay")
    return replay["p"][positions],replay["spread"][positions],replay["weights"][positions],replay["matured_cohorts"][positions]

def choose(frame,replays,late,static_p):
    weights=date_weights(late)
    y=late.target.to_numpy()
    scores={"static":weighted_loss(y,static_p,weights)}
    for name,replay in replays.items():
        p,*_=extract(frame,replay,late)
        scores[name]=weighted_loss(y,p,weights)
    best=min(scores,key=lambda n:(scores[n]+(MIN_IMPROVEMENT if n!="static" else 0),n!="static",n))
    return best,scores

def forecast_replay(bundle,data,rows):
    mode=bundle.get("online_policy","static")
    if mode=="static":
        from .intelligence import probability
        p,spread=probability(bundle,rows)
        return p,spread,None,None
    frame,pred=replay_inputs(bundle,data)
    replay=delayed_mix(frame,pred,*POLICIES[mode])
    p,s,w,n=extract(frame,replay,rows)
    return p,s,[dict(zip(replay["expert_names"],row)) for row in w],n
