"""Shared, frozen shadow experts for the main three-session engine.

Candidate outputs are recorded separately. The frozen cognitive policy may
assign validated contributions; raw shadow weights are not effective weights.
"""
from pathlib import Path
import hashlib
import json
import logging
import sqlite3
import numpy as np
import pandas as pd
from . import factor_research as factor, event_research as event
from . import earnings_research as earnings, filing_reaction as filing
from . import transfer, headlines, information_v2 as information
from .deep import fit_deep, predict_deep
from . import neural_world
from .context import split_context
from .prediction import evaluate, paired_block_ci
from .evaluation import date_scores
from .sessions import origin_window_open, target_session
from .stacking import date_weights

SCHEMA=4
from .expert_catalog import NAMES, CORE_RESEARCH
INPUTS={"event":"news.csv","earnings":"earnings.csv","filing":"filings.csv"}
MIN_DATES=50

def catalog(reason="research_not_requested"):
    return {"schema":SCHEMA,"mode":"shadow_only","experts":{
        name:{"status":"unavailable","reason":reason,"weight":0.} for name in NAMES}}

def inputs(root):
    out={}; hashes={}
    if root is None:return out,hashes
    root=Path(root)
    if not root.is_dir():raise ValueError("Research input directory does not exist")
    for name,filename in INPUTS.items():
        path=root/filename
        if path.is_file():
            raw=path.read_bytes()
            hashes[filename]=hashlib.sha256(raw).hexdigest()
            import io
            out[name]=pd.read_csv(io.BytesIO(raw),low_memory=False)
    clock=root/"information-clock.json"
    if clock.is_file():
        raw=clock.read_bytes(); hashes[clock.name]=hashlib.sha256(raw).hexdigest()
        spec=json.loads(raw); delay=spec["delay_minutes"]
        if set(spec)!={"delay_minutes"} or type(delay) is not int or not 0<=delay<=180:raise ValueError("Invalid information clock")
        out["information_delay"]=delay
    evidence=root/"information.jsonl"
    if evidence.is_file():
        if evidence.stat().st_size > information.MAX_BYTES:
            raise ValueError("Information input exceeds size limit")
        raw=evidence.read_bytes()
        out[information.NAME]=information.load_bytes(raw)
        hashes[evidence.name]=hashlib.sha256(raw).hexdigest()
        hashes["information_version"]=information.VERSION
    snapshots=[]
    for path in sorted((root/"headlines").glob("*.json")):
        raw=path.read_bytes()
        hashes["headlines/"+path.name]=hashlib.sha256(raw).hexdigest()
        snapshots.extend(json.loads(raw)["snapshots"])
    if snapshots:out["headline"]=snapshots
    # Explicit provenance identifies the model that actually generated the
    # original outcome journal. No arbitrary CSV labels for observed headlines.
    config=root/"headline-source.json"; db=root/"experience.db"
    if config.is_file() and db.is_file():
        raw=config.read_bytes(); hashes[config.name]=hashlib.sha256(raw).hexdigest()
        mid=json.loads(raw)["model_id"]
        from contextlib import closing
        with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as conn:
            rows=conn.execute("""SELECT f.symbol,f.origin,f.target,o.actual_return,o.settled_at,f.created_at
                FROM forecasts f JOIN outcomes o USING(model_id,symbol,origin,horizon)
                WHERE f.model_id=? AND f.horizon=3 ORDER BY f.symbol,f.origin""",(mid,)).fetchall()
        outcomes={(s,d):{"target":t,"actual_return":v,"settled_at":at}
                  for s,d,t,v,at,created in rows if origin_window_open(d,created)}
        out["outcomes"]=outcomes
        hashes["headline_outcomes"]=hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
    return out,hashes

def panels(prices,raw,only_world=False,include_world=True):
    targets,context=split_context(prices)
    universe=sorted(targets.symbol.unique())
    context=context.copy()
    context["symbol"]=context.symbol.str.removeprefix("CTX:")
    available=set(context.symbol)
    if set(universe)&available:
        raise ValueError("Research context and target symbols must be disjoint")
    frames={}; reasons={}
    if include_world:frames["neural_world"]=neural_world.panel(prices)
    if only_world:return frames,reasons,None
    if "QQQ" not in available:
        return frames,{name:"missing_CTX:QQQ" for name in NAMES if name not in ("headline","neural_world")},None
    q=context[context.symbol=="QQQ"]
    base=factor.factor_panel(pd.concat([targets,q],ignore_index=True))
    base=base.dropna(subset=["beta60","resid_vol20","m_vol20","m_ret1"])
    frames["factor"]=base
    frames["deep"]=base
    start,end=targets.date.min(),targets.date.max()
    for name in INPUTS:
        if name not in raw:
            reasons[name]="missing_"+INPUTS[name];continue
        try:
            if name=="event":
                f=event.merge_news(base,event.align_news(raw[name],universe,start,end))
                frames[name]=f[f.has_archive_news].copy()
            elif name=="earnings":
                frames[name]=earnings.merge_events(base,earnings.align_earnings(raw[name],universe,start,end))
            else:
                e=filing.align(raw[name],universe,start,end)
                frames[name]=filing.panel_events(base,e) if not e.empty and not base.empty else base.iloc[:0].copy()
        except ValueError as exc:
            reasons[name]="invalid_or_empty_input: "+str(exc)
    cols=None
    if set(transfer.CONTEXT).issubset(available):
        f,cols=transfer.panel(pd.concat([targets,context[context.symbol.isin(transfer.CONTEXT)]],ignore_index=True))
        frames["transfer"]=f.dropna(subset=["beta60","resid_vol20","m_vol20"]+
            [f"context_{s}_1" for s in transfer.CONTEXT[1:]])
    else:reasons["transfer"]="missing_context: "+",".join(sorted(set(transfer.CONTEXT)-available))
    return frames,reasons,cols

def match(frame,keys,labeled=False):
    """Match to core keys; never broaden a training or evaluation population."""
    use=["symbol","date"]+(["target","label_end"] if labeled else [])
    k=keys[use].copy()
    if labeled:k=k.rename(columns={"target":"core_target","label_end":"core_label_end"})
    f=frame.merge(k,on=["symbol","date"],how="inner",validate="one_to_one",sort=False)
    if labeled:
        f=f.dropna(subset=["target","label_end"])
        if not (f.target.eq(f.core_target)&f.label_end.eq(f.core_label_end)).all():
            raise ValueError("Research/core label mismatch")
    return f

def train_headline(raw,train,cutoff):
    rows=raw.get("headline",[])
    keys={(s,d.date().isoformat()) for s,d in zip(train.symbol,train.date)}
    outcomes=raw.get("outcomes",{})
    selected=[r for r in rows if (r["symbol"],r["origin"]) in keys]
    return headlines.fit_headline_expert(selected,outcomes,cutoff)

def fit(prices,train,raw,cutoff,only_world=False):
    cutoff=pd.Timestamp(cutoff)
    if train.empty or not (train.date.lt(cutoff)&train.label_end.lt(cutoff)).all():
        raise ValueError("Research training keys must mature strictly before cutoff")
    frames,reasons,cols=panels(prices,raw,only_world=only_world)
    state={"schema":SCHEMA,"models":{},"status":{},"only_world":only_world,"information_delay":raw.get("information_delay",0)}
    for name in CORE_RESEARCH:
        if only_world and name!="neural_world":
            state["status"][name]={"status":"unavailable","reason":"optional_research_not_requested"};continue
        if name=="neural_world" and train.target.nunique()!=2:
            state["status"][name]={"status":"unavailable","reason":"insufficient_target_classes"};continue
        if name=="headline":
            if "headline" not in raw or "outcomes" not in raw:
                state["status"][name]={"status":"unavailable","reason":"missing_observed_headlines_or_outcomes"};continue
            h=train_headline(raw,train,pd.Timestamp(cutoff,tz="UTC") if pd.Timestamp(cutoff).tzinfo is None else pd.Timestamp(cutoff))
            state["status"][name]={"status":h["status"],"train_rows":h["rows"],"train_dates":h["dates"]}
            if h["model"] is not None:state["models"][name]=h
            continue
        if name not in frames:
            state["status"][name]={"status":"unavailable","reason":reasons.get(name,"missing_inputs")};continue
        if name=="neural_world":
            # Check actual world eligibility on caller-owned keys first. A
            # constant price fixture can support text research, but has no
            # usable world-direction labels. Real eligible mismatches fail.
            w=match(frames[name],train)
            w=w.dropna(subset=[*neural_world.FEATURES,*neural_world.OUTPUTS,"target","label_end"])
            if w.date.nunique()<neural_world.MIN_FIT_DATES+neural_world.MIN_CAL_DATES+3 or w.target.nunique()!=2:
                state["status"][name]={"status":"unavailable","reason":"insufficient_observed_world_states"};continue
        tr=match(frames[name],train,True)
        if name=="factor":tr=tr.dropna(subset=["market_target"])
        if len(tr)<100 or tr.date.nunique()<MIN_DATES or tr.target.nunique()!=2 or (name=="factor" and tr.market_target.nunique()!=2):
            state["status"][name]={"status":"unavailable","reason":"insufficient_matured_training",
                                   "train_rows":len(tr),"train_dates":int(tr.date.nunique())};continue
        if name=="factor":model=factor.fit_candidate(tr)
        elif name=="event":model=event.fit(tr)
        elif name=="earnings":model={n:earnings.fit(tr,c) for n,c in (("price",earnings.BASE),("earnings",earnings.EARN),("joint",earnings.BASE+earnings.EARN))}
        elif name=="filing":model=earnings.fit(tr,earnings.BASE+filing.EXTRA)
        elif name=="deep":
            model=fit_deep(tr)
            if model is None:
                state["status"][name]={"status":"unavailable","reason":"insufficient_deep_training"};continue
        elif name=="neural_world":
            model=neural_world.fit(tr)
            if model is None:
                state["status"][name]={"status":"unavailable","reason":"insufficient_world_training_or_calibration"};continue
        else:model=transfer.fit(tr,cols)
        state["models"][name]=model
        state["status"][name]={"status":"trained_shadow","train_rows":len(tr),"train_dates":int(tr.date.nunique()),
                                "train_label_end":tr.label_end.max().date().isoformat()}
        if name=="deep":state["status"][name].update(architecture=model["architecture"],converged=model["converged"],iterations=model["iterations"])
        if name=="neural_world":
            state["status"][name].update({k:model[k] for k in ("architecture","converged","iterations","calibration_dates","calibration_start","calibration_label_end","calibration_mae_scaled")})
            if model.get("adaptive") is not None:state["status"][name]["architecture_selection"]=model["adaptive"]["selection"]
    if information.NAME not in raw:
        state["status"][information.NAME]={"status":"unavailable","reason":"missing_information_jsonl"}
    else:
        frame=information.panel(raw[information.NAME],train,state["information_delay"])
        tr=frame.merge(train[["symbol","date","target","label_end"]],on=["symbol","date"],validate="one_to_one") if not frame.empty else frame.assign(target=pd.Series(dtype=float))
        tr=tr.dropna(subset=["target"])
        model=information.fit(tr)
        state["status"][information.NAME]={"status":"trained_shadow" if model is not None else "unavailable",
            "reason":None if model is not None else "insufficient_information_observations",
            "train_rows":len(tr),"train_dates":int(tr.date.nunique())}
        if model is not None:
            state["models"][information.NAME]=model
            state["status"][information.NAME]["calibration_status"]=model["calibration_status"]
            state["status"][information.NAME]["calibration_details"]=model.get("calibration_details")
    return state

def headline_predictions(model,raw,keys,observed_before=None):
    wanted={(s,d.date().isoformat()) for s,d in zip(keys.symbol,keys.date)}
    rows=[]; seen=set()
    for r in raw.get("headline",[]):
        k=(r["symbol"],r["origin"])
        if k not in wanted:continue
        if k in seen:raise ValueError("Duplicate headline snapshot")
        seen.add(k)
        if r["target"]!=target_session(r["origin"],3).date().isoformat():continue
        if not origin_window_open(r["origin"],r["observed_at"]):continue
        if observed_before is not None and pd.Timestamp(r["observed_at"])>observed_before:continue
        rows.append(r)
    if not rows:return pd.DataFrame(columns=["symbol","date","p"])
    p=headlines.predict_headlines(model,rows)
    return pd.DataFrame({"symbol":[r["symbol"] for r in rows],"date":pd.to_datetime([r["origin"] for r in rows]),"p":p})

def observed_archives(raw,cutoff):
    """Archived release date is not an observed receipt time."""
    from .information_v2 import stamp
    out=dict(raw)
    for name,pub in (("event","article_date"),("earnings","date_pub"),("filing","filing_date")):
        if name not in out:continue
        f=out[name]
        if "observed_at" not in f:
            out.pop(name);continue
        f=f.copy()
        receipt=f.observed_at.map(stamp)
        published=f[pub].map(lambda x:pd.Timestamp(x,tz="UTC") if pd.Timestamp(x).tzinfo is None else pd.Timestamp(x).tz_convert("UTC"))
        f=f.loc[(receipt<=cutoff)&(published<=receipt)].copy()
        if f.empty:
            out.pop(name);continue
        # All three archival adapters align the strictly following session.
        # Use a UTC date, not an aware timestamp (filing calendar is naive).
        f[pub]=receipt.loc[f.index].map(lambda t:t.date().isoformat())
        out[name]=f
    return out

def predict(state,prices,keys,raw,observed_before=None,*,failures=None):
    """Isolate recoverable optional prediction failures; shared inputs fail closed."""
    if state["schema"] not in (1,2,3,SCHEMA):raise ValueError("Unsupported research schema")
    if not state["models"]:return {}
    if keys.duplicated(["symbol","date"]).any():raise ValueError("Duplicate research prediction keys")
    if observed_before is not None:
        raw=observed_archives(raw,observed_before)
    # Shared inputs and core key matching are intentionally outside the boundary.
    frames,_,_=panels(prices,raw,only_world=state.get("only_world",False),include_world="neural_world" in state["models"])
    out={}
    for name,model in state["models"].items():
        if name not in NAMES:raise ValueError("Unknown research expert")
        if name not in (information.NAME,"headline"):
            if name not in frames:continue
            f=match(frames[name],keys)
            if f.empty:continue
        try:
            if name==information.NAME:
                records=raw.get(name,[])
                if observed_before is not None:
                    records=[r for r in records if r["observed"]<=observed_before]
                f=information.panel(records,keys,state.get("information_delay",0),observed_before)
                if f.empty:continue
                result=f[["symbol","date"]].assign(p=information.predict(model,f))
            elif name=="headline":
                result=headline_predictions(model,raw,keys,observed_before)
            elif name=="neural_world":
                result=neural_world.predict(model,f)
            else:
                if name=="factor":p=factor.predictions(model,f)["factor"]
                elif name=="event":p=event.predict(model,f)["joint"]
                elif name=="earnings":p=model["joint"].predict_proba(f[earnings.BASE+earnings.EARN])[:,1]
                elif name=="filing":p=model.predict_proba(f[earnings.BASE+filing.EXTRA])[:,1]
                elif name=="deep":p=predict_deep(model,f)
                else:p=transfer.predict(model,f)["ensemble_shrink"]
                result=f[["symbol","date"]].assign(p=p)
            if not result.empty:
                p=result.p.to_numpy()
                if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError("Invalid research probability")
                if result.duplicated(["symbol","date"]).any():raise ValueError("Duplicate research expert output keys")
            if not result.empty or name=="headline":out[name]=result
        except (RuntimeError,OSError,ValueError,FloatingPointError) as exc:
            # Never log raw provider/model exception text; preserve unknown faults.
            kind=type(exc).__name__
            detail={"status":"unavailable","reason":"optional_expert_failure","error_type":kind}
            if failures is not None:failures[name]=detail
            logging.getLogger(__name__).warning("Optional research expert %s unavailable (%s)",name,kind)
    return out

def evaluate_matched(state,pred,test,primary):
    result=catalog()
    reference=test[["symbol","date","target"]].copy()
    reference["primary"]=primary
    names=tuple(dict.fromkeys((*NAMES,*state["status"])))
    common=set(zip(reference.symbol,reference.date)); union=set()
    for name in names:
        keys=set(zip(pred[name].symbol,pred[name].date)) if name in pred else set()
        common&=keys;union|=keys
        report={**state["status"].get(name,{"status":"unavailable","reason":"older_research_schema"}),"weight":0.}
        f=reference.merge(pred.get(name,pd.DataFrame(columns=["symbol","date","p"])),on=["symbol","date"],how="inner",validate="one_to_one") if name in pred else reference.iloc[:0]
        report.update({"test_rows":len(f),"coverage":len(f)/len(reference) if len(reference) else 0.})
        if len(f):
            p=f.p.to_numpy(); b=f.primary.to_numpy(); n=np.full(len(f),.5)
            report.update({"metrics":{**evaluate(f.target,p),**date_scores(f,p)},
                           "matched_primary":{**evaluate(f.target,b),**date_scores(f,b)},
                           "matched_neutral":{**evaluate(f.target,n),**date_scores(f,n)},
                           "paired_brier_vs_primary":paired_block_ci(f,p,b,3,alpha=.05/len(names)),
                           "evidence":"exploratory_matched_subset_not_promotion"})
        if name=="neural_world" and len(f):
            report["world_transition_metrics"]={"scope":"direction_only_in_shared_holdout","scenario_metrics":"use scripts/world_model_benchmark.py"}
        if name==information.NAME and len(f):
            from .information_validation import diagnostics
            report["reliability"]=diagnostics(f.target,p)
        result["experts"][name]=report
    result["joint_coverage"]={"all_experts_rows":len(common),"all_experts_dates":len({d for _,d in common}),
        "any_expert_rows":len(union&set(zip(reference.symbol,reference.date))),"reference_rows":len(reference)}
    return result

def attach(report,state,pred,failures=None):
    lookup={name:{(s,d.date().isoformat()):float(p) for s,d,p in zip(f.symbol,f.date,f.p)}
            for name,f in pred.items()}
    world=pred.get("neural_world")
    scenarios={(s,d.date().isoformat()):v for s,d,v in zip(world.symbol,world.date,world.scenario)} if world is not None and "scenario" in world else {}
    for row in report["forecasts"]:
        key=(row["symbol"],row["as_of"])
        if key in scenarios:row["neural_world_scenarios"]=scenarios[key]
        row["research_experts"]={name:{"p_up":lookup.get(name,{}).get(key),"weight":0.,
            "status":"shadow_prediction" if key in lookup.get(name,{}) else "unavailable",
            "reason":None if key in lookup.get(name,{}) else (state["status"].get(name,{}).get("reason") or "no_eligible_current_observation")}
            for name in tuple(dict.fromkeys((*NAMES,*state["status"])))}
        for name,detail in (failures or {}).items():
            entry=row["research_experts"][name]
            if entry["status"]=="unavailable":
                entry["reason"]=detail["reason"]
                entry["error_type"]=detail["error_type"]
    if failures:report["research_expert_failures"]={name:dict(detail) for name,detail in failures.items()}
    return report
