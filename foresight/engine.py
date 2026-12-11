"""Frozen, reproducible candidate evaluation and prospective forecasts."""
from __future__ import annotations

import hashlib
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .prediction import before, dates_of, evaluate, reliability, paired_block_ci, fingerprint, VERSION
from .sessions import validate_sessions, latest_completed, target_session
from .intelligence import panel, select_nested, fit_family, raw_predictions, combine, fit_calibrator, probability, selected_features, stacked_probability
from .distribution import fit_distribution, predict_distribution, distribution_metrics
from .diagnostics import reference_profile, support, sensitivity, drift_report
from .evaluation import conditional_metrics, decision_diagnostics, date_scores, probability_support
from .stacking import fit_baselines, baseline_predictions, calibration_parts, fit_calibration_policy, fit_short_expert
from .context import split_context, context_complete
from .world_state import drift_reference as world_drift_reference
from .world_state_v3 import contract as world_v3_contract, profile as world_v3_profile, schema_version
from .observations import validate_bars
from .unified import fit_unified, forecast as unified_forecast, score as unified_score, fit_atoms
from .online import candidates as online_candidates, choose as choose_online, extract as extract_online, forecast_replay
from .diagnostics import grouped_sensitivity
from .temporal import fit_temporal
from . import cognitive_core as cognition

def normalize(prices, events, as_of):
    p=prices.copy()
    p["date"]=pd.to_datetime(p.date)
    if p.symbol.isna().any() or p.date.isna().any():
        raise ValueError("Missing symbol or session date")
    p["symbol"]=p.symbol.astype(str).str.strip().str.upper()
    for col in ("close","volume"):
        p[col]=pd.to_numeric(p[col],errors="raise")
    if (p.symbol=="").any() or not np.isfinite(p[["close","volume"]]).all().all() or (p.close<=0).any() or (p.volume<0).any():
        raise ValueError("Invalid price data")
    latest=latest_completed()
    cutoff=pd.Timestamp(as_of).normalize() if as_of else latest
    if cutoff>latest:
        raise ValueError("As-of date is after latest completed market session")
    if not as_of and (p.date>latest).any():
        raise ValueError("Prices contain future or incomplete sessions")
    p=p.loc[p.date<=cutoff].sort_values(["symbol","date"]).reset_index(drop=True)
    p=validate_bars(p)
    validate_sessions(p)
    e=events
    if e is not None and not e.empty:
        e=e.copy()
        e["available_on"]=pd.to_datetime(e.available_on)
        e=e.loc[e.available_on<=cutoff].sort_values(["symbol","available_on","event_id"]).reset_index(drop=True)
    return p,e

def split(data,horizon,holdout_start=None):
    dates=dates_of(data)
    minimum=max(420, 12*horizon+240)
    if len(dates)<minimum:
        raise ValueError(f"Need {minimum} complete labeled dates for nested validation")
    if holdout_start is None:
        test_start=dates[int(len(dates)*.8)]
    else:
        test_start=pd.Timestamp(holdout_start).normalize()
        if test_start not in dates:
            raise ValueError("Holdout start must be a labeled exchange-session date")
        if (dates<test_start).sum()<int(minimum*.8) or (dates>=test_start).sum()<max(40,4*horizon):
            raise ValueError("Explicit holdout does not leave sufficient development/test dates")
    dev=before(data,test_start)
    dev_dates=dates_of(dev)
    cal_start=dev_dates[int(len(dev_dates)*.75)]
    train=before(dev,cal_start)
    cal=dev.loc[dev.date>=cal_start]
    test=data.loc[data.date>=test_start]
    for name,part in (("training",train),("calibration",cal),("test",test)):
        if len(part)<50 or part.target.nunique()!=2:
            raise ValueError(f"Insufficient {name} observations/classes")
    return train,cal,test,cal_start,test_start

# Fixed planning floors and surplus allocation; no outcomes select dates.
# On the verified 2016-2026 archive these reproduce the reviewed A-F budget
# after 60 warm-up sessions and the final 3-session label tail.
CANDIDATE_FAMILY="2.0-cognitive"
CANDIDATE_STAGES=("A1","A2","A3","B","C","D1","D2","E1","E2")
CANDIDATE_MIN=(300,60,60,163,90,120,120,120,120)
CANDIDATE_SURPLUS=(515,65,62,86,35,1,4,1,3)
CANDIDATE_MIN_EVALUATION=252

def candidate_blocks(eligible,holdout_start,universe):
    """Allocate by distinct exchange sessions and enforce strict maturity."""
    from .sessions import sessions
    if holdout_start is None:
        raise ValueError("2.0-cognitive requires an explicit historical evaluation start")
    if eligible.empty or eligible.duplicated(["symbol","date"]).any():
        raise ValueError("Candidate requires unique nonempty origin keys")
    dates=pd.DatetimeIndex(dates_of(eligible))
    expected=sessions(dates[0],dates[-1]+pd.Timedelta(days=15))
    if not dates.equals(expected[:len(dates)]):
        raise ValueError("Candidate requires contiguous eligible exchange sessions")
    counts=eligible.groupby("date").symbol.nunique()
    if set(eligible.symbol)!=set(universe) or not counts.eq(len(set(universe))).all():
        raise ValueError("Candidate requires a complete target cohort on every origin")
    ends=dict(zip(expected[:-3],expected[3:]))
    if not eligible.label_end.eq(eligible.date.map(ends)).all():
        raise ValueError("Candidate requires exact three-session label maturity")
    cutoff=pd.Timestamp(holdout_start).normalize()
    if cutoff not in dates:
        raise ValueError("Candidate evaluation start must be a labeled exchange session")
    dev=dates[dates<cutoff];evaluation=dates[dates>=cutoff]
    minimum=sum(CANDIDATE_MIN)+3*len(CANDIDATE_STAGES)
    if len(dev)<minimum or len(evaluation)<CANDIDATE_MIN_EVALUATION:
        raise ValueError(f"Insufficient candidate block budget: need {minimum} development origins and {CANDIDATE_MIN_EVALUATION} evaluation origins")
    extra=len(dev)-minimum
    total=sum(CANDIDATE_SURPLUS)
    allocated=[extra*w//total for w in CANDIDATE_SURPLUS]
    remaining=extra-sum(allocated)
    order=sorted(range(len(allocated)),key=lambda i:(-(extra*CANDIDATE_SURPLUS[i]%total),i))
    for i in order[:remaining]:allocated[i]+=1
    parts={};audit={};cursor=0
    for name,floor,more in zip(CANDIDATE_STAGES,CANDIDATE_MIN,allocated):
        n=floor+3+more
        block=dev[cursor:cursor+n];cursor+=n
        boundary=dev[cursor] if cursor<len(dev) else cutoff
        part=eligible.loc[eligible.date.isin(block)&(eligible.label_end<boundary)].copy()
        actual=part.date.nunique()
        if actual!=n-3 or actual<floor or part.target.nunique()!=2:
            raise ValueError("Insufficient purged candidate stage "+name)
        parts[name]=part
        audit[name]={"start":part.date.min().date().isoformat(),
                     "end":part.date.max().date().isoformat(),
                     "label_end":part.label_end.max().date().isoformat(),
                     "next_start":boundary.date().isoformat(),
                     "raw_origins":n,"purged_origins":n-actual,
                     "dates":actual,"nonoverlapping_3session_windows":(actual+2)//3}
    test=eligible.loc[eligible.date>=cutoff].copy()
    if test.target.nunique()!=2:raise ValueError("Insufficient candidate evaluation classes")
    parts["F"]=test
    audit["F"]={"start":test.date.min().date().isoformat(),"end":test.date.max().date().isoformat(),
                "label_end":test.label_end.max().date().isoformat(),"next_start":None,
                "raw_origins":len(evaluation),"purged_origins":0,
                "dates":len(evaluation),"nonoverlapping_3session_windows":(len(evaluation)+2)//3}
    return parts,{"schema":1,"family":CANDIDATE_FAMILY,"horizon":3,
                  "selection":"fixed_date_budget_no_outcome_selection","stages":audit,
                  "evaluation_scope":"retrospective_exploratory_not_confirmatory",
                  "final_calibration_policy":"identity_prespecified",
                  "B_input_scope":"A1-trained arms and A3-selected reference; out-of-sample, no B refit of arms"}

def candidate_development(parts,reference_for,pred):
    """Freeze each learned policy before using it on the next stage."""
    b,c=parts["B"],parts["C"]
    # B arm probabilities are genuine OOS from A1, with the reference
    # mapping/policy selected on A3. C selects the B-fitted cognitive policy.
    state=cognition.fit(b,c,reference_for(b),reference_for(c),pred,pred,3)
    state["reference_selection_end"]=parts["A3"].label_end.max().date().isoformat()
    state["validation_design"]="A-F_purged_v1"
    def probabilities(name):
        rows=parts[name]
        return cognition.apply(state,rows,reference_for(rows),pred)[0]
    d1,d2=parts["D1"],parts["D2"]
    p1,p2=probabilities("D1"),probabilities("D2")
    unified,audit=fit_unified(parts["A1"],d1,d2,p1,p2,3)
    # Identity is predeclared rather than fitting a new mapping that would
    # invalidate the existing coherent signed distribution and ledger mix.
    # E1 assesses calibration; E2 estimates support and assesses fixed risk.
    e1,e2=parts["E1"],parts["E2"]
    q1,q2=probabilities("E1"),probabilities("E2")
    support_state=probability_support(e2.target,q2)
    diagnostics={"E1_probability_assessment":evaluate(e1.target,q1),
                 "E2_probability_assessment":evaluate(e2.target,q2),
                 "E2_fixed_distribution_assessment":unified_score(unified,e2,q2,3),
                 "E2_support_scope":"post_gate_fixed_policy"}
    return state,unified,audit,support_state,diagnostics

def baselines(train,test):
    prior=float(train.target.mean())
    stats=train.groupby("symbol").target.agg(["sum","count"])
    ticker=(stats["sum"]+30*prior)/(stats["count"]+30)
    cols=["ret5","ret20","vol20"]
    momentum=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                           LogisticRegression(C=.1,max_iter=1000,random_state=42))
    momentum.fit(train[cols],train.target.astype(int))
    return {"historical":np.full(len(test),prior),"neutral":np.full(len(test),.5),
            "ticker_prior":test.symbol.map(ticker).fillna(prior).to_numpy(),
            "momentum":momentum.predict_proba(test[cols])[:,1],
            "trailing_frequency":test.horizon_up_rate60.fillna(prior).clip(1e-6,1-1e-6).to_numpy()}

def date_loss(frame,p):
    d=pd.DataFrame({"date":frame.date.to_numpy(),"loss":(p-frame.target.to_numpy())**2})
    return float(d.groupby("date").loss.mean().mean())

def gate(test,p,base,horizon,calibrated):
    score={**evaluate(test.target,p),**date_scores(test,p)}
    scores={name:{**evaluate(test.target,v),**date_scores(test,v)} for name,v in base.items()}
    intervals={name:paired_block_ci(test,p,v,horizon,alpha=.05/len(base)) for name,v in base.items()}
    passed=bool(calibrated and all(intervals[n]["ci95"] is not None and intervals[n]["ci95"][1]<0
                    and score["date_brier"]<scores[n]["date_brier"] and score["date_log_loss"]<scores[n]["date_log_loss"]
                    and score["brier"]<scores[n]["brier"] and score["log_loss"]<scores[n]["log_loss"]
                    for n in base))
    return passed,score,scores,intervals

def run(prices,events=None,horizon=3,registry=None,as_of=None,holdout_start=None,research_dir=None,observed_before=None,pit_config=None,*,model_family=None):
    if model_family not in (None,CANDIDATE_FAMILY):raise ValueError("Unknown training model family")
    candidate=model_family==CANDIDATE_FAMILY
    if candidate and horizon!=3:raise ValueError("2.0-cognitive requires a three-session horizon")
    if not isinstance(horizon,int) or not 1<=horizon<=30:
        raise ValueError("Horizon must be an integer from 1 to 30 sessions")
    prices,events=normalize(prices,events,as_of)
    targets,context=split_context(prices)
    data,cols=panel(prices,events,horizon)
    from .clock import observation_cutoff
    observation_cutoff(data.date.max(),observed_before)
    pit_contract=pit_manifest=None
    if pit_config is not None:
        from .pit_bridge import augment,coverage
        data,cols,pit_contract,pit_manifest=augment(data,cols,pit_config,observed_before)
    eligible=data.loc[context_complete(data,cols)].dropna(subset=["ret60","vol20","target","label_end","future_return"])
    if candidate:
        parts,chronology=candidate_blocks(eligible,holdout_start,targets.symbol.unique())
        train,test=parts["A1"],parts["F"]
        cal=pd.concat([parts[n] for n in CANDIDATE_STAGES[1:]]).sort_index()
        cal_start,test_start=parts["A2"].date.min(),test.date.min()
    else:
        train,cal,test,cal_start,test_start=split(eligible,horizon,holdout_start)
    if pit_contract is not None and (any(coverage(part)<.8 for part in (train,cal,test)) or coverage(data.loc[data.date==data.date.max()])!=1.):
        raise ValueError("PIT research requires 80% complete price-feature coverage in each partition")
    recipes,weights,regimes,inner_scores,audit,stack,stack_audit=select_nested(train,cols)
    models=fit_family(train,cols,recipes)
    early,late=(parts["A2"],parts["A3"]) if candidate else calibration_parts(cal)
    base_state=fit_baselines(train)
    short_expert=fit_short_expert(train,cols)
    temporal=fit_temporal(train,cols)
    intermediate={"models":models,"features":cols,"weights":weights,"regime_weights":regimes,
                  "stack_weights":stack,"baseline_state":base_state,"short_expert":short_expert,"temporal":temporal}
    early_p,_=stacked_probability(intermediate,early)
    late_p,_=stacked_probability(intermediate,late)
    # Keep reference selection independent of the later cognitive gate.
    independent=False
    if not candidate and horizon==3 and early.date.nunique()>=100 and late.date.nunique()>=90:
        rf,rs=calibration_parts(early)
        cf,cg=calibration_parts(late)
        independent=(rf.target.nunique()==2 and cf.date.nunique()>=cognition.MIN_FIT_DATES and cg.date.nunique()>=cognition.MIN_GATE_DATES)
    if independent:
        raw_early=pd.Series(early_p,index=early.index)
        ref_select=rs
        ref_select_p=raw_early.loc[rs.index].to_numpy()
        calibrator,calibration_policy,calibration_scores=fit_calibration_policy(rf,rs,raw_early.loc[rf.index].to_numpy(),ref_select_p)
    else:
        ref_select=late;ref_select_p=late_p
        calibrator,calibration_policy,calibration_scores=fit_calibration_policy(early,late,early_p,late_p)
    from .stacking import apply_calibration
    early_cal=apply_calibration(early_p,calibrator,calibration_policy)
    late_cal=apply_calibration(late_p,calibrator,calibration_policy)
    intermediate["replay_start"]=cal_start.date().isoformat()
    # Frozen base experts generate the replay; no early/late labels fit them.
    replay_frame,replays=online_candidates(intermediate,data)
    selection_p=apply_calibration(ref_select_p,calibrator,calibration_policy)
    online_policy,online_scores=choose_online(replay_frame,replays,ref_select,selection_p)
    if online_policy!="static":
        early_cal,*_=extract_online(replay_frame,replays[online_policy],early)
        late_cal,*_=extract_online(replay_frame,replays[online_policy],late)
    from . import research_hub as research
    shadow=raw=hashes=cognitive=None
    research_test={}
    if horizon==3:
        raw,hashes=research.inputs(research_dir)
        shadow=research.fit(prices,train,raw,cal_start,only_world=research_dir is None)
        if candidate:
            post_reference=pd.concat([parts[n] for n in ("B","C","D1","D2","E1","E2")]).sort_index()
            cal_pred=research.predict(shadow,prices,post_reference,raw)
            def reference_for(rows):
                if online_policy!="static":
                    return extract_online(replay_frame,replays[online_policy],rows)[0]
                raw_p,_=stacked_probability(intermediate,rows)
                return apply_calibration(raw_p,calibrator,calibration_policy)
            cognitive,unified,unified_audit,candidate_support,diagnostics=candidate_development(parts,reference_for,cal_pred)
            chronology["diagnostics"]=diagnostics
        else:
            cal_pred=research.predict(shadow,prices,cal,raw)
        if candidate:
            pass  # The A-F path already froze the gate before D/E.
        elif independent:
            raw_late=pd.Series(late_cal,index=late.index)
            cognitive=cognition.fit(cf,cg,raw_late.loc[cf.index].to_numpy(),raw_late.loc[cg.index].to_numpy(),cal_pred,cal_pred,horizon)
            cognitive["reference_selection_end"]=ref_select.label_end.max().date().isoformat()
            cognitive["validation_design"]="four_purged_development_blocks"
        else:
            cognitive=cognition.fit(early.iloc[:0],late,[],late_cal,{},cal_pred,horizon)
            cognitive["reason"]="insufficient_independent_cognitive_blocks"
            cognitive["validation_design"]="reference_fallback"
        if not candidate:
            early_cal,_=cognition.apply(cognitive,early,early_cal,cal_pred)
            late_cal,_=cognition.apply(cognitive,late,late_cal,cal_pred)
        research_test=research.predict(shadow,prices,test,raw)
    if not candidate:
        unified,unified_audit=fit_unified(train,early,late,early_cal,late_cal,horizon)
    bundle={"version":VERSION,"horizon":horizon,"features":cols,"models":models,
            "calibrator":calibrator,"weights":weights,"regime_weights":regimes,
            "stack_weights":stack,"baseline_state":base_state,"short_expert":short_expert,"temporal":temporal,"calibration_policy":calibration_policy,
            "unified":unified,"replay_start":cal_start.date().isoformat(),"online_policy":online_policy,
            "financial_features":bool(events is not None and not events.empty and events.kind.isin(["revenue","net_income"]).any()),
            "profile":reference_profile(train,cols),
             "world_state_profile":world_drift_reference(train),
             "world_state_v3_profile":world_v3_profile(train),
             "world_state_contract":world_v3_contract(),
            "event_features":bool(events is not None and not events.empty),
            "training_universe":sorted(train.symbol.unique()),
            "data_universe":sorted(targets.symbol.unique()),
            "context_universe":sorted(context.symbol.unique()),
            "selected_features":selected_features(next(iter(models.values()))),
            "environment":{"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__},
            "trained_until":train.label_end.max().date().isoformat(),
            "calibrated_until":cal.label_end.max().date().isoformat(),
            "holdout_start":test_start.date().isoformat(),
            "holdout_end":test.label_end.max().date().isoformat()}
    if pit_contract is not None:
        bundle["pit_contract"]=pit_contract
        bundle["pit_training_lineage"]=pit_manifest["source_rows_sha256"]
    from .intelligence import expert_predictions
    expert_test,_=expert_predictions(bundle,test)
    static_test_p,_=probability(bundle,test)
    reference_p,spread,_,_=forecast_replay(bundle,data,test)
    p,_=cognition.apply(cognitive,test,reference_p,research_test)
    joint=unified_forecast(unified,test,p,horizon)
    q,mean=joint["q"],joint["mean"]
    baseline=baseline_predictions(base_state,test)
    # Policy support is estimated on development calibration only, never the final holdout.
    if candidate:
        bundle["probability_support"]=candidate_support
        bundle["model_family"]=CANDIDATE_FAMILY
        bundle["candidate_chronology"]=chronology
    else:
        policy_p=late_cal
        bundle["probability_support"]=probability_support(late.target,policy_p)
    bundle["model_version_context"]="historical research; no trading signal"
    approved,score,scores,intervals=gate(test,p,baseline,horizon,True)
    dist=unified_score(unified,test,p,horizon)
    # Coherent baseline distributions use training-only signed atoms and the
    # historical baseline probability; no holdout calibration.
    ref=fit_atoms(train,horizon,"scaled",False)
    static=fit_atoms(train,horizon,"static",False)
    base_dist=unified_score(ref,test,baseline["historical"],horizon)
    static_dist=unified_score(static,test,baseline["historical"],horizon)
    distribution_ok=(.85<=dist["coverage90"]<=.95 and
                     dist["crps"]<min(base_dist["crps"],static_dist["crps"]) and
                     dist["interval_score"]<min(base_dist["interval_score"],static_dist["interval_score"]))
    bundle["historical_evidence"]=bool(not candidate and approved and registry is not None)
    bundle["distribution_evidence"]=bool(not candidate and distribution_ok)
    bundle["prices_sha256"]=fingerprint(prices)
    bundle["events_sha256"]=fingerprint(events) if events is not None else None
    from .identity import implementation
    bundle["implementation_sha256"]=implementation()
    bundle["model_id"]=hashlib.sha256(json.dumps({
        "implementation_sha256":bundle["implementation_sha256"],
        "pit_contract":pit_contract,"pit_lineage":bundle.get("pit_training_lineage"),
        "version":VERSION,"horizon":horizon,"prices":bundle["prices_sha256"],
        "events":bundle["events_sha256"],"recipes":recipes,"features":cols,
        "world_state_contract":bundle["world_state_contract"]["sha256"],
        "holdout_start":bundle["holdout_start"],"holdout_end":bundle["holdout_end"],
        "numpy":np.__version__,"sklearn":sklearn.__version__,
        "pandas":pd.__version__},sort_keys=True).encode()).hexdigest()[:24]
    if candidate:
        bundle["model_id"]=hashlib.sha256(json.dumps({"base":bundle["model_id"],"family":CANDIDATE_FAMILY,
            "chronology":chronology},sort_keys=True,allow_nan=False).encode()).hexdigest()[:24]
    bundle["synthetic"]=bool(prices.symbol.str.startswith("DEMO_").any())
    scored=test[["date","symbol","regime","target"]].copy()
    scored["p"]=p
    by_symbol={str(k):{"rows":len(v),**evaluate(v.target,v.p)} for k,v in scored.groupby("symbol")}
    by_regime={str(k):{"rows":len(v),**evaluate(v.target,v.p)} for k,v in scored.groupby("regime")}
    report={"version":VERSION,"model_id":bundle["model_id"],"horizon_sessions":horizon,
            "target":"strictly positive adjusted close-to-close return",
            "features":cols,"holdout_start":bundle["holdout_start"],"holdout_end":bundle["holdout_end"],
            "train_rows":len(train),"test_rows":len(test),"final_train_rows":len(train),
            "evaluation_keys_sha256":fingerprint(test[["symbol","date","label_end","target"]].reset_index(drop=True)),
            "metrics":{"model":score,"baseline":scores["historical"],"baselines":scores},
            "selection":{"weights":weights,"regime_weights":regimes,"recipes":recipes,
                         "inner_log_loss":inner_scores,"outer_folds":audit,"stack_weights":stack,"stack_audit":stack_audit,
                         "temporal":{"features":temporal["features"],"neural_converged":temporal["neural_converged"],"fit_scope":"training only"},
                         "selection_end":train.date.max().date().isoformat(),
                         "selected_features":bundle["selected_features"],
                         "feature_stability":{col:sum(col in fold["features"] for fold in audit)/len(audit) for col in cols}},
            "calibration":{"historical":{"calibration_start":cal_start.date().isoformat(),
                          "calibration_rows":len(cal),"calibration_method":calibration_policy,"policy_selection_start":ref_select.date.min().date().isoformat(),"policy_scores":calibration_scores},
                           "holdout_reliability":reliability(test.target,p)},
            "distribution":{"model":dist,"baseline":base_dist,"static_baseline":static_dist,"passed":bool(distribution_ok),
                            "unified_policy":{"mode":unified["mode"],"recent":unified["recent"],"multiplier":unified["multiplier"],"negative_multiplier":unified.get("negative_multiplier",1.),
                                              "positive_multiplier":unified.get("positive_multiplier",1.),"development_coverage90":unified.get("calibration_coverage90")},
                            "selection":unified_audit,"nominal_coverage":.9},
            "evidence":{"passed":bool(approved),"reason":"historical_evidence_only" if approved else "no_robust_baseline_advantage",
                        "paired_brier":intervals,"familywise_alpha":.05,
                        "mean_model_disagreement":float(spread.mean())},
            "holdout_by_symbol":by_symbol,"holdout_by_regime":by_regime,
            "expert_diagnostics":{name:evaluate(test.target,values) for name,values in expert_test.items()},
            "online_learning":{"selected_policy":online_policy,"development_log_loss":online_scores,
                "static_reference":evaluate(test.target,static_test_p),
                "candidate_diagnostics":{name:evaluate(test.target,extract_online(replay_frame,r,test)[0]) for name,r in replays.items()},
                "scope":"Delayed-feedback replay: prior matured evaluation outcomes update weights, never future outcomes. Not prospective."},
            "conditional_evaluation":conditional_metrics(test,p,q,mean,baseline),
            "selective_evaluation":decision_diagnostics(test,p,spread,bundle),
            "research_only":True,
            "context_universe":bundle["context_universe"],
            "reproducibility":{"seed":42,"prices_sha256":bundle["prices_sha256"],
                               "events_sha256":bundle["events_sha256"],
                               "python":platform.python_version(),"sklearn":sklearn.__version__,
                               "pandas":pd.__version__,"numpy":np.__version__},
            "warnings":["Research only; no investment advice or established trading edge.",
                        "Base estimators remain frozen; selected online policy may adapt only to strictly matured past labels.",
                        "All forecasts are research-only until prospective validation is established; no approval from historical evidence alone.",
                        "Intervals are empirical; dependent market returns violate exchangeability.",
                        "Survivorship and vendor revisions require a point-in-time licensed dataset.",
                        "Source coverage, revisions, and current universe are not independently certified.",
                        "Repeated external holdout access cannot be prevented."]}
    if pit_contract is not None:
        report["pit_data"]={"contract":pit_contract,"manifest":pit_manifest,
                            "coverage":{k:coverage(v) for k,v in (("train",train),("calibration",cal),("test",test))}}
    if candidate:
        report["model_family"]=CANDIDATE_FAMILY
        report["candidate_chronology"]=chronology
        report["evidence"].update(passed=False,reason="candidate_exploratory_consumed_history")
    report["research"]=research.catalog("three_session_only" if horizon!=3 else "research_not_requested")
    if shadow is not None:
        bundle["research_shadow"]=shadow
        bundle["research_input_hashes"]=hashes
        bundle["cognitive_core"]=cognitive
        bundle["model_id"]=hashlib.sha256(json.dumps({"primary":bundle["model_id"],"research_schema":research.SCHEMA,
            "inputs":hashes,"cognitive_core":cognitive},sort_keys=True).encode()).hexdigest()[:24]
        report["model_id"]=bundle["model_id"]
        report["research"]=research.evaluate_matched(shadow,research_test,test,reference_p)
        report["research"]["input_hashes"]=hashes
        report["cognitive_core"]={**cognitive,"holdout_integrated":evaluate(test.target,p),
            "holdout_reference":evaluate(test.target,reference_p),
            "holdout_paired_brier":paired_block_ci(test,p,reference_p,horizon),
            "holdout_scope":"evaluation_only_never_policy_selection"}
    if not registry:
        report["evidence"]["passed"]=False
        report["evidence"]["reason"]="unregistered_experiment"
    if registry:
        from .registry import register
        report["registry"]=register(registry,bundle,report)
        if not report["registry"]["fresh_holdout"]:
            report["evidence"]["passed"]=False
            report["evidence"]["reason"]="reused_holdout"
            bundle["historical_evidence"]=False
    cut=observation_cutoff(data.date.max().date().isoformat(),observed_before)
    live_pred={};live_failures={}
    if "research_shadow" in bundle:
        keys=data.loc[data.date==data.date.max(),["symbol","date"]]
        live_pred=research.predict(shadow,prices,keys,raw,cut,failures=live_failures)
    report.update(forecast_panel(bundle,data,live_pred))
    report["observation_cutoff"]=cut.isoformat()
    report["receipt_evidence"]={"features":"observed_auxiliary_only" if pit_contract else "historical_vendor_bars","target":"legacy_adjusted_close","online_replay":"historical_label_maturity_not_receipt_certified"}
    if "research_shadow" in bundle:research.attach(report,shadow,live_pred,live_failures)
    from .reasoning import attach as attach_reasoning
    from .lifecycle import annotate
    return annotate(attach_reasoning(report))

def forecast_panel(bundle,data,research_pred=None):
    latest_date=data.date.max()
    latest=data.loc[data.date==latest_date].dropna(subset=["ret60","vol20"])
    if latest.empty:
        raise ValueError("No current observations with sufficient history")
    if latest_date<=pd.Timestamp(bundle["calibrated_until"]):
        raise ValueError("Cannot forecast before model calibration labels mature")
    reference_p,spread,online_weights,matured=forecast_replay(bundle,data,latest)
    p,cognitive_details=cognition.apply(bundle.get("cognitive_core"),latest,reference_p,research_pred or {})
    world=(research_pred or {}).get("neural_world")
    world_ood={(s,d):bool(v.get("out_of_distribution")) for s,d,v in zip(world.symbol,world.date,world.scenario)} if world is not None and "scenario" in world else {}
    joint=unified_forecast(bundle["unified"],latest,p,bundle["horizon"])
    q,mean=joint["q"],joint["mean"]
    end=target_session(latest_date,bundle["horizon"]).date().isoformat()
    stale=latest_date<latest_completed()
    recent_dates=dates_of(data)[-20:]
    recent=data.loc[data.date.isin(recent_dates)].dropna(subset=["ret60","vol20"])
    drift=drift_report(bundle["profile"],recent)
    world_report=None
    if "world_state_profile" in bundle:
        from .world_state import contract, drift as world_drift, STATES
        world_report={"contract":contract(),"drift":world_drift(bundle["world_state_profile"],recent),
                      "states":list(STATES),"probability_semantics":"descriptive_unvalidated"}
    if "world_state_v3_profile" in bundle:
        from .world_state_v3 import drift as world_v3_drift
        world_report["contract"]=bundle["world_state_contract"]
        world_report["distribution_drift"]=world_v3_drift(bundle["world_state_v3_profile"],recent)
    changed_universe=set(latest.symbol)!=set(bundle.get("data_universe",latest.symbol))
    out=[]
    baseline_live=baseline_predictions(bundle["baseline_state"],latest)
    from .intelligence import expert_predictions
    experts_live,_=expert_predictions(bundle,latest)
    for i,(_,row) in enumerate(latest.iterrows()):
        reasons=["prospective_validation_required"]
        if not bundle["historical_evidence"]: reasons.append("no_robust_historical_advantage")
        if not bundle["distribution_evidence"]: reasons.append("distribution_not_validated")
        if bundle["synthetic"]: reasons.append("synthetic_training")
        if stale: reasons.append("stale_or_historical_input")
        if changed_universe: reasons.append("changed_cross_section_universe")
        if not context_complete(latest.iloc[[i]],bundle["features"]).iloc[0]: reasons.append("missing_context_session")
        if any(pd.isna(row[c]) for c in ("macro_yield3m","macro_yield2y","macro_yield10y") if c in bundle["features"]): reasons.append("missing_recent_macro_data")
        if row.symbol not in bundle.get("training_universe", [row.symbol]): reasons.append("unseen_symbol")
        if spread[i]>.2: reasons.append("model_disagreement")
        if world_ood.get((row.symbol,row.date),False):reasons.append("neural_world_outside_memory_support")
        if abs(p[i]-.5)<.05: reasons.append("near_neutral_probability")
        if bundle["online_policy"]=="static" and bundle["stack_weights"]=={"neutral":1.0}: reasons.append("neutral_expert_only")
        bin_index=min(int(p[i]*10),9)
        empirical=bundle.get("probability_support",{}).get(str(bin_index))
        if empirical is None or empirical["count"]<30 or abs(empirical["observed_frequency"]-empirical["mean_probability"])>.15:
            reasons.append("weak_empirical_probability_support")
        s=support(bundle["profile"],row)
        if s["outlier_fraction"]>.2 or s["unexpected_missing"]: reasons.append("outside_training_support")
        if bundle["financial_features"] and (pd.isna(row.revenue) or pd.isna(row.net_income)):
            reasons.append("incomplete_financial_features")
        out.append({"symbol":row.symbol,"as_of":latest_date.date().isoformat(),"target_session":end,
                    "reference_close":float(row.close),"p_up":float(p[i]),"p_not_up":float(1-p[i]),
                    "expected_return":float(mean[i]),"median_return":float(q[i,1]),
                    "baseline_probabilities":{name:float(values[i]) for name,values in baseline_live.items()},
                    "expert_probabilities":{name:float(values[i]) for name,values in experts_live.items()},
                    "p_loss_3pct":float(joint["p_loss_3pct"][i]),"p_gain_3pct":float(joint["p_gain_3pct"][i]),
                    "return_interval90":[float(q[i,0]),float(q[i,2])],
                    "model_disagreement":float(spread[i]),"regime":row.regime,"support":s,
                    "development_probability_bin":empirical,
                    "sensitivity":sensitivity(bundle,latest.iloc[[i]],reference_p[i]) if online_weights is None else sensitivity({**bundle,"stack_weights":online_weights[i],"calibration_policy":"identity"},latest.iloc[[i]],reference_p[i]),
                    "sensitivity_scope":"reference_core_only",
                    "group_sensitivity":grouped_sensitivity(bundle if online_weights is None else {**bundle,"stack_weights":online_weights[i],"calibration_policy":"identity"},latest.iloc[[i]],reference_p[i]),
                    "online_policy":bundle["online_policy"],"online_weights":online_weights[i] if online_weights is not None else None,
                    "matured_feedback_cohorts":int(matured[i]) if matured is not None else None,
                    "status":"abstain" if reasons else "research_signal","abstention_reasons":reasons})
        if cognitive_details[i] is not None:out[-1]["cognitive_core"]=cognitive_details[i]
    from .causal_research import study
    scenarios=study(data,latest_date,bundle["horizon"])
    return {"forecast_as_of":latest_date.date().isoformat(),"forecasts":out,"scenario_research":scenarios,
            **({"world_state":world_report} if world_report is not None else {}),
            "drift":drift,"drift_window_sessions":len(recent_dates),"excluded_stale_symbols":sorted(set(data.symbol)-set(latest.symbol))}

def predict_saved(bundle,prices,events=None,as_of=None,research_dir=None,observed_before=None,pit_config=None):
    with threadpool_limits(limits=1):
        prices,events=normalize(prices,events,as_of)
        targets,context=split_context(prices)
        if sorted(context.symbol.unique())!=bundle.get("context_universe",[]):
            raise ValueError("Context universe differs from registered model")
        version=schema_version(bundle["features"])
        if version==3 and bundle.get("world_state_contract",{}).get("sha256")!=world_v3_contract()["sha256"]:
            raise ValueError("World-state contract mismatch; retain original model environment")
        data,cols=panel(prices,events,bundle["horizon"],world_version=version)
        pit_manifest=None
        if "pit_contract" in bundle:
            if pit_config is None:raise ValueError("Frozen model requires PIT warehouse configuration")
            from .pit_bridge import augment,coverage
            data,cols,_,pit_manifest=augment(data,cols,pit_config,observed_before,bundle["pit_contract"])
            if coverage(data.loc[data.date==data.date.max()])!=1.:
                raise ValueError("Current PIT coverage is incomplete")
        elif pit_config is not None:
            raise ValueError("Frozen model was not trained with PIT inputs")
        if bundle["version"]!=VERSION:
            raise ValueError("Registered model uses a different engine version; retain its original environment")
        if cols!=bundle["features"]:
            raise ValueError("Feature schema differs from registered model")
        from .clock import observation_cutoff
        cut=observation_cutoff(data.date.max().date().isoformat(),observed_before)
        from . import research_hub as research
        pred={};failures={};raw=hashes=shadow=None
        if "research_shadow" in bundle:
            raw,hashes=research.inputs(research_dir)
            shadow=bundle["research_shadow"]
            keys=data.loc[data.date==data.date.max(),["symbol","date"]]
            pred=research.predict(shadow,prices,keys,raw,cut,failures=failures)
        report={"version":bundle["version"],"model_id":bundle["model_id"],
                "horizon_sessions":bundle["horizon"],**forecast_panel(bundle,data,pred)}
        if "cognitive_core" in bundle:report["cognitive_core"]=bundle["cognitive_core"]
        if bundle.get("model_family")==CANDIDATE_FAMILY:
            report["model_family"]=CANDIDATE_FAMILY
            report["candidate_chronology"]=bundle["candidate_chronology"]
        report["observation_cutoff"]=cut.isoformat()
        report["receipt_evidence"]={"features":"observed_auxiliary_only" if pit_manifest is not None else "historical_vendor_bars","target":"legacy_adjusted_close","online_replay":"historical_label_maturity_not_receipt_certified"}
        if pit_manifest is not None:report["pit_data"]={"contract":bundle["pit_contract"],"manifest":pit_manifest}
        report["research"]=research.catalog("no_registered_shadow_models")
        if "research_shadow" in bundle:
            report["research"]={"schema":research.SCHEMA,"mode":"shadow_only","experts":shadow["status"],"input_hashes":hashes}
            research.attach(report,shadow,pred,failures)
        from .reasoning import attach as attach_reasoning
        from .lifecycle import annotate
        return annotate(attach_reasoning(report))
