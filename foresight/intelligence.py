"""Independent features, bounded model search, adaptive probability ensemble."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .core import metrics
from .context import split_context, add_context
from .observations import add_bar_features
from .events import add_filing_features
from .economic import macro_features
from .fundamental import fundamental_features
from .temporal import add_sequences, fit_temporal, temporal_predictions
from .prediction import before, dates_of, build_panel as legacy_panel, clipped, logit

SEED = 42
RECIPES = ("linear_weak", "linear_strong", "boost_small", "boost_medium",
           "trees_small", "trees_medium")
FAMILIES = {"linear": RECIPES[:2], "boost": RECIPES[2:4], "trees": RECIPES[4:]}
NEW_FEATURES = ["ret2", "ret40", "downside_vol20", "volume_z20", "drawdown60",
                "trend20_60", "relative_ret60", "universe_breadth",
                "universe_vol_ratio", "volatility_rank", "momentum_rank",
                "return_skew20", "return_autocorr20", "horizon_up_rate60",
                "horizon_return_mean60", "horizon_return_std60", "relative_volume_rank",
                "ret3", "shock1", "shock3", "vol3_20", "reversal3_20",
                "volume_pressure3", "recent_up_fraction10"]


def _legacy_panel(prices, events, horizon):
    targets,context=split_context(prices)
    frame, cols = legacy_panel(targets, events, horizon)
    g = frame.groupby("symbol", sort=False)
    for lag in (2, 3, 40):
        frame[f"ret{lag}"] = g.close.pct_change(lag, fill_method=None)
    frame["shock1"]=frame.ret1/frame.vol20.replace(0,np.nan)
    frame["shock3"]=frame.ret3/(frame.vol20.replace(0,np.nan)*np.sqrt(3))
    frame["vol3_20"]=g.ret1.transform(lambda x:x.rolling(3).std())/frame.vol20.replace(0,np.nan)
    frame["reversal3_20"]=frame.ret3-frame.ret20*3/20
    frame["volume_pressure3"]=(np.sign(frame.ret1)*frame.volume_ratio).groupby(frame.symbol).transform(lambda x:x.rolling(3).mean())
    frame["recent_up_fraction10"]=(frame.ret1>0).astype(float).where(frame.ret1.notna()).groupby(frame.symbol).transform(lambda x:x.rolling(10).mean())
    frame["downside_vol20"] = g.ret1.transform(lambda s: s.clip(upper=0).rolling(20).std())
    volume_mean = g.volume.transform(lambda s: s.rolling(20).mean())
    volume_std = g.volume.transform(lambda s: s.rolling(20).std()).replace(0, np.nan)
    frame["volume_z20"] = (frame.volume-volume_mean)/volume_std
    frame["drawdown60"] = frame.close/g.close.transform(lambda s: s.rolling(60).max())-1
    frame["trend20_60"] = (g.close.transform(lambda s: s.rolling(20).mean()) /
                           g.close.transform(lambda s: s.rolling(60).mean())-1)
    frame["return_skew20"] = g.ret1.transform(lambda s: s.rolling(20).skew())
    frame["return_autocorr20"] = g.ret1.transform(lambda s: s.rolling(20).corr(s.shift(1)))
    # Avoid absolute adjusted-price levels: future corporate actions can
    # retroactively rescale them. Use trailing returns and relative volume.
    past_h = g.close.pct_change(horizon, fill_method=None)
    past_up = (past_h > 0).astype(float).where(past_h.notna())
    by_symbol = frame.symbol
    frame["horizon_up_rate60"] = past_up.groupby(by_symbol).transform(
        lambda x: (x.rolling(60, min_periods=30).sum()+5)/(x.rolling(60, min_periods=30).count()+10))
    frame["horizon_return_mean60"] = past_h.groupby(by_symbol).transform(lambda x: x.rolling(60,min_periods=30).mean())
    frame["horizon_return_std60"] = past_h.groupby(by_symbol).transform(lambda x: x.rolling(60,min_periods=30).std())
    frame["future_return"] = g.close.shift(-horizon)/frame.close-1
    dates = frame.groupby("date", sort=False)
    frame["relative_ret60"] = frame.ret60-dates.ret60.transform("median")
    frame["universe_breadth"] = dates.ret20.transform(lambda x: (x.dropna()>0).mean())
    frame["universe_vol_ratio"] = dates.vol_ratio.transform("median")
    frame["volatility_rank"] = dates.vol20.rank(pct=True)
    frame["momentum_rank"] = dates.ret20.rank(pct=True)
    frame["relative_volume_rank"] = dates.volume_ratio.rank(pct=True)
    # Regime proxy uses contemporaneous cross-sectional information only.
    market_trend = dates.ret20.transform("median")
    high = frame.universe_vol_ratio > 1.25
    frame["regime"] = np.select([high, market_trend > .02, market_trend < -.02],
                                ["volatile", "uptrend", "downtrend"], default="range")
    frame,bar_cols=add_bar_features(frame)
    frame,filing_cols=add_filing_features(frame,events)
    frame,context_cols=add_context(frame,context)
    frame,fund_cols=fundamental_features(frame,events)
    frame,macro_cols=macro_features(frame,events)
    frame,seq_cols=add_sequences(frame)
    return frame.replace([np.inf,-np.inf],np.nan), cols + NEW_FEATURES + bar_cols + filing_cols + context_cols + fund_cols + macro_cols + seq_cols


def panel(prices, events, horizon, *, world_version=3):
    """New training uses V3; saved bundles retain versioned feature semantics."""
    frame,cols=_legacy_panel(prices,events,horizon)
    if world_version==1:return frame,cols
    if world_version not in (2,3):raise ValueError("Unknown world-state feature version")
    from .world_state import build
    _,context=split_context(prices)
    frame,new=build(frame,context,horizon)
    # Preserve the old feature names for downstream interfaces but correct
    # their definitions only in the explicitly versioned V2 panel.
    frame["downside_vol20"]=frame["ws_v2_downside_rms20"]
    frame["shock1"]=frame["ws_v2_shock1_prior"]
    frame["shock3"]=frame["ws_v2_shock3_prior"]
    frame["volume_z20"]=frame["ws_v2_volume_surprise20"]
    # Legacy sequence volume channel must reflect the same revised definition.
    seq=[c for c in cols if c.startswith("seq_")]
    frame,actual=add_sequences(frame.drop(columns=seq))
    if seq!=actual:raise ValueError("Temporal feature schema changed")
    if world_version==3:
        from .world_state_v3 import build as build_v3
        frame,extra=build_v3(frame,context,horizon)
        new+=extra
    return frame,cols+new


def estimator(name):
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if name.startswith("linear"):
        return make_pipeline(impute(), StandardScaler(),
            LogisticRegression(C=.1 if name.endswith("weak") else 1., max_iter=1000, random_state=SEED))
    if name.startswith("boost"):
        return HistGradientBoostingClassifier(max_iter=70, learning_rate=.07,
            max_leaf_nodes=7 if name.endswith("small") else 15, min_samples_leaf=30,
            l2_regularization=3., early_stopping=False, random_state=SEED)
    if name.startswith("trees"):
        return make_pipeline(impute(), ExtraTreesClassifier(n_estimators=64,
            max_depth=5 if name.endswith("small") else 9, min_samples_leaf=15,
            max_features=.8, n_jobs=1, random_state=SEED))
    raise ValueError(f"Unknown recipe {name}")


def select_features(frame, cols):
    """Fit a conservative missingness, constant and redundancy filter on train only."""
    from .world_state_v3 import MARKER, select
    if MARKER in cols:return select(frame,cols)
    keep=[]
    for col in cols:
        if col.startswith("seq_"): continue  # separate temporal experts own these
        x=frame[col]
        if x.notna().mean() < (.6 if col.startswith('ws_v2_') else .1) or x.nunique(dropna=True)<2:
            continue
        redundant=False
        for previous in keep:
            common=x.notna() & frame[previous].notna()
            if common.sum()<50:
                continue
            corr=x.loc[common].corr(frame.loc[common,previous])
            if np.isfinite(corr) and abs(corr)>.995:
                redundant=True
                break
        if not redundant:
            keep.append(col)
    if not keep:
        raise ValueError("No informative training features")
    return keep


def selected_features(model):
    return list(model.named_steps["columntransformer"].transformers_[0][2])


def fit_one(name, frame, cols, selected=None):
    if len(frame)<50 or frame.target.nunique()!=2:
        raise ValueError("Insufficient mature training rows/classes")
    selected=select_features(frame,cols) if selected is None else selected
    model=make_pipeline(ColumnTransformer([('selected','passthrough',selected)],remainder='drop'),estimator(name))
    return model.fit(frame[cols], frame.target.astype(int))


def folds(frame, count=3, fraction=.5):
    dates = dates_of(frame)
    for block in np.array_split(dates[int(len(dates)*fraction):], count):
        if len(block)<5:
            raise ValueError("Insufficient chronological validation dates")
        yield before(frame, block[0]), frame.loc[frame.date.isin(block)]


def tune(frame, cols):
    # Inner folds select one recipe per family; never see outer validation.
    scores = {r: [] for r in RECIPES}
    for tr, val in folds(frame, count=2):
        selected_cols=select_features(tr,cols)
        for recipe in RECIPES:
            model = fit_one(recipe, tr, cols, selected_cols)
            p = clipped(model.predict_proba(val[cols])[:,1])
            # Equal-date weighting, preserving cross-sectional clustering.
            loss = -np.where(val.target.to_numpy()==1, np.log(p), np.log1p(-p))
            scores[recipe].extend(pd.Series(loss).groupby(val.date.to_numpy()).mean().tolist())
    avg = {r: float(np.mean(v)) for r,v in scores.items()}
    selected = {f:min(options,key=lambda r:(avg[r],r)) for f,options in FAMILIES.items()}
    return selected, avg


def fit_family(frame, cols, selected):
    selected_cols=select_features(frame,cols)
    return {f:fit_one(r,frame,cols,selected_cols) for f,r in selected.items()}


def raw_predictions(fitted, frame, cols):
    return {f:clipped(m.predict_proba(frame[cols])[:,1]) for f,m in fitted.items()}


def weight_from_loss(losses):
    values = np.array(list(losses.values()),dtype=float)
    # Fixed shrinkage and bounded temperature, not tuned on holdout.
    x = np.exp(-5*(values-values.min()))
    x = .5*x/x.sum()+.5/len(x)
    return dict(zip(losses, x.tolist()))


def learn_weights(oof):
    families = list(FAMILIES)
    def losses(frame):
        y=frame.target.to_numpy()
        return {f: float(pd.Series(-np.where(y==1,np.log(frame[f]),np.log1p(-frame[f])))
                         .groupby(frame.date.to_numpy()).mean().mean()) for f in families}
    global_w = weight_from_loss(losses(oof))
    regimes = {}
    for name, part in oof.groupby("regime"):
        n=part.date.nunique()
        if n<20:
            continue
        local=weight_from_loss(losses(part))
        shrink=n/(n+60)
        regimes[name]={f:shrink*local[f]+(1-shrink)*global_w[f] for f in families}
    return global_w, regimes


def select_nested(frame, cols):
    from .stacking import fit_baselines, baseline_predictions, fit_short_expert, short_prediction, EXPERTS
    rows=[]; audit=[]
    for train, valid in folds(frame, count=3):
        selected, _ = tune(train,cols)
        fit = fit_family(train,cols,selected)
        p=raw_predictions(fit,valid,cols)
        baselines=baseline_predictions(fit_baselines(train),valid)
        short=short_prediction(fit_short_expert(train,cols),valid)
        temporal=fit_temporal(train,cols)
        seq=temporal_predictions(temporal,valid)
        rows.append(valid[["date","symbol","target","regime","label_end"]].assign(**p,**baselines,**seq,short_context=short))
        audit.append({"train_label_end": train.label_end.max().date().isoformat(),
                      "validation_start": valid.date.min().date().isoformat(),
                      "validation_end": valid.date.max().date().isoformat(),
                      "recipes":selected,"features":selected_features(next(iter(fit.values()))),
                      "temporal_features":temporal["features"],"neural_converged":temporal["neural_converged"]})
    oof=pd.concat(rows,ignore_index=True)
    weights, regimes=learn_weights(oof)
    final, scores=tune(frame,cols)
    from .stacking import learn_stack
    # Cross-fit family mixing weights from earlier outer folds only. First
    # fold uses equal weights; later folds use matured prior OOF labels.
    blocks=[]
    for i,part in enumerate(rows):
        history=pd.concat(rows[:i],ignore_index=True) if i else None
        if history is not None:
            # Retain only labels strictly mature before the new fold; the
            # original rows include the label end in the private OOF frame.
            history=history.loc[history.label_end<part.date.min()]
        if history is not None and len(history)>=50:
            w,r=learn_weights(history)
        else:
            w,r={f:1/len(FAMILIES) for f in FAMILIES},{}
        ensemble,_=combine({f:part[f].to_numpy() for f in FAMILIES},r,w,part)
        blocks.append(part.assign(ensemble=ensemble))
    stacked=pd.concat(blocks,ignore_index=True)
    stack,stack_audit=learn_stack(stacked,{k:stacked[k].to_numpy() for k in EXPERTS})
    return final, weights, regimes, scores, audit, stack, stack_audit


def combine(pred, regimes, weights, frame):
    matrix=np.column_stack([pred[f] for f in weights])
    w=np.array([[regimes.get(r,weights)[f] for f in weights] for r in frame.regime])
    return clipped(np.sum(matrix*w,axis=1)),np.ptp(matrix,axis=1)


def fit_calibrator(p,y):
    if len(y)<50 or len(np.unique(y))!=2:
        return None
    m=LogisticRegression(C=1.,max_iter=1000,random_state=SEED).fit(logit(p),y)
    return m if m.coef_[0,0]>0 else None


def expert_predictions(bundle, frame):
    from .stacking import baseline_predictions, short_prediction
    raw, spread=combine(raw_predictions(bundle["models"],frame,bundle["features"]),
                        bundle["regime_weights"],bundle["weights"],frame)
    pred=baseline_predictions(bundle["baseline_state"],frame)
    pred["ensemble"]=raw
    pred["short_context"]=short_prediction(bundle["short_expert"],frame)
    pred.update(temporal_predictions(bundle["temporal"],frame))
    return pred,spread

def stacked_probability(bundle,frame):
    from .stacking import mix_experts
    pred,spread=expert_predictions(bundle,frame)
    p=mix_experts(pred,bundle["stack_weights"])
    active=[pred[k] for k,w in bundle["stack_weights"].items() if w>0]
    active_spread=np.ptp(np.stack(active),axis=0) if len(active)>1 else np.zeros(len(frame))
    return p,np.maximum(active_spread,spread*bundle["stack_weights"].get("ensemble",0.))

def probability(bundle, frame):
    from .stacking import apply_calibration
    raw,spread=stacked_probability(bundle,frame)
    return apply_calibration(raw,bundle["calibrator"],bundle["calibration_policy"]),spread
