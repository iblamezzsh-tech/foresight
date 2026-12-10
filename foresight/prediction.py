"""CPU-only probabilistic equity forecasting; no pretrained weights or AI APIs."""
from __future__ import annotations

import hashlib
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .core import EVENT_FEATURES, MARKET_FEATURES, features, metrics

VERSION = "0.2.0"
SEED = 42
EXTRA_FEATURES = [
    "ret10", "ret60", "vol5", "vol_ratio", "drawdown20",
    "relative_ret5", "relative_ret20", "universe_ret5", "universe_vol20",
]
MODEL_NAMES = ("logistic", "hist_gradient", "extra_trees")
MIN_DATES = 250
MIN_ROWS = 50


def build_panel(prices, events, horizon):
    # Historical rows depend only on prices/events available on or before the row date.
    frame = features(prices, events, horizon)
    g = frame.groupby("symbol", sort=False)
    for lag in (10, 60):
        frame[f"ret{lag}"] = g.close.pct_change(lag, fill_method=None)
    frame["vol5"] = g.ret1.transform(lambda x: x.rolling(5).std())
    frame["vol_ratio"] = frame.vol5 / frame.vol20.replace(0, np.nan)
    frame["drawdown20"] = frame.close / g.close.transform(lambda x: x.rolling(20).max()) - 1
    by_date = frame.groupby("date", sort=False)
    frame["universe_ret5"] = by_date.ret5.transform("median")
    frame["universe_vol20"] = by_date.vol20.transform("median")
    frame["relative_ret5"] = frame.ret5 - frame.universe_ret5
    frame["relative_ret20"] = frame.ret20 - by_date.ret20.transform("median")
    cols = MARKET_FEATURES + EXTRA_FEATURES
    if events is not None and not events.empty:
        cols = cols + EVENT_FEATURES
    return frame.replace([np.inf, -np.inf], np.nan), cols


def dates_of(frame):
    return pd.DatetimeIndex(frame.date.unique()).sort_values()


def before(frame, cutoff):
    """Purge labels that are not known strictly before the next block."""
    return frame.loc[(frame.date < cutoff) & (frame.label_end < cutoff)]


def in_block(frame, dates):
    return frame.loc[frame.date.isin(dates)]


def check_train(frame, name):
    if len(frame) < MIN_ROWS or frame.target.nunique() != 2:
        raise ValueError(f"{name}: need at least {MIN_ROWS} rows and both target classes")


def models():
    return {
        "logistic": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(), LogisticRegression(C=0.3, max_iter=1000, random_state=SEED)),
        "hist_gradient": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=90, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=2, early_stopping=False,
            random_state=SEED),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ExtraTreesClassifier(n_estimators=100, max_depth=8,
                                 min_samples_leaf=15, max_features=0.8,
                                 n_jobs=1, random_state=SEED)),
    }


def fit_models(train, cols, names=MODEL_NAMES):
    check_train(train, "model fit")
    available = models()
    fitted = {}
    for name in names:
        estimator = available[name]
        estimator.fit(train[cols], train.target.astype(int))
        fitted[name] = estimator
    return fitted


def predict_models(fitted, frame, cols):
    return {name: est.predict_proba(frame[cols])[:, 1]
            for name, est in fitted.items()}


def clipped(p):
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def logit(p):
    p = clipped(p)
    return np.log(p / (1-p)).reshape(-1, 1)


def mix(pred, weights):
    return clipped(sum(weights[name] * pred[name] for name in weights))


def walk_forward(frame, cols):
    """Expanding-window model selection; no holdout observations or labels."""
    dates = dates_of(frame)
    first = len(dates) // 2
    blocks = np.array_split(dates[first:], 3)
    records = []
    predictions = {n: [] for n in MODEL_NAMES}
    for block in blocks:
        if len(block) < 8:
            raise ValueError("Too few development dates for walk-forward folds")
        train = before(frame, block[0])
        valid = in_block(frame, block)
        fitted = fit_models(train, cols)
        p = predict_models(fitted, valid, cols)
        for name, values in p.items():
            predictions[name].append(values)
        records.append(valid[["date", "symbol", "target"]].assign(
            prior=float(train.target.mean())))
    oof = pd.concat(records, ignore_index=True)
    scores = {name: metrics(oof.target, np.concatenate(parts))
              for name, parts in predictions.items()}
    scores["prior"] = metrics(oof.target, oof.prior.to_numpy())
    # Prespecified deterministic selection on development only. Equal weighting
    # avoids fitting many ensemble coefficients to a small, correlated sample.
    best = sorted(MODEL_NAMES, key=lambda n: (scores[n]["log_loss"], n))[:2]
    return {name: 1 / len(best) for name in best}, scores


def fit_calibrated(frame, cols, weights, calibration_fraction=0.25):
    """Fit on early data, calibrate on later data, keep the fitted base frozen."""
    dates = dates_of(frame)
    cutoff = dates[int(len(dates) * (1-calibration_fraction))]
    train = before(frame, cutoff)
    calibration = frame.loc[frame.date >= cutoff]
    check_train(calibration, "calibration")
    fitted = fit_models(train, cols, tuple(weights))
    p = mix(predict_models(fitted, calibration, cols), weights)
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    calibrator.fit(logit(p), calibration.target.astype(int))
    # Monotonic fallback: if data suggest an inverse relationship, do not silently
    # invert the entire model; use uncalibrated probabilities and report the failure.
    if calibrator.coef_[0, 0] <= 0:
        calibrator = None
    return fitted, calibrator, float(train.target.mean()), {
        "base_rows": len(train), "calibration_rows": len(calibration),
        "calibration_start": cutoff.date().isoformat(),
        "calibration_method": "sigmoid" if calibrator is not None else "identity_fallback",
    }


def estimate(fitted, calibrator, frame, cols, weights):
    pred = predict_models(fitted, frame, cols)
    raw = mix(pred, weights)
    calibrated = raw if calibrator is None else calibrator.predict_proba(logit(raw))[:, 1]
    disagreement = np.ptp(np.stack(list(pred.values())), axis=0)
    return clipped(calibrated), disagreement


def evaluate(y, p):
    y, p = np.asarray(y, dtype=int), clipped(p)
    out = metrics(y, p)
    out["positive_frequency"] = float(y.mean())
    out["mean_probability"] = float(p.mean())
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    out["balanced_accuracy"] = (float(balanced_accuracy_score(y, p >= 0.5))
                                if len(np.unique(y)) == 2 else None)
    return out


def reliability(y, p):
    y, p = np.asarray(y, dtype=int), clipped(p)
    bins = np.minimum((p * 10).astype(int), 9)
    out = []
    for i in range(10):
        mask = bins == i
        if mask.any():
            out.append({"lower": i/10, "upper": (i+1)/10,
                        "count": int(mask.sum()),
                        "mean_probability": float(p[mask].mean()),
                        "observed_frequency": float(y[mask].mean())})
    return out


def paired_block_ci(test, p, baseline, horizon, replicates=500):
    """Approximate paired Brier loss difference CI, resampling whole date blocks.

    Equal weight per date for the inference statistic; all symbols on a date
    remain together. Serial dependence beyond the chosen block is not guaranteed
    to be captured. This is exploratory evidence, not proof of a trading edge.
    """
    y = test.target.to_numpy()
    delta = (p-y)**2 - (baseline-y)**2
    day = pd.DataFrame({"date": test.date.to_numpy(), "delta": delta})
    values = day.groupby("date", sort=True).delta.mean().to_numpy()
    n = len(values)
    block = max(5, 2*horizon)
    result = {"mean_difference": float(values.mean()), "dates": n,
              "block_sessions": block, "ci95": None}
    if n < 4*block:
        return result
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(replicates):
        starts = rng.integers(0, n-block+1, size=int(np.ceil(n/block)))
        ids = (starts[:, None] + np.arange(block)).ravel()[:n]
        samples.append(float(values[ids].mean()))
    result["ci95"] = np.quantile(samples, [0.025, 0.975]).tolist()
    return result


def evidence_gate(score, baselines, ci, calibrated):
    if not calibrated:
        return False, "calibration_not_established"
    if ci["ci95"] is None:
        return False, "insufficient_independent_date_blocks"
    if ci["ci95"][1] >= 0:
        return False, "no_clear_brier_advantage"
    if any(score["brier"] >= b["brier"] or score["log_loss"] >= b["log_loss"]
           for b in baselines.values()):
        return False, "does_not_beat_all_baselines"
    return True, "historical_evidence_only"


def fingerprint(frame):
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(values.astype("<u8", copy=False).tobytes()).hexdigest()


def run_prediction(prices, events=None, horizon=7):
    with threadpool_limits(limits=1):
        return _run(prices, events, horizon)


def _run(prices, events, horizon):
    panel, cols = build_panel(prices, events, horizon)
    eligible = panel.dropna(subset=["ret60", "vol20", "target", "label_end"]).copy()
    dates = dates_of(eligible)
    if len(dates) < MIN_DATES:
        raise ValueError(f"Need at least {MIN_DATES} labeled dates after feature warmup")
    # Last 20% is a frozen holdout. Purge the development boundary by label maturity.
    holdout_start = dates[int(len(dates)*0.8)]
    dev = before(eligible, holdout_start)
    test = eligible.loc[eligible.date >= holdout_start]
    # The entire model selection block ends before the separate calibration block.
    dev_dates = dates_of(dev)
    selection_cutoff = dev_dates[int(len(dev_dates)*0.75)]
    selection = before(dev, selection_cutoff)
    weights, selection_scores = walk_forward(selection, cols)
    fitted, calibrator, prior, fit_info = fit_calibrated(dev, cols, weights)
    p, disagreement = estimate(fitted, calibrator, test, cols, weights)
    historical = np.full(len(test), prior)
    neutral = np.full(len(test), 0.5)
    # Simple per-ticker prevalence shrunk toward pooled prevalence, fit on the
    # exact early base-training block. No test outcomes used.
    base_train = before(dev, pd.Timestamp(fit_info["calibration_start"]))
    stats = base_train.groupby("symbol").target.agg(["sum", "count"])
    ticker_prior = (stats["sum"] + 30*prior) / (stats["count"] + 30)
    ticker = test.symbol.map(ticker_prior).fillna(prior).to_numpy()
    baselines = {"historical": evaluate(test.target, historical),
                 "neutral": evaluate(test.target, neutral),
                 "ticker_prior": evaluate(test.target, ticker)}
    model_score = evaluate(test.target, p)
    ci = paired_block_ci(test, p, ticker, horizon)
    approved, reason = evidence_gate(model_score, baselines, ci, calibrator is not None)
    scored = test[["date", "symbol", "target"]].copy()
    scored["p"] = p
    by_symbol = {s: {"rows": len(part), **evaluate(part.target, part.p)}
                 for s, part in scored.groupby("symbol")}
    # Latest forecast is a new fit with the already selected architecture. It
    # may use matured holdout labels; the reported holdout scores above remain
    # exclusively from the frozen historical model.
    latest_date = panel.date.max()
    matured = before(eligible, latest_date)
    live_fit, live_cal, _, live_info = fit_calibrated(matured, cols, weights)
    latest = panel.loc[panel.date == latest_date].dropna(subset=["ret60", "vol20"])
    if latest.empty:
        raise ValueError("No current observations with enough history")
    live_p, live_disagreement = estimate(live_fit, live_cal, latest, cols, weights)
    forecasts = []
    for row, prob, spread in zip(latest.itertuples(), live_p, live_disagreement):
        abstain = []
        if not approved:
            abstain.append(reason)
        if live_cal is None:
            abstain.append("latest_calibration_not_established")
        if spread > 0.20:
            abstain.append("model_disagreement")
        if abs(prob-0.5) < 0.05:
            abstain.append("near_neutral_probability")
        if events is not None and not events.empty and (
                pd.isna(row.revenue) or pd.isna(row.net_income) or pd.isna(row.news_mean7)):
            abstain.append("incomplete_event_features")
        forecasts.append({"symbol": row.symbol, "as_of": row.date.date().isoformat(),
                          "reference_close": float(row.close), "p_up": float(prob),
                          "p_not_up": float(1-prob), "model_disagreement": float(spread),
                          "status": "abstain" if abstain else "research_signal",
                          "abstention_reasons": abstain})
    return {
        "version": VERSION, "horizon_sessions": horizon,
        "target": "strictly positive adjusted close-to-close return",
        "features": cols, "holdout_start": holdout_start.date().isoformat(),
        "train_rows": len(dev), "test_rows": len(test),
        "final_train_rows": len(matured),
        "metrics": {"model": model_score, "baseline": baselines["historical"],
                    "baselines": baselines},
        "selection": {"weights": weights, "walk_forward_scores": selection_scores,
                      "selection_end": dates_of(selection)[-1].date().isoformat()},
        "calibration": {"historical": fit_info, "latest": live_info,
                        "holdout_reliability": reliability(test.target, p)},
        "evidence": {"passed": approved, "reason": reason, "paired_brier": ci,
                     "mean_model_disagreement": float(disagreement.mean())},
        "holdout_by_symbol": by_symbol,
        "reproducibility": {"seed": SEED, "prices_sha256": fingerprint(prices),
                            "events_sha256": fingerprint(events) if events is not None else None,
                            "python": platform.python_version(), "sklearn": sklearn.__version__,
                            "pandas": pd.__version__, "numpy": np.__version__},
        "forecast_as_of": latest_date.date().isoformat(),
        "forecasts": forecasts,
        "excluded_stale_symbols": sorted(set(panel.symbol) - set(latest.symbol)),
        "warnings": ["Research only; no validated tradable edge or execution simulation.",
                     "Block bootstrap is approximate; repeated holdout use invalidates inference.",
                     "Model disagreement is not a confidence interval.",
                     "Verify exchange-session completeness, data licensing and source freshness.",
                     "Optional event features may have incomplete coverage or external sentiment.",
                     "Live refit is not itself the frozen historical test model."]}
