# Prediction Core 0.2

## Scope
Private, CPU-only research. Three classical estimators trained on the user's data, not external AI weights. The target is whether adjusted closing price is higher after H observed sessions (default 7). Zero return is not-up; no separate neutral class. Forecasts are not buy/sell instructions.

## Chronology
1. Build trailing-only features (60-session warmup) and same-date cross-sectional medians. Each price row must be a complete actual session; supply a point-in-time universe. Current data adapters do not guarantee this.
2. Freeze last 20% of labeled dates as holdout. Remove training rows whose label end reaches the boundary.
3. First 75% of the remaining development dates is the selection block. Three expanding-window folds, purged at each boundary, compare logistic regression, histogram gradient boosting and extra trees. Select two by pooled out-of-fold log loss, with equal weights.
4. Fit selected base models on early development; fit a sigmoid calibrator on later development only. Freeze all estimators before holdout scoring.
5. Compare with pooled historical frequency, neutral 0.5 and per-symbol shrunk historical frequency. Report Brier, log loss, accuracy, balanced accuracy, AUC, reliability bins, per-symbol results and an approximate paired moving-block bootstrap interval (date clusters preserved, equal date weight).
6. Require lower Brier and log loss than all baselines and negative upper confidence bound against ticker prior; abstain when evidence is inadequate. Also abstain for calibration failure, near-neutral probability, large model disagreement or incomplete optional event features. Thresholds are conservative research defaults, not optimized trading rules.
7. Refit a new model on labels matured strictly before the latest date, using the same selected recipe and a fresh chronological calibration block. Do not present historical holdout performance as independently measured performance of the refit.

## Research limits
- One historical holdout is not proof of persistent edge; do not repeatedly tune against it. Use untouched prospective data for subsequent decisions.
- Correlated overlapping returns, nonstationarity, survivorship, delistings, corporate actions, incomplete sessions, and selection bias require stronger data and further testing.
- Bootstrap intervals are approximate; dependence may extend beyond block length. Individual probability uncertainty is not measured by disagreement.
- No automated trading, risk-return simulation, transaction costs, live data guarantees, persistent fitted artifacts, or continuous learning yet.
- News sentiment is optional and currently external; the prediction estimators are independent, but independent news intelligence is future work.
- Synthetic tests validate software behavior, not predictive skill. No actual market data included.

Run with existing CLI: `python -m foresight run --prices data/prices.csv --horizon 7`. At least 250 labeled observation dates after 60-session warmup and horizon loss are required. The model will still emit research probabilities when abstaining, visibly marked as such.
