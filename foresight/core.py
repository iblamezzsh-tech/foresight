from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRICE_COLS = ["date", "symbol", "close", "volume"]
EVENT_COLS = ["symbol", "available_on", "kind", "value", "source", "event_id"]
KINDS = {"news_sentiment", "revenue", "net_income", "filing_8k", "filing_periodic", "filing_insider", "filing_ownership"}
MARKET_FEATURES = ["ret1", "ret5", "ret20", "vol20", "ma_ratio", "volume_ratio"]
EVENT_FEATURES = ["news_mean7", "news_count7", "revenue", "net_income", "margin"]


def read_prices(path):
    df = pd.read_csv(path)
    if not set(PRICE_COLS).issubset(df.columns):
        raise ValueError(f"Required columns: {PRICE_COLS}")
    from .observations import OHLC, validate_bars
    df = df[PRICE_COLS + [c for c in OHLC if c in df]].copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
    if df["symbol"].isna().any() or df["date"].isna().any():
        raise ValueError("Missing symbol or date")
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    for col in ("close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    if (not np.isfinite(df[["close", "volume"]]).all().all()
            or (df.close <= 0).any() or (df.volume < 0).any()
            or (df.symbol == "").any() or df.duplicated(["symbol", "date"]).any()):
        raise ValueError("Invalid price values or duplicate sessions")
    if df.empty or (df.date.dt.dayofweek >= 5).any():
        raise ValueError("Empty prices or weekend sessions")
    return validate_bars(df).sort_values(["symbol", "date"]).reset_index(drop=True)


def read_events(paths):
    if not paths:
        return pd.DataFrame(columns=EVENT_COLS)
    parts = []
    for path in paths:
        frame = pd.read_csv(path)
        if not set(EVENT_COLS).issubset(frame.columns):
            raise ValueError(f"Required event columns: {EVENT_COLS}")
        parts.append(frame[EVENT_COLS])
    df = pd.concat(parts, ignore_index=True).drop_duplicates().copy()
    if df.isna().any().any():
        raise ValueError("Missing event value or provenance")
    for c in ["symbol", "kind", "source", "event_id"]:
        df[c] = df[c].astype(str).str.strip()
        if (df[c] == "").any():
            raise ValueError("Empty event field")
    df["symbol"] = df.symbol.str.upper()
    df["available_on"] = pd.to_datetime(df.available_on, format="%Y-%m-%d", errors="raise")
    df["value"] = pd.to_numeric(df.value, errors="raise")
    from .economic import MACRO_KINDS
    from .fundamental import FUND_KINDS
    if not np.isfinite(df.value).all() or not set(df.kind).issubset(KINDS | set(MACRO_KINDS) | set(FUND_KINDS)):
        raise ValueError("Invalid event value or kind")
    if (df.loc[df.kind == "news_sentiment", "value"].abs() > 1).any():
        raise ValueError("News sentiment outside [-1,1]")
    df = df.drop_duplicates()
    if df.duplicated(["symbol", "kind", "source", "event_id"]).any():
        raise ValueError("Conflicting event IDs")
    return df.sort_values(["available_on", "event_id"])


def features(prices, events=None, horizon=3):
    if not 1 <= horizon <= 60:
        raise ValueError("Horizon must be between 1 and 60")
    result = []
    use_events = events is not None and not events.empty
    for symbol, group in prices.groupby("symbol", sort=True):
        g = group.sort_values("date").copy()
        for lag in (1, 5, 20):
            g[f"ret{lag}"] = g.close.pct_change(lag, fill_method=None)
        g["vol20"] = g.ret1.rolling(20).std()
        g["ma_ratio"] = g.close / g.close.rolling(20).mean() - 1
        g["volume_ratio"] = g.volume / g.volume.rolling(20).mean().replace(0, np.nan) - 1
        g["label_end"] = g.date.shift(-horizon)
        future = g.close.shift(-horizon)
        g["target"] = (future > g.close).astype(float).where(future.notna())
        if use_events:
            ev = events.loc[events.symbol == symbol]
            news = ev.loc[ev.kind == "news_sentiment"]
            for kind in ("revenue", "net_income"):
                sub = ev.loc[ev.kind == kind].sort_values(["available_on", "event_id"])
                # Take the latest published event at or before the observation.
                g[kind] = pd.merge_asof(
                    g[["date"]], sub[["available_on", "value"]],
                    left_on="date", right_on="available_on", direction="backward"
                ).value.to_numpy()
            g["margin"] = g.net_income / g.revenue.where(g.revenue > 0)
            means, counts = [], []
            for date in g.date:
                window = news.loc[(news.available_on <= date)
                                  & (news.available_on > date - pd.Timedelta(days=7))]
                means.append(window.value.mean())
                counts.append(len(window) if (news.available_on <= date).any() else np.nan)
            g["news_mean7"], g["news_count7"] = means, counts
        result.append(g)
    return pd.concat(result, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def chronological_split(df, test_fraction=0.2):
    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("Test fraction must be in [0.1, 0.5]")
    dates = sorted(df.date.unique())
    if len(dates) < 100:
        raise ValueError("At least 100 labeled feature dates required")
    cutoff = dates[int(len(dates) * (1 - test_fraction))]
    train = df.loc[(df.date < cutoff) & (df.label_end < cutoff)]
    test = df.loc[df.date >= cutoff]
    if len(train) < 80 or len(test) < 20 or train.target.nunique() != 2:
        raise ValueError("Insufficient training or test observations/classes")
    return train, test, pd.Timestamp(cutoff)


def make_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                       keep_empty_features=True),
                         StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=42))


def metrics(y, p):
    return {"brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.column_stack([1-p, p]), labels=[0, 1])),
            "accuracy": float(accuracy_score(y, p >= 0.5))}


def run(prices, events=None, horizon=3):
    """Compatibility entry point for the versioned prediction engine."""
    from .prediction import run_prediction
    return run_prediction(prices, events, horizon)
