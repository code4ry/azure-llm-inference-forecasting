"""Score the trained models on the test period and compare them with the baselines.

Metrics (README 4.2):
  - sMAPE:    average miss as a percentage, comparable between workloads
  - MAE:      average miss in tokens (reported in millions)
  - pinball:  quality of the P90 forecast (lower is better)
  - coverage: share of buckets where actual demand stayed at or below the P90 forecast

Baselines (no machine learning): last value, mean of the last hour, same time yesterday.

Run from the repo root, after training:  python -m src.models.evaluate
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from src.data.preprocess_data import load_buckets
from src.features.build_features import make_features
from src.models.train import load_models
from src.utils.utils import ARTIFACTS_DIR, BUCKETS_PER_DAY, HORIZON, P90

RESULTS_DIR = ARTIFACTS_DIR / "evaluation"
POINT_METHODS = ["last value", "mean last hour", "same time yesterday", "Linear regression", "XGBoost"]


# --- Metrics -----------------------------------------------------------------
def smape(y, pred):
    """Symmetric MAPE in %: the miss as a share of the actual and forecast size."""
    y, pred = np.asarray(y), np.asarray(pred)
    return 100 * np.mean(2 * np.abs(pred - y) / (np.abs(y) + np.abs(pred)))


def pinball(y, pred, q=P90):
    """Quantile (pinball) loss: under-prediction costs q, over-prediction costs 1 - q."""
    diff = np.asarray(y) - np.asarray(pred)
    return np.mean(np.maximum(q * diff, (q - 1) * diff))


def coverage(y, upper):
    """Share of buckets (%) where actual demand stayed at or below the forecast."""
    return 100 * np.mean(np.asarray(y) <= np.asarray(upper))


# --- Forecasts ---------------------------------------------------------------
def forecast_test_period(df, target, info):
    """Every method's forecast for the test period of one series, in tokens.

    `info` is one entry of the bundle saved by train.py (models + split points).
    Returns a DataFrame indexed by bucket: actual, the five point methods, and P90.
    """
    X, _, last = make_features(df, target)
    t = info["test_start"]
    X_test, last_test = X.iloc[t:], last.iloc[t:]
    models = info["models"]

    # the models predict log(y / last), so y = last * exp(prediction)
    return pd.DataFrame({
        "actual": df[target].iloc[t:],
        "last value": last_test,
        "mean last hour": last.rolling(12).mean().iloc[t:],
        "same time yesterday": df[target].shift(BUCKETS_PER_DAY).iloc[t:],
        "Linear regression": last_test * np.exp(models["linear"].predict(X_test)),
        "XGBoost": last_test * np.exp(models["xgb"].predict(X_test)),
        "P90": last_test * np.exp(models["xgb_p90"].predict(X_test)),
    })


def cross_val_smape(X, y_change, n_trees, n_splits=5):
    """Walk-forward CV: each fold trains on the past and scores the period right after it.

    A check that the test score isn't luck: it scores XGBoost on several periods
    inside the training data instead of only the one test period.
    """
    scores = []
    for train_idx, test_idx in TimeSeriesSplit(n_splits=n_splits).split(X):
        model = xgb.XGBRegressor(n_estimators=n_trees, learning_rate=0.05)
        model.fit(X.iloc[train_idx], y_change.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        # y_change is a log change: exp() turns it into a ratio to the last value,
        # and sMAPE is the same on that scale
        scores.append(smape(np.exp(y_change.iloc[test_idx]), np.exp(pred)))
    return np.mean(scores)


# --- Tables ------------------------------------------------------------------
def evaluate_all(bundle=None, with_cv=False):
    """Score every series in the bundle.

    Returns {"smape", "mae", "p90"} tables (one row per series) and "forecasts",
    a dict of forecast_test_period DataFrames keyed by "workload target".
    with_cv=True adds the walk-forward CV column (retrains XGBoost 5 times per series).
    """
    bundle = bundle or load_models()
    smape_rows, mae_rows, p90_rows, forecasts = [], [], [], {}

    for (name, target), info in bundle["series"].items():
        series = f"{name} {target}"
        df = load_buckets(name)
        f = forecast_test_period(df, target, info)
        forecasts[series] = f

        smape_row = {"series": series, **{m: smape(f["actual"], f[m]) for m in POINT_METHODS}}
        if with_cv:
            X, y_change, _ = make_features(df, target)
            t = info["test_start"]
            smape_row["XGBoost (CV on train)"] = cross_val_smape(
                X.iloc[HORIZON:t], y_change.iloc[HORIZON:t], n_trees=info["models"]["xgb"].best_iteration + 1)
        smape_rows.append(smape_row)

        mae_rows.append({"series": series,
                         **{m: mean_absolute_error(f["actual"], f[m]) / 1e6 for m in POINT_METHODS}})
        p90_rows.append({"series": series,
                         "pinball (M tokens)": pinball(f["actual"], f["P90"]) / 1e6,
                         "coverage %": coverage(f["actual"], f["P90"])})

    return {
        "smape": pd.DataFrame(smape_rows).set_index("series"),
        "mae": pd.DataFrame(mae_rows).set_index("series"),
        "p90": pd.DataFrame(p90_rows).set_index("series"),
        "forecasts": forecasts,
    }


def save_results(results, out_dir=RESULTS_DIR):
    """Write the three score tables as CSV files, for a record of each pipeline run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in ["smape", "mae", "p90"]:
        results[key].to_csv(out_dir / f"{key}.csv")
    return out_dir


def main():
    results = evaluate_all(with_cv=True)
    print("sMAPE % (lower is better)\n", results["smape"].round(1).to_string(), "\n")
    print("MAE, million tokens per 5-minute bucket\n", results["mae"].round(4).to_string(), "\n")
    print("P90 forecast (coverage should be close to 90%)\n", results["p90"].round(3).to_string(), "\n")
    print("saved to", save_results(results))


if __name__ == "__main__":
    main()
