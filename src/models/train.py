"""Train the forecasting models for every series and save them to artifacts/.

For each of the four series (code/conv x context/generated tokens) this trains:
  - linear:   linear regression, the simple ML reference
  - xgb:      XGBoost point forecast (the best estimate)
  - xgb_p90:  XGBoost P90 forecast (demand should stay below it 90% of the time)

All three predict y_change = log(actual / last known value); a forecast in tokens
is last_value * exp(prediction).

Run from the repo root:  python -m src.models.train
"""
import joblib
import xgboost as xgb
from sklearn.linear_model import LinearRegression

from src.data.preprocess_data import load_buckets
from src.features.build_features import FEATURE_COLUMNS, make_features
from src.utils.utils import (ARTIFACTS_DIR, HORIZON, P90, TARGETS, TRAIN_FRAC,
                             WORKLOADS, split_points)

MODELS_PATH = ARTIFACTS_DIR / "models.joblib"


def train_xgb(X_train, y_train, X_val, y_val, **extra_params):
    """XGBoost that stops adding trees once the validation score stops improving."""
    model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=50, **extra_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def split_data(X, y_change, train_frac=TRAIN_FRAC):
    """Chronological train / validation split of the features and target.

    The first HORIZON rows are dropped: there is no known value for them yet.
    The test rows (from test_start on) are not touched here; evaluate.py scores them.
    """
    val_start, test_start = split_points(len(X), train_frac)
    return {
        "X_train": X.iloc[HORIZON:val_start], "y_train": y_change.iloc[HORIZON:val_start],
        "X_val": X.iloc[val_start:test_start], "y_val": y_change.iloc[val_start:test_start],
        "val_start": val_start, "test_start": test_start,
    }


def train_series(df, target, train_frac=TRAIN_FRAC):
    """Train the linear, XGBoost point and XGBoost P90 models for one target series."""
    X, y_change, _ = make_features(df, target)
    s = split_data(X, y_change, train_frac)

    # linear regression can't handle NaN, so it skips the first day (no "same time yesterday" yet)
    complete = s["X_train"].notna().all(axis=1)
    linear = LinearRegression().fit(s["X_train"][complete], s["y_train"][complete])

    point = train_xgb(s["X_train"], s["y_train"], s["X_val"], s["y_val"])
    p90 = train_xgb(s["X_train"], s["y_train"], s["X_val"], s["y_val"],
                    objective="reg:quantileerror", quantile_alpha=P90)

    return {
        "models": {"linear": linear, "xgb": point, "xgb_p90": p90},
        "val_start": s["val_start"], "test_start": s["test_start"],
        "train_end": df.index[s["val_start"] - 1], "test_from": df.index[s["test_start"]],
    }


def train_all(workloads=WORKLOADS, targets=TARGETS, train_frac=TRAIN_FRAC):
    """Train every series. Returns a bundle with the models and the settings they were trained with."""
    series = {}
    for name in workloads:
        df = load_buckets(name)
        for target in targets:
            series[(name, target)] = train_series(df, target, train_frac)
    return {
        "series": series,
        "feature_columns": FEATURE_COLUMNS,
        "horizon": HORIZON,
        "train_frac": train_frac,
        "xgboost_version": xgb.__version__,
    }


def save_models(bundle, path=MODELS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_models(path=MODELS_PATH):
    """Load the bundle saved by save_models (raises FileNotFoundError if training hasn't run)."""
    return joblib.load(path)


def main():
    bundle = train_all()
    for (name, target), info in bundle["series"].items():
        m = info["models"]
        print(f"{name:4} {target:16} train to {info['train_end']:%b %d %H:%M} | "
              f"trees: point {m['xgb'].best_iteration + 1}, P90 {m['xgb_p90'].best_iteration + 1}")
    print("saved to", save_models(bundle))


if __name__ == "__main__":
    main()
