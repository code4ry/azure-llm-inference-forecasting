"""Forecast demand with the saved models (the part the Streamlit app uses).

Loads artifacts/models.joblib once and turns 5-minute buckets into forecasts.
It imports no training code, so serving needs only pandas, numpy, joblib,
scikit-learn and xgboost, never S3 or the raw traces.

    from src.serving.inference import Forecaster
    forecaster = Forecaster()
    forecaster.forecast_next(buckets, "code", "context_tokens")
"""
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.build_features import FEATURE_COLUMNS, make_features
from src.utils.utils import ARTIFACTS_DIR, BUCKET, HORIZON

MODELS_PATH = ARTIFACTS_DIR / "models.joblib"
MIN_ROWS = HORIZON + 12   # the shortest history that gives the 1-hour features a value


class Forecaster:
    """Point and P90 forecasts, 15 minutes (HORIZON buckets) ahead, for every trained series."""

    def __init__(self, path=MODELS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train first: python -m src.models.train")
        bundle = joblib.load(path)

        # the models only make sense with the features and horizon they were trained on
        if bundle["feature_columns"] != FEATURE_COLUMNS or bundle["horizon"] != HORIZON:
            raise ValueError("Saved models don't match the current features or horizon. "
                             "Retrain: python -m src.models.train")
        if bundle["xgboost_version"] != xgb.__version__:
            warnings.warn(f"Models were saved with xgboost {bundle['xgboost_version']}, "
                          f"running {xgb.__version__}; retrain if forecasts look wrong.")

        self.series = bundle["series"]

    def info(self, workload, target):
        """The training details for one series (models, split points, training dates)."""
        key = (workload, target)
        if key not in self.series:
            raise KeyError(f"No model for {key}; trained series: {list(self.series)}")
        return self.series[key]

    def _predict(self, X, last, workload, target):
        models = self.info(workload, target)["models"]
        # the models predict log(y / last), so y = last * exp(prediction)
        return pd.DataFrame({
            "point": last * np.exp(models["xgb"].predict(X)),
            "p90": last * np.exp(models["xgb_p90"].predict(X)),
            "last_value": last,   # the "last value" baseline, for comparison
        }, index=X.index)

    def predict_history(self, buckets, workload, target):
        """The forecast for every bucket in `buckets`, each made from data 15 minutes earlier.

        Useful for charts and backtests: compare the result with buckets[target].
        The first MIN_ROWS - 1 buckets are dropped (not enough history yet).
        """
        _check_buckets(buckets, target)
        X, _, last = make_features(buckets, target)
        keep = slice(MIN_ROWS - 1, None)
        return self._predict(X.iloc[keep], last.iloc[keep], workload, target)

    def forecast_next(self, buckets, workload, target):
        """The forecast for the bucket HORIZON steps after the last one in `buckets`.

        This is what an autoscaler would use: with data up to 12:00, the forecast
        for 12:15. Returns a one-row DataFrame indexed by the forecast bucket's start.
        """
        _check_buckets(buckets, target)
        step = pd.Timedelta(BUCKET)
        future = pd.DataFrame(index=[buckets.index[-1] + k * step for k in range(1, HORIZON + 1)],
                              columns=buckets.columns, dtype=float)
        # make_features only reads values at least HORIZON rows back, so the empty
        # future rows are never used as inputs; they only hold the forecast's timestamps
        extended = pd.concat([buckets.astype(float), future])
        extended.index.name = buckets.index.name
        X, _, last = make_features(extended, target)
        return self._predict(X.iloc[[-1]], last.iloc[[-1]], workload, target)


def _check_buckets(buckets, target):
    if target not in buckets.columns or "requests" not in buckets.columns:
        raise ValueError(f"buckets need the columns 'requests' and {target!r}")
    if not isinstance(buckets.index, pd.DatetimeIndex):
        raise ValueError("buckets need a DatetimeIndex (one row per 5-minute bucket)")
    if len(buckets) < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} buckets of history, got {len(buckets)}")
