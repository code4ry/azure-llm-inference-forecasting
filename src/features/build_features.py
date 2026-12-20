"""Features for forecasting one target series 15 minutes (HORIZON buckets) ahead.

The no-peeking rule (README 3.5): every feature for bucket t uses only values
from bucket t - HORIZON or earlier, which is what an autoscaler would know.
"""
import numpy as np
import pandas as pd

from src.utils.utils import BUCKETS_PER_DAY, HORIZON

FEATURE_COLUMNS = [
    "hour", "is_weekend", "log_last_value", "vs_30min_ago", "vs_1h_ago",
    "vs_yesterday", "vs_mean_1h", "std_1h", "requests_lag_15min",
]

def make_features(df, target):
    """Build the features for forecasting `target` 15 minutes (HORIZON buckets) ahead.

    Returns:
      X        - the features (only values known 15 minutes before the bucket)
      y_change - the target: log(actual / last known value)
      last     - the last known value, needed to turn a predicted change back into tokens
    """
    y = df[target]
    last = y.shift(HORIZON)  # newest value we know 15 minutes before the bucket

    X = pd.DataFrame(index=df.index)

    # calendar
    X["hour"] = df.index.hour
    X["is_weekend"] = (df.index.day_of_week >= 5).astype(int)

    # current level
    X["log_last_value"] = np.log(last)

    # older values compared with the last known value (log of the ratio)
    X["vs_30min_ago"] = np.log(y.shift(HORIZON + 3) / last)
    X["vs_1h_ago"] = np.log(y.shift(HORIZON + 9) / last)
    X["vs_yesterday"] = np.log(y.shift(BUCKETS_PER_DAY) / last)  # same time yesterday

    # last hour of known values (12 buckets): average and volatility
    X["vs_mean_1h"] = np.log(last.rolling(12).mean() / last)
    X["std_1h"] = last.rolling(12).std() / last

    # number of requests, also 15 minutes old
    X["requests_lag_15min"] = df["requests"].shift(HORIZON)

    y_change = np.log(y / last)
    return X, y_change, last
