"""Turn the request-level trace into a time series of fixed-size buckets.

data/processed/<name>_<freq>.parquet is a cache: about 50 KB per workload at
5 minutes, small enough to commit, so the app can run without the raw traces.
"""
from pathlib import Path

import pandas as pd

from src.data.load_data import load_trace
from src.utils.utils import BUCKET, DATA_DIR


def to_buckets(df, freq=BUCKET):
    """Roll individual requests up into per-bucket totals.

    Returns one row per bucket with: requests, context_tokens, generated_tokens.
    A bucket with no traffic gets 0, not a missing row, so the series has no gaps.
    """
    resampled = df.resample(freq)
    return pd.DataFrame({
        "requests":         resampled["ContextTokens"].size(),
        "context_tokens":   resampled["ContextTokens"].sum(),
        "generated_tokens": resampled["GeneratedTokens"].sum(),
    })


def load_buckets(name, data_dir=DATA_DIR, freq=BUCKET):
    """Return the per-bucket series for 'code' or 'conv', built from load_trace and cached."""
    processed_dir = Path(data_dir) / "processed"
    path = processed_dir / f"{name}_{freq}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    buckets = to_buckets(load_trace(name, data_dir), freq)
    processed_dir.mkdir(parents=True, exist_ok=True)
    buckets.to_parquet(path)
    return buckets
