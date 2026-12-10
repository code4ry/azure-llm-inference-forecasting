import os
import numpy as np
import pandas as pd
from pathlib import Path
from .load_data import load_trace

BUCKET = "5min"          # forecasting granularity (README 3.3)
HORIZON = 3              # predict 3 buckets = 15 minutes ahead (README 3.4)

def to_buckets(df, freq=BUCKET):
    """Roll individual requests up into per-bucket totals."""
    return pd.DataFrame({
        "requests":         df["ContextTokens"].resample(freq).size(),
        "context_tokens":   df["ContextTokens"].resample(freq).sum(),
        "generated_tokens": df["GeneratedTokens"].resample(freq).sum(),
    })


def load_buckets(name, dir: str, freq=BUCKET):
    """Return the per-bucket series for 'code' or 'conv', built from load_trace and cached."""
    processed_dir = dir + '/processed'
    path = processed_dir + f"/{name}_{freq}.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)

    buckets = to_buckets(load_trace(name, dir), freq)
    processed_dir.mkdir(parents=True, exist_ok=True)
    buckets.to_parquet(path)
    return buckets