"""Load the raw request-level Azure LLM traces.

S3 is the source of truth; data/raw/<name>.parquet is a local cache. The first
call downloads the CSV from S3 and converts it to Parquet; later calls read the
Parquet file, which takes seconds instead of minutes.
"""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv

from src.utils.utils import DATA_DIR, S3_BUCKET, S3_REGION, TRACE_KEYS


def load_trace(name, data_dir=DATA_DIR):
    """Return the raw trace for 'code' or 'conv', indexed by TIMESTAMP (UTC) and sorted.

    Columns: ContextTokens, GeneratedTokens (one row per request).
    """
    if name not in TRACE_KEYS:
        raise ValueError(f"Unknown workload {name!r}; expected one of {list(TRACE_KEYS)}")

    raw_dir = Path(data_dir) / "raw"    # Path() also accepts a string such as "../data"
    path = raw_dir / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    # Imported here, not at the top, so code that only reads cached files
    # (such as the deployed app) doesn't need boto3 or AWS credentials.
    import boto3

    # Stream the CSV to disk instead of holding it in memory, then let pyarrow parse it.
    # pyarrow reads TIMESTAMP straight into a datetime column; the pandas route builds
    # ~27M Python strings first, which needs several GB of RAM for the conv trace.
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"{name}.csv"
    boto3.client("s3", region_name=S3_REGION).download_file(S3_BUCKET, TRACE_KEYS[name], str(csv_path))

    table = pa_csv.read_csv(csv_path, convert_options=pa_csv.ConvertOptions(column_types={
        "TIMESTAMP":       pa.timestamp("us", tz="UTC"),
        "ContextTokens":   pa.int32(),
        "GeneratedTokens": pa.int32(),
    }))
    df = table.to_pandas().set_index("TIMESTAMP").sort_index()

    df.to_parquet(path)
    csv_path.unlink()   # keep only the Parquet copy (about 4x smaller)
    return df
