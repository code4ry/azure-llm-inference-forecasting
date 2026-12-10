from pathlib import Path
import boto3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv

# Loading: S3 is the source of truth, local Parquet files are a cache.
# Raw traces go to data/raw, per-bucket series to data/processed.
s3 = boto3.client('s3', region_name='us-east-2')
bucket = 'amzn-s3-azurellm-bucket'

TRACE_KEYS = {
    "code": "AzureLLMInferenceTrace_code_1week.csv",
    "conv": "AzureLLMInferenceTrace_conv_1week.csv",
}

data_directory = (Path.cwd().parent.parent if Path.cwd().name == "data" else Path.cwd()) / "data"
raw_data = data_directory / "raw"
processed_data = data_directory / "processed"

def load_trace(name):
    """Return the raw request-level trace for 'code' or 'conv', indexed by TIMESTAMP (UTC), sorted."""
    path = raw_data / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    # Stream the CSV to disk instead of holding it in memory, then let pyarrow parse it.
    # pyarrow reads TIMESTAMP straight into a datetime column; the pandas route builds
    # ~27M Python strings first, which needs several GB of RAM for the conv trace.
    raw_data.mkdir(parents=True, exist_ok=True)
    csv_path = raw_data / f"{name}.csv"
    s3.download_file(bucket, TRACE_KEYS[name], str(csv_path))

    table = pa_csv.read_csv(csv_path, convert_options=pa_csv.ConvertOptions(column_types={
        "TIMESTAMP":       pa.timestamp("us", tz="UTC"),
        "ContextTokens":   pa.int32(),
        "GeneratedTokens": pa.int32(),
    }))
    df = table.to_pandas().set_index("TIMESTAMP").sort_index()

    df.to_parquet(path)
    csv_path.unlink()
    return df