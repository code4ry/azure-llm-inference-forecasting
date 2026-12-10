import os
import pandas as pd

import sys
sys.path.append(os.path.abspath('..'))

from src.data.load_data import load_trace
from src.data.preprocess_data import load_buckets
# we'll put features function here later


# === CONFIGURATIONS ===
WORKLOADS = ["code", "conv"]
data_directory = "../data"

def main():
    for name in WORKLOADS: 

        # 1. Load data
        raw = load_trace(name, data_directory)
        print(f"{name}: {len(raw):,} requests from {raw.index[0]} to {raw.index[-1]}")
        print("  null values:", raw.isnull().sum().sum())
        print("  smallest token count:", raw.min().min())
        print(raw.head(3))
        # 2. Process data
        buckets = load_buckets(name, data_directory)
        print("  5-minute buckets:", len(buckets), "| empty buckets:", (buckets["requests"] == 0).sum())
        print(buckets.head(3))

        del raw, buckets

if __name__ == "__main__":
    main()
    