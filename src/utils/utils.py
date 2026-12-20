"""Settings shared by every module in the pipeline.

Each value is defined once here and imported everywhere else, so changing the
horizon or the train/test split is a one-line edit instead of a search through
the notebook, the scripts and the app.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------------
# Built from this file's location, not the current working directory, so the
# code finds the data whether it runs from the repo root, scripts/, notebooks/
# or the Streamlit app.
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # src/utils/utils.py -> repo root
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                  # request-level traces (large, not committed)
PROCESSED_DIR = DATA_DIR / "processed"      # per-bucket series (small)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # trained models and evaluation results

# --- Data source (S3) --------------------------------------------------------
S3_REGION = "us-east-2"
S3_BUCKET = "amzn-s3-azurellm-bucket"
TRACE_KEYS = {
    "code": "AzureLLMInferenceTrace_code_1week.csv",
    "conv": "AzureLLMInferenceTrace_conv_1week.csv",
}

# --- Forecasting setup (README section 3) ------------------------------------
BUCKET = "5min"          # granularity: one row per 5-minute window
HORIZON = 3              # forecast 3 buckets = 15 minutes ahead
BUCKETS_PER_DAY = 288    # 24 h of 5-minute buckets
TRAIN_FRAC = 0.8         # chronological split: first 80% train (+ validation), last 20% test
P90 = 0.9                # quantile for the safety-margin forecast

WORKLOADS = ["code", "conv"]
TARGETS = ["context_tokens", "generated_tokens"]
LABELS = {"code": "Code", "conv": "Conversation"}


def split_points(n_rows, train_frac=TRAIN_FRAC):
    """Return (val_start, test_start) row positions for a chronological split.

    train      = rows [0, val_start)          everything before the last training day
    validation = rows [val_start, test_start) the last day before the test period,
                                               used only to stop XGBoost early
    test       = rows [test_start, n_rows)    scored once, at the end
    """
    test_start = int(n_rows * train_frac)
    val_start = test_start - BUCKETS_PER_DAY
    return val_start, test_start
