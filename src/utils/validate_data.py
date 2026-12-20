"""Data checks for the raw trace and the bucketed series (replaces Great Expectations).

Each check returns a result dict:
    {"check": name, "passed": bool, "severity": "error" | "warning", "details": text}

- "error"   means the data would break the pipeline or give wrong forecasts
            (missing values, negative tokens, gaps in time, log of zero).
- "warning" means something worth knowing that doesn't stop the pipeline
            (outliers: real traffic spikes are expected and are kept).

The pipeline calls `assert_valid` to stop on errors; the app shows the full list.
"""
import pandas as pd

from src.utils.utils import BUCKET, BUCKETS_PER_DAY, HORIZON

TRACE_COLUMNS = ["ContextTokens", "GeneratedTokens"]
BUCKET_COLUMNS = ["requests", "context_tokens", "generated_tokens"]


def _result(check, passed, details, severity="error"):
    return {"check": check, "passed": bool(passed), "severity": severity, "details": details}


def _common_checks(df, columns):
    """Checks shared by the raw trace and the buckets: columns, rows, nulls, negatives, time order."""
    missing = [c for c in columns if c not in df.columns]
    results = [_result("expected columns", not missing,
                       f"missing: {missing}" if missing else f"found {columns}")]
    if missing:
        return results   # the remaining checks need these columns

    results.append(_result("not empty", len(df) > 0, f"{len(df):,} rows"))

    n_null = int(df[columns].isna().sum().sum())
    results.append(_result("no missing values", n_null == 0, f"{n_null:,} missing values"))

    n_negative = int((df[columns] < 0).sum().sum())
    results.append(_result("no negative counts", n_negative == 0, f"{n_negative:,} negative values"))

    is_time_index = isinstance(df.index, pd.DatetimeIndex)
    results.append(_result("timestamp index", is_time_index, f"index type: {type(df.index).__name__}"))
    if is_time_index:
        results.append(_result("sorted by time", df.index.is_monotonic_increasing,
                               "ascending" if df.index.is_monotonic_increasing else "out of order"))
        results.append(_result("UTC timestamps", str(df.index.tz) == "UTC", f"timezone: {df.index.tz}"))
    return results


def _can_continue(results):
    """The later checks need the columns and a time index; other failures don't stop them."""
    blocking = {"expected columns", "not empty", "timestamp index"}
    return all(r["passed"] for r in results if r["check"] in blocking)


def validate_trace(df):
    """Checks on the raw request-level trace (one row per request)."""
    results = _common_checks(df, TRACE_COLUMNS)
    if not _can_continue(results):
        return results

    # every request should read at least one token; 0 suggests a logging problem
    n_zero = int((df["ContextTokens"] == 0).sum())
    results.append(_result("every request has context tokens", n_zero == 0,
                           f"{n_zero:,} requests with 0 context tokens", severity="warning"))

    days = (df.index[-1] - df.index[0]) / pd.Timedelta("1D")
    results.append(_result("covers at least 2 days", days >= 2,
                           f"{days:.1f} days ({df.index[0]:%b %d %H:%M} to {df.index[-1]:%b %d %H:%M})"))
    return results


def validate_buckets(df, freq=BUCKET, z_limit=3.0):
    """Checks on the per-bucket series before features are built from it."""
    results = _common_checks(df, BUCKET_COLUMNS)
    if not _can_continue(results):
        return results

    # regular spacing: the lag features count rows, so a missing bucket would make
    # "3 rows back" mean something other than 15 minutes
    steps = df.index.to_series().diff().dropna()
    n_gaps = int((steps != pd.Timedelta(freq)).sum())
    results.append(_result(f"no gaps (every {freq})", n_gaps == 0, f"{n_gaps:,} irregular steps"))

    # the features and target use log(value / last value), and log(0) is -infinity
    zero_cols = {c: int((df[c] == 0).sum()) for c in BUCKET_COLUMNS}
    n_zero = sum(zero_cols.values())
    results.append(_result("no empty buckets", n_zero == 0,
                           "none" if n_zero == 0 else f"zero values per column: {zero_cols}"))

    # enough history: one day for "same time yesterday", plus the horizon and room for a test period
    min_rows = 2 * BUCKETS_PER_DAY + HORIZON
    results.append(_result("enough history", len(df) >= min_rows,
                           f"{len(df):,} buckets (need at least {min_rows:,})"))

    # requests and tokens should rise and fall together
    corr = df["requests"].corr(df["context_tokens"])
    results.append(_result("requests track tokens", corr > 0.5,
                           f"correlation {corr:.2f}", severity="warning"))

    # outliers by z-score (notebook cell 7); reported, never removed
    for col in ["context_tokens", "generated_tokens"]:
        z = (df[col] - df[col].mean()) / df[col].std()
        n_out = int((z.abs() > z_limit).sum())
        results.append(_result(f"{col} outliers (|z| > {z_limit:g})", n_out == 0,
                               f"{n_out} of {len(df):,} buckets", severity="warning"))
    return results


def summarize(results):
    """The results as a table, failed checks first."""
    table = pd.DataFrame(results)
    return table.sort_values(["passed", "severity"]).reset_index(drop=True)


def assert_valid(results, name="data"):
    """Raise ValueError listing every failed error-level check; warnings don't raise."""
    failed = [r for r in results if not r["passed"] and r["severity"] == "error"]
    if failed:
        lines = "\n".join(f"  - {r['check']}: {r['details']}" for r in failed)
        raise ValueError(f"{name} failed {len(failed)} check(s):\n{lines}")
