# `eda.ipynb`, explained line by line

This guide walks through every cell of `notebooks/eda.ipynb` in order. Cell numbers count from 0, top to bottom, including markdown cells.

---

## 0. How this notebook maps onto the ML cycle you know

The cycle you learned:

> import data → clean + explore → prepare for training (more cleaning, split) → train → evaluate

This notebook follows the same cycle. The stages look a little different because this is a **time series forecasting** problem rather than an ordinary table of independent rows.

| Your stage | Notebook section | Cells | What's different for time series |
|---|---|---|---|
| Import data | 1. Setup | 2–3 | Data comes from S3 and is cached locally as Parquet. Raw requests are rolled up into 5-minute **buckets**: that's the "table" we actually model. |
| Clean | 2. Data checks | 5–7 | Very little needed cleaning: no nulls, no zero-token rows, no empty buckets, no outliers. The real "cleaning" happened while loading (typed columns, sorted timestamps). |
| Explore | 3. Exploratory analysis | 9–13 | Besides distributions, we look at **time structure**: daily cycle (hour profile), autocorrelation, and decomposition into trend/seasonality/residual. |
| Prepare for training | 4–5. Features, split | 15–17 | Features are **past values** (lags), and every one must be at least 15 minutes old (the no-peeking rule). The split is **by time**, never shuffled. |
| Train | 6. Models | 19–20 | Baselines + linear regression + XGBoost point forecast + XGBoost P90 forecast, early-stopped on a validation day. |
| Evaluate | 6. Metrics | 21–25 | Every model is compared with simple baselines on the same test period. |
| Compare | 7. LSTM | 26–39 | The same split and test set, but the data is cut into **windows** (sequences of past buckets) and scaled. First one series step by step, then all four in a loop, then all models side by side. |
| Explain | 8. Feature relevance | 40–44 | Which features matter: XGBoost's own importance, and an **ablation** (retrain without a feature group, see how much worse it gets). |
| Check robustness | 9. Varied splits | 45–49 | Retrain every model with the cut at 60, 70 and 80% of the week, to check the ranking isn't an accident of one test window. |

Two ideas run through the whole notebook:

1. **Shape of the data.** Each row of the modeling table is one 5-minute bucket. Each workload (code, conv) has 2,016 buckets (7 days × 288 buckets per day), and there are four target series: code/conv × context/generated tokens.
2. **No peeking.** The forecast is made 15 minutes (3 buckets) before the bucket it predicts. Anything the model sees must have been known at that moment.

---

## Cell 0 (markdown): title

States the goal: forecast tokens per 5-minute bucket, 15 minutes ahead, for four series. Also lists the metrics: MAE and sMAPE for the point forecast, pinball loss and coverage for the P90 forecast. All four are explained in Cell 19.

## Cell 1 (markdown): "1. Setup"

A section heading.

---

## Cell 2: imports and constants

### Imports

| Line | What it brings in | Used for |
|---|---|---|
| `from pathlib import Path` | Object-style file paths | Building paths like `data/raw/code.parquet` (Cell 3) |
| `import boto3` | The AWS SDK | Downloading the trace CSVs from S3 |
| `import numpy as np` | Fast array math | `np.log`, `np.exp`, `np.mean`, etc. |
| `import pandas as pd` | DataFrames | Almost everything |
| `import pyarrow as pa` | Apache Arrow (columnar data) | Declaring column types when reading the CSV |
| `import pyarrow.csv as pa_csv` | Arrow's CSV reader | Reading the big CSVs fast and with little memory |
| `import matplotlib.pyplot as plt` | Plotting | All figures |
| `import matplotlib.dates as mdates` | Date-axis helpers | Formatting x-axis labels as "May 10" |
| `import xgboost as xgb` | Gradient-boosted trees | The forecasting model |
| `from statsmodels.tsa.seasonal import STL` | STL decomposition | Splitting a series into trend + daily pattern + leftover (Cell 12) |
| `from statsmodels.tsa.stattools import acf` | Autocorrelation function | Figure 4 (Cell 11) |
| `from sklearn.linear_model import LinearRegression` | Ordinary least-squares regression | The simplest learned model (Cell 20) |
| `from sklearn.metrics import mean_absolute_error` | Scikit-learn's MAE | Scoring point forecasts (Cell 20) |
| `from sklearn.model_selection import TimeSeriesSplit` | Time-ordered cross-validation folds | `cross_val_smape` (Cell 19) |

### Constants

Writing these once at the top means a change in one place updates the whole notebook.

```python
BUCKET = "5min"          # forecasting granularity (README 3.3)
```
- The bucket size, as a pandas frequency string. Every resample uses it.

```python
HORIZON = 3              # predict 3 buckets = 15 minutes ahead (README 3.4)
```
- How far ahead we forecast, counted in buckets: 3 × 5 minutes = 15 minutes. All the "no-peeking" shifts use this number.

```python
BUCKETS_PER_DAY = 288    # 24h of 5-minute buckets
```
- 24 hours × 12 buckets per hour = 288. Used for "same time yesterday" (shift by 288), the STL period, and the 1-day validation set.

```python
TRAIN_FRAC = 0.8         # chronological split: first 80% train, last 20% test
```
- The first 80% of buckets (in time order) are for training, the last 20% for testing.

```python
WORKLOADS = ["code", "conv"]
TARGETS = ["context_tokens", "generated_tokens"]
```
- The two workloads and the two target columns. Loops like `for name in WORKLOADS` / `for target in TARGETS` visit all four series.

```python
COLORS = {"code": "tab:blue", "conv": "#d95f02"}
LABELS = {"code": "Code", "conv": "Conversation"}
```
- Dictionaries that map a workload name to its plot color and display name, so every figure styles them the same way.

---

## Cell 3: loading data (S3 → Parquet cache → 5-minute buckets)

This cell **only defines** things (a client, paths, three functions). Nothing is downloaded until a function is called later.

```python
s3 = boto3.client('s3', region_name='us-east-2')
bucket = 'amzn-s3-azurellm-bucket'
```
- Creates an S3 client for the `us-east-2` region. No network call happens yet.
- `bucket` is the S3 bucket (storage container) holding the CSVs. Note this is an S3 "bucket", unrelated to our 5-minute time buckets.

```python
TRACE_KEYS = {
    "code": "AzureLLMInferenceTrace_code_1week.csv",
    "conv": "AzureLLMInferenceTrace_conv_1week.csv",
}
```
- Maps a short name to the file's name ("key") inside the S3 bucket.

```python
DATA_DIR = (Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()) / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
```
- `Path.cwd()` is the folder the notebook is running from. If that's `notebooks/`, go up one level (`.parent`) to the project root; otherwise assume we're already at the root.
- The `/` operator joins paths: the result is `<project>/data`, `<project>/data/raw` and `<project>/data/processed`.

### `load_trace(name)`: one row per request

```python
def load_trace(name):
    path = RAW_DIR / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
```
- The cache file is `data/raw/code.parquet` or `data/raw/conv.parquet`.
- If it already exists, read it and return immediately. This is the fast path on every run after the first.

The rest runs only on the first run:

```python
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RAW_DIR / f"{name}.csv"
    s3.download_file(bucket, TRACE_KEYS[name], str(csv_path))
```
- Make sure `data/raw/` exists. `parents=True` creates missing parent folders; `exist_ok=True` means no error if it already exists.
- Download the CSV from S3 **straight to disk**. Holding a ~1 GB file in memory is what caused your earlier `MemoryError`.

```python
    table = pa_csv.read_csv(csv_path, convert_options=pa_csv.ConvertOptions(column_types={
        "TIMESTAMP":       pa.timestamp("us", tz="UTC"),
        "ContextTokens":   pa.int32(),
        "GeneratedTokens": pa.int32(),
    }))
```
- pyarrow reads the CSV, and the column types are declared up front:
  - `TIMESTAMP` is parsed directly into a UTC datetime with microsecond (`"us"`) precision. Pandas would first create ~27 million Python strings, which needs several GB of RAM.
  - Token counts become 32-bit integers, half the memory of the default 64-bit. Counts top out around 8,000, far below the int32 limit (~2.1 billion).

```python
    df = table.to_pandas().set_index("TIMESTAMP").sort_index()
```
- Convert the Arrow table into a pandas DataFrame.
- `set_index("TIMESTAMP")` makes the timestamp the row index. Time-series tools such as `resample` and `.index.hour` need a datetime index.
- `sort_index()` puts the rows in time order.

```python
    df.to_parquet(path)
    csv_path.unlink()
    return df
```
- Save the cache as Parquet, a compressed columnar format that keeps the column types, including timezone-aware timestamps.
- Delete the CSV (`unlink` = delete file) since it's no longer needed.

### `to_buckets(df, freq)`: from requests to a time series

```python
def to_buckets(df, freq=BUCKET):
    return pd.DataFrame({
        "requests":         df["ContextTokens"].resample(freq).size(),
        "context_tokens":   df["ContextTokens"].resample(freq).sum(),
        "generated_tokens": df["GeneratedTokens"].resample(freq).sum(),
    })
```
- `resample("5min")` groups rows into consecutive 5-minute windows by their timestamp, like a `groupby` on time.
- `.size()` counts the rows (requests) in each window. Using the `ContextTokens` column is arbitrary: any column gives the same count.
- `.sum()` totals the tokens in each window.
- The result has one row per 5-minute bucket and three columns. `context_tokens` and `generated_tokens` are the **targets**.

### `load_buckets(name, freq)`: cached bucketed series

```python
def load_buckets(name, freq=BUCKET):
    path = PROCESSED_DIR / f"{name}_{freq}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    buckets = to_buckets(load_trace(name), freq)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    buckets.to_parquet(path)
    return buckets
```
- Same caching pattern as `load_trace`: read `data/processed/code_5min.parquet` if it exists.
- Otherwise load the raw trace, bucket it, save, and return.
- Because the bucketed file is tiny (~50 KB), every later cell can call `load_buckets(...)` freely.

---

## Cell 4 (markdown): "2. Data checks"

A section heading. This is the **cleaning** stage of your cycle.

## Cell 5: integrity checks (is anything broken?)

```python
for name in WORKLOADS:
    raw = load_trace(name)
    buckets = load_buckets(name)
```
- For each workload, load the raw trace (one row per request) and its 5-minute buckets.

```python
    print(f"{name}: {len(raw):,} requests from {raw.index[0]} to {raw.index[-1]}")
```
- Number of rows = number of requests (16.8M code, 27.3M conv). `:,` adds thousands separators.
- First and last timestamps. The index is sorted, so these are the earliest and latest. They confirm each trace covers 7 days.

```python
    print("  null values:", raw.isnull().sum().sum())
```
- `isnull()` marks every missing cell as True. The first `.sum()` counts per column, the second adds the columns together. Result: 0, so there's nothing to fill or drop.

```python
    print("  smallest token count:", raw.min().min())
```
- `raw.min()` gives the smallest value in each column, and `.min()` again gives the smallest overall. Result: 1, so there are no zero or negative token counts, i.e. no invalid rows.

```python
    print("  5-minute buckets:", len(buckets), "| empty buckets:", (buckets["requests"] == 0).sum())
```
- 2,016 buckets each. `(... == 0)` marks buckets with zero requests, and `.sum()` counts the Trues. Result: 0, so the time series has no gaps.

```python
    print("  context vs generated correlation (Pearson):", round(raw["ContextTokens"].corr(raw["GeneratedTokens"]), 3))
    print("  context vs generated correlation (Spearman):", round(raw["ContextTokens"].corr(raw["GeneratedTokens"], method="spearman"), 3))
```
- Do long prompts get long answers? **Pearson** measures a straight-line relationship. **Spearman** measures whether one tends to rise when the other rises (it compares ranks, so it isn't thrown off by extreme values).
- Code ≈ 0 (no relationship), conv ≈ 0.39 Pearson. This is one reason context and generated tokens are modeled separately: one doesn't predict the other.

## Cell 6: summary statistics of the four targets

```python
rows = []
for name in WORKLOADS:
    df = load_buckets(name)
    for target in TARGETS:
        s = df[target]
        rows.append({"series": f"{name} {target}", "mean": s.mean(), "std": s.std(),
                     "min": s.min(), "median": s.median(), "max": s.max(), "cv": s.std() / s.mean()})
```
- Loop over all four series and collect one dictionary (= one table row) per series.
- **cv (coefficient of variation)** = std ÷ mean, i.e. how much a series swings relative to its own size. Code ≈ 0.8–0.9 (very bursty), conv ≈ 0.3 (smooth). It's comparable across series with very different scales.

```python
pd.DataFrame(rows).set_index("series").round(2)
```
- Turn the list of rows into a table, label the rows by series name, and display it rounded to 2 decimals. This "build a list of row dictionaries, then `pd.DataFrame(rows)`" pattern is used again for the results tables in Cell 20.

## Cell 7: outlier check (z-scores)

```python
for name in ["code", "conv"]:
    df = load_buckets(name)
    for col in ["context_tokens", "generated_tokens"]:
```
- Loop over all four series. These lists are the same as `WORKLOADS` and `TARGETS`, just written out.

```python
        z = (df[col] - df[col].mean()) / df[col].std()
```
- **z-score**: how many standard deviations each bucket is from the average bucket. z = 2 means "2 standard deviations above average".

```python
        n_outliers = (z.abs() > 3).sum()
        print(f"{name} {col}: {n_outliers} outliers out of {len(df)} buckets")
```
- `.abs()` counts very low values as well as very high ones. `> 3` is the usual outlier threshold, and `.sum()` counts them.
- Result: 0 in every series. Even if there were some, we'd keep them: real demand spikes are exactly what capacity planning (P90) must cover.

---

## Cell 8 (markdown): "3. Exploratory analysis"

A section heading. This is the **explore** stage.

## Cell 9: Figure 2, tokens per request (distributions)

```python
bins = np.logspace(0, 4, 60)
```
- 60 bin edges spaced evenly on a **log scale** from 10⁰ = 1 to 10⁴ = 10,000. Token counts span four orders of magnitude, so even-width bins would squash everything into the first bar.

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
```
- One figure with 1 row × 2 plots. `axes[0]` is the left plot, `axes[1]` the right. `figsize` is width × height in inches.

```python
for name in WORKLOADS:
    sample = load_trace(name).sample(2_000_000, random_state=0)
    axes[0].hist(sample["ContextTokens"], bins=bins, density=True, alpha=0.6, color=COLORS[name], label=LABELS[name])
    axes[1].hist(sample["GeneratedTokens"], bins=bins, density=True, alpha=0.6, color=COLORS[name], label=LABELS[name])
```
- `sample(2_000_000, ...)` picks 2 million random requests (plotting 27M rows would be slow). `random_state=0` makes the "random" pick identical every run. `2_000_000` is just 2000000 with underscores for readability.
- One histogram per workload on each plot.
- `density=True` scales the bars so each histogram's total area is 1, so you compare the *shape* of the two distributions rather than raw counts.
- `alpha=0.6` makes the bars semi-transparent so the overlap is visible.

```python
for ax, kind in zip(axes, ["Context", "Generated"]):
    ax.set_xscale("log")
    ax.set_title(f"{kind} tokens per request: distribution")
    ax.set_xlabel(f"{kind} tokens per request (log scale)")
    ax.set_ylabel("Density")
```
- `zip` pairs each plot with its name: (left, "Context"), (right, "Generated").
- `set_xscale("log")` draws the x-axis on a log scale to match the log bins.

```python
axes[0].legend()
plt.tight_layout()
plt.show()
```
- Legend on the left plot only (same colors on both). `tight_layout()` stops titles and labels overlapping, and `show()` renders the figure.

**What it tells you:** both distributions are heavy-tailed (a few very large requests). Code answers are tiny (mostly 1–3 tokens), conv answers are longer, so the two workloads are different populations.

## Cell 10: Figure 3, hour-of-day profile

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, target in zip(axes, TARGETS):
    for name in WORKLOADS:
        s = load_buckets(name)[target]
```
- Left plot = context tokens, right plot = generated tokens. Each plot shows both workloads. `s` is one target series.

```python
        by_hour = (s / s.mean()).groupby(s.index.hour)
```
- `s / s.mean()` rescales the series so 1.0 = the weekly average. That lets code and conv share an axis despite very different volumes.
- `.groupby(s.index.hour)` groups buckets by hour of day (0–23), across all 7 days.

```python
        ax.plot(by_hour.mean(), color=COLORS[name], lw=2, label=LABELS[name])
```
- The line is the average ratio for each hour, i.e. the typical daily shape. `lw` is line width.

```python
        ax.fill_between(range(24), by_hour.quantile(0.25), by_hour.quantile(0.75), color=COLORS[name], alpha=0.2)
```
- Shades the band between the 25th and 75th percentile for each hour (where the middle half of the values fall). A wide band means that hour varies a lot from day to day. For code, that variation is the weekday vs. weekend difference.

```python
    ax.set_title(f"{target.split('_')[0].capitalize()} tokens: hour-of-day profile")
```
- `"context_tokens".split('_')[0]` gives `"context"`, and `.capitalize()` gives `"Context"`.

```python
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel("Ratio to weekly mean")
    ax.set_xticks(range(0, 24, 3))
```
- Labels, and a tick every 3 hours.

**What it tells you:** code peaks around 19:00 UTC at about 2.2× its mean and bottoms out around 08:00. Conv only varies between ~0.7× and ~1.25×. So `hour` is a strong feature for code and a weak one for conv.

## Cell 11: Figure 4, autocorrelation

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
```
- `sharey=True` gives both plots the same y-axis range so they're directly comparable.

```python
for ax, target in zip(axes, TARGETS):
    for name in WORKLOADS:
        ax.plot(acf(load_buckets(name)[target], nlags=2 * BUCKETS_PER_DAY), color=COLORS[name], label=LABELS[name])
```
- `acf(series, nlags=576)` returns 577 numbers. Number *k* is the correlation between the series and itself shifted *k* buckets back. Lag 1 = "how similar is a bucket to the one 5 minutes earlier", and lag 288 = "…to the same time yesterday".
- `ax.plot(array)` uses the array position (the lag) as x.

```python
    ax.axvline(BUCKETS_PER_DAY, color="black", ls="--", lw=1)
    ax.text(BUCKETS_PER_DAY + 4, 0.95, "24 h")
```
- A dashed vertical line at lag 288 (one day), with a "24 h" label just to its right near the top.

```python
    ax.set_title(...)
    ax.set_xlabel("Lag (5-minute buckets)")
axes[0].set_ylabel("ACF")
axes[0].legend(loc="lower left")
plt.tight_layout()
plt.show()
```
- Labels, legend and render.

**What it tells you:** very high correlation at short lags (~0.96–0.99 at 15 minutes), so recent values are the best predictors. That's why "last value" is a strong baseline. At 24 hours, code is 0.64 and conv only ~0.3, so "same time yesterday" helps code but not conv.

## Cell 12: STL decomposition

```python
for name in WORKLOADS:
    df = load_buckets(name)
    for col in TARGETS:
```
- One decomposition per series, four plots in total.

```python
        series = np.log(df[col]).rename(f"{name} log {col}")
```
- `np.log` takes the natural log of every bucket. On a log scale, a change is measured as a percentage of the level, which suits code (its weekday swings are much larger than its weekend swings).
- `.rename(...)` sets the series name, which STL's plot uses as its title.

```python
        result = STL(series, period=BUCKETS_PER_DAY).fit()
```
- STL splits the series into three parts that add back up to it: **trend** (slow movement across days), **seasonal** (the repeating daily shape, `period=288`) and **residual** (whatever is left).
- Unlike classical decomposition, STL lets the daily shape change gradually from day to day.

```python
        fig = result.plot()
        fig.set_size_inches(12, 8)
        plt.show()
```
- `result.plot()` draws four panels: the series, trend, seasonal and residual. The other two lines set the size and render.

## Cell 13 (markdown): decomposition takeaways

Your notes on what the plots mean: a daily cycle plus a weekday/weekend level, code vs. conv differences, conv's test period being a Saturday, and why STL. These conclusions drive the feature choices in Cell 15.

---

## Cell 14 (markdown): "4. Leak-free features"

The **prepare for training** stage. It explains the two rules behind Cell 15:

1. **No peeking:** a feature may only use data from 15 minutes before the predicted bucket or earlier. (The old `requests` feature broke this.)
2. **Predict the change, not the level:** trees can't output values above the largest they saw in training, so the model predicts `log(y / last value)`.

## Cell 15: feature engineering

### `make_features(df, target)`

```python
def make_features(df, target):
    y = df[target]
    last = y.shift(HORIZON)  # newest value we know 15 minutes before the bucket
```
- `y` is the target column, one value per bucket.
- **`shift(3)` is the key operation.** It moves every value down 3 rows, so the row for 12:15 now holds the value from 12:00. That's the newest value known when forecasting 12:15. The first 3 rows become NaN (nothing came before them).

```python
    X = pd.DataFrame(index=df.index)
```
- An empty feature table with the same timestamps as the data. Each line below adds one column (feature). They're grouped by comment in the notebook: calendar, current level, older values, last hour, requests.

**Calendar**

```python
    X["hour"] = df.index.hour
    X["is_weekend"] = (df.index.day_of_week >= 5).astype(int)
```
- Hour of day (0–23), read from the timestamp. It captures the daily cycle (Figure 3). It's always known in advance, so it's safe.
- `day_of_week` runs Monday = 0 … Sunday = 6, so `>= 5` means Saturday or Sunday. `.astype(int)` turns True/False into 1/0.

**Current level**

```python
    X["log_last_value"] = np.log(last)
```
- The log of the last known value. It tells the model whether demand is currently high or low.

**Older values compared with the last known value**

```python
    X["vs_30min_ago"] = np.log(y.shift(HORIZON + 3) / last)
    X["vs_1h_ago"] = np.log(y.shift(HORIZON + 9) / last)
    X["vs_yesterday"] = np.log(y.shift(BUCKETS_PER_DAY) / last)
```
- `y.shift(6)` is the value 30 minutes before the prediction time (15 + 15 minutes). Dividing by `last` and taking the log gives "how different was it then compared to now". Positive means demand was higher before, i.e. it's falling.
- `shift(12)` is the same idea one hour back (15 + 45 minutes). Together they describe the **recent direction**.
- `shift(288)` is the same bucket 24 hours earlier: the daily pattern seen from yesterday. It's NaN for the whole first day.

**Last hour of known values**

```python
    X["vs_mean_1h"] = np.log(last.rolling(12).mean() / last)
    X["std_1h"] = last.rolling(12).std() / last
```
- `last.rolling(12).mean()` is the average of the 12 known buckets (one hour) ending at `last`. Relative to `last`, it says whether the current value is above or below its recent average.
- **Shift first, then roll:** the rolling window is built on `last` (already shifted), so it never includes the bucket being predicted. Rolling on `y` would leak.
- `std_1h` is how jumpy the last known hour was, as a fraction of the current level. It's especially useful for the P90 model: noisier periods need a bigger margin.

**Requests**

```python
    X["requests_lag_15min"] = df["requests"].shift(HORIZON)
```
- Request count from 15 minutes earlier. This is the safe version of the old leaky `requests` feature.

```python
    y_change = np.log(y / last)
    return X, y_change, last
```
Returns three things:
- `X`: the features.
- `y_change`, **the target**: `log(y / last)`, how much the bucket changed relative to 15 minutes before. For example, 0.1 means about 10% higher.
- `last`: needed later to turn a predicted change back into tokens with `last × exp(change)`.

**Why build features before splitting?** All features look only backward. The first test rows can use values from the end of the training period, which is exactly what happens in production. Building features after splitting would wrongly blank out the start of each piece.

```python
X, y_change, last = make_features(load_buckets("code"), "context_tokens")
X.iloc[BUCKETS_PER_DAY:].head()
```
- A preview of the features for one series. It skips the first day (where `vs_yesterday` is NaN) and shows 5 rows, so you can check the values look sensible.

---

## Cell 16 (markdown): "5. Train / validation / test split"

A section heading.

## Cell 17: the split, printed boundaries, and Figure 1

### The two cut points

```python
n = len(load_buckets("code"))
test_start = int(n * TRAIN_FRAC)
val_start = test_start - BUCKETS_PER_DAY
```
- `n` = 2,016 buckets. Both workloads have the same length, so one set of cut points works for both.
- `test_start` = 80% of 2,016 = 1,612 (`int` rounds down). Everything from row 1,612 onward is the **test** set.
- `val_start` = 1,612 − 288 = 1,324. The last day before the test set is the **validation** set.

So the data is cut by row position into three consecutive pieces, in time order:

| Piece | Rows | Used for |
|---|---|---|
| train | `0 : val_start` (the oldest ~4.6 days) | fitting the models |
| validation | `val_start : test_start` (1 day) | telling XGBoost when to stop adding trees |
| test | `test_start :` (the last ~1.4 days) | the final scores, used once |

`.iloc[a:b]` selects rows by position, from `a` up to (but not including) `b`. There's **no shuffling**: the test set always comes after everything the model learned from. These two numbers are reused in Cell 20.

```python
for name in WORKLOADS:
    t = load_buckets(name).index
    print(f"{name}: train {t[0]:%b %d %H:%M} -> {t[val_start - 1]:%b %d %H:%M} | "
          f"validation -> {t[test_start - 1]:%b %d %H:%M} | test {t[test_start]:%b %d %H:%M} -> {t[-1]:%b %d %H:%M}")
```
- `t` is the list of timestamps. `t[val_start - 1]` is the last training bucket, `t[test_start - 1]` the last validation bucket, `t[test_start]` the first test bucket.
- `:%b %d %H:%M` inside an f-string formats a timestamp as e.g. "May 15 14:20".

### Figure 1

```python
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for row, name in enumerate(WORKLOADS):
    df = load_buckets(name)
```
- A 2×2 grid of plots. `enumerate` gives `(0, "code")` then `(1, "conv")`, and the row number picks the grid row.

```python
    for col, (target, unit, scale) in enumerate([("context_tokens", "Million tokens", 1e6),
                                                 ("generated_tokens", "Thousand tokens", 1e3)]):
```
- The column number, plus a tuple per target: the column name, the y-axis label, and the number to divide by. Generated tokens are about 100× smaller, so they're shown in thousands.

```python
        s = df[target] / scale
        ax = axes[row, col]
        ax.plot(s.iloc[:val_start], color=COLORS[name], lw=0.8)
        ax.plot(s.iloc[val_start:test_start], color="grey", lw=0.8)
        ax.plot(s.iloc[test_start:], color="black", lw=0.8)
        ax.axvline(s.index[test_start], color="grey", ls="--", lw=1)
```
- The same three slices as the model uses: training in the workload color, validation in grey, test in black, and a dashed line where the test period starts. Plotting a Series directly uses its timestamps as x.

```python
        ax.set_title(...)
        ax.set_ylabel(unit)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
```
- Formats x-axis dates as "May 10" (`%b` = short month name, `%d` = day).

---

## Cell 18 (markdown): "6. Models and metrics"

Lists what's trained (baselines, linear regression, XGBoost point, XGBoost P90) and how it's checked (test set once, cross-validation on training).

## Cell 19: metric functions and two XGBoost helpers

### `smape(y, pred)`

```python
def smape(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return 100 * np.mean(2 * np.abs(pred - y) / (np.abs(y) + np.abs(pred)))
```
- `np.asarray` converts pandas Series to plain arrays, so values line up by position rather than by index label.
- For each bucket: the miss `|pred − y|` divided by the average size of actual and forecast `(|y| + |pred|) / 2`, i.e. the miss as a percentage. `np.mean` averages over buckets, and `100 *` turns it into %.
- **Why sMAPE:** it's scale-free, so code and conv can be compared. Regular MAPE divides by `y` alone and blows up when `y` is near zero.

### `pinball(y, pred, q=0.9)`

```python
def pinball(y, pred, q=0.9):
    diff = np.asarray(y) - np.asarray(pred)
    return np.mean(np.maximum(q * diff, (q - 1) * diff))
```
- `diff > 0` means we **under**-predicted (actual above forecast). The loss is then `0.9 × diff`.
- `diff < 0` means we **over**-predicted. The loss is `0.1 × |diff|` (`(q − 1) × diff` = `−0.1 × diff`, which is positive).
- `np.maximum` picks whichever of the two applies. Under-predicting costs 9× more than over-predicting, which pushes a good forecast up to the 90th percentile.
- Lower is better. It's the standard score for quantile forecasts.

### `train_xgb(X_train, y_train, X_val, y_val, **extra_params)`

```python
def train_xgb(X_train, y_train, X_val, y_val, **extra_params):
    model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=50, **extra_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model
```
- `XGBRegressor` builds trees one at a time. Each new tree corrects the errors of the ones before it ("boosting").
  - `n_estimators=2000`: the maximum number of trees.
  - `learning_rate=0.05`: each tree's correction is scaled down to 5%. Smaller steps need more trees but generalize better.
  - `early_stopping_rounds=50`: after each tree, score the **validation** set, and stop once 50 trees in a row haven't improved it. The model then predicts using the best tree count (`best_iteration`). This prevents overfitting and is why the test set must never be used here.
- `eval_set=[(X_val, y_val)]` is the validation data early stopping watches. `verbose=False` hides the per-tree log.
- `**extra_params` passes any extra settings through to `XGBRegressor`. Cell 20 uses it to switch to the P90 objective.

### `cross_val_smape(X, y, n_trees)`

```python
def cross_val_smape(X, y, n_trees):
    scores = []
    for train_idx, test_idx in TimeSeriesSplit(n_splits=5).split(X):
```
- **Why cross-validate?** One test window can be lucky or unlucky. CV repeats train-then-score on 5 different periods inside the training data.
- `TimeSeriesSplit(n_splits=5).split(X)` gives 5 pairs of row positions, in time order. Fold 1 trains on the oldest slice and scores the next slice. Fold 2 trains on more, scores the next, and so on. It never trains on the future (unlike shuffled `KFold`).

```python
        model = xgb.XGBRegressor(n_estimators=n_trees, learning_rate=0.05)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
```
- A fresh model per fold, trained on the fold's past and predicting its next period. There's no validation set inside a fold, so instead of early stopping it uses a fixed `n_trees` (Cell 20 passes the count early stopping found).

```python
        scores.append(smape(np.exp(y.iloc[test_idx]), np.exp(pred)))
    return np.mean(scores)
```
- `y` and `pred` are log **changes**. `np.exp` turns them into ratios (y / last), and sMAPE on ratios equals sMAPE on tokens, because `last` cancels out of the fraction.
- Returns the average sMAPE over the 5 folds.

## Cell 20: train everything and collect results

```python
smape_rows, mae_rows, p90_rows = [], [], []
forecasts = {}
xgb_models = {}
```
- Three lists that will each become a results table (one dictionary per row), a dictionary of test forecasts for the plot in Cell 24, and a dictionary that keeps each series' XGBoost model for the feature importance in Cell 41.

```python
for name in WORKLOADS:
    df = load_buckets(name)
    for target in TARGETS:
        series = f"{name} {target}"
        X, y_change, last = make_features(df, target)
```
- Everything below runs four times, once per series. Each series gets its **own** models. `series` is the row label, e.g. `"code context_tokens"`.

### Step 1: split

```python
        X_train, y_train = X.iloc[HORIZON:val_start], y_change.iloc[HORIZON:val_start]
        X_val, y_val = X.iloc[val_start:test_start], y_change.iloc[val_start:test_start]
        X_test = X.iloc[test_start:]
        y_test = df[target].iloc[test_start:]
        last_test = last.iloc[test_start:]
```
- The same cut points as Cell 17.
- Training starts at row `HORIZON` (3), not 0: the first 3 rows have no "last value" (shift made them NaN), so their target is NaN and XGBoost can't learn from them. NaN **features** (e.g. `vs_yesterday` on day 1) are fine: XGBoost handles missing feature values natively.
- For the test set we keep the **actual tokens** (`y_test`), not the change, because the metrics are in tokens. `last_test` is the last known value for each test bucket, needed to convert predictions back.

### Step 2: train

```python
        complete = X_train.notna().all(axis=1)
        linear_model = LinearRegression().fit(X_train[complete], y_train[complete])
```
- **Linear regression** fits one straight-line weight per feature, on the same features and the same log-change target as XGBoost. It shows how much the trees add over the simplest learned model.
- Unlike XGBoost, it can't handle missing values. `X_train.notna().all(axis=1)` is True for rows with no NaN in any feature, which drops the first day (no "same time yesterday" yet). The test rows have no NaN, so it can still predict all of them.

```python
        point_model = train_xgb(X_train, y_train, X_val, y_val)
        p90_model = train_xgb(X_train, y_train, X_val, y_val, objective="reg:quantileerror", quantile_alpha=0.9)
        xgb_models[series] = point_model
```
- **Point model:** the default objective (squared error) predicts the *expected* change.
- **P90 model:** the quantile objective with α = 0.9 (the pinball loss above) learns the change that actual demand stays under 90% of the time.

### Step 3: test-set forecasts in tokens

```python
        preds = {
            "last value": last_test,
            "mean last hour": last.rolling(12).mean().iloc[test_start:],
            "same time yesterday": df[target].shift(BUCKETS_PER_DAY).iloc[test_start:],
            "Linear regression": last_test * np.exp(linear_model.predict(X_test)),
            "XGBoost": last_test * np.exp(point_model.predict(X_test)),
        }
        p90_pred = last_test * np.exp(p90_model.predict(X_test))
```
- The three **baselines** are forecasts with no learning, which any model must beat. They follow the same no-peeking rule as the features:
  - **Last value:** predict the value from 15 minutes ago.
  - **Mean last hour:** predict the average of the last known hour.
  - **Same time yesterday:** predict yesterday's value for the same bucket.
- **Linear regression and XGBoost:** the models predict a log change, so turn it back into tokens with `last value × exp(change)`. `exp` undoes `log`, so a change of 0.1 means ×1.105, about +10.5%.
- `p90_pred` is the P90 forecast, converted the same way.

### Step 4: scores

```python
        smape_row = {"series": series}
        mae_row = {"series": series}
        for method, pred in preds.items():
            smape_row[method] = smape(y_test, pred)
            mae_row[method] = mean_absolute_error(y_test, pred) / 1e6
```
- Score each method on the same test buckets. Each method becomes a column in the row. MAE = average absolute miss in tokens, divided by 1e6 to show millions.

```python
        smape_row["XGBoost (CV on train)"] = cross_val_smape(X.iloc[HORIZON:test_start], y_change.iloc[HORIZON:test_start],
                                                             n_trees=point_model.best_iteration + 1)
```
- Cross-validation on train + validation together (rows `HORIZON` up to `test_start`), never touching the test set.
- `best_iteration` is the tree count early stopping picked, counting from 0, hence `+ 1`.

```python
        smape_rows.append(smape_row)
        mae_rows.append(mae_row)
        p90_rows.append({"series": series,
                         "pinball (M tokens)": pinball(y_test, p90_pred) / 1e6,
                         "coverage %": 100 * np.mean(y_test <= p90_pred)})
```
- Save the rows. The P90 row has two metrics:
  - **pinball loss** (lower is better).
  - **coverage**: `y_test <= p90_pred` is True where actual demand stayed under the P90 line. Its mean is the share of buckets, which should be close to 90%.

```python
        forecasts[series] = pd.DataFrame({"actual": y_test, "XGBoost": preds["XGBoost"], "P90": p90_pred})
```
- Save actual, point and P90 forecasts side by side in one small table, for the plot in Cell 24.

## Cell 21: sMAPE table

```python
pd.DataFrame(smape_rows).set_index("series").round(1)
```
- One row per series, one column per method (baselines first, then linear regression, XGBoost and XGBoost's CV score), displayed with 1 decimal.

**How to read it:** lower is better, and XGBoost has to beat the best baseline in its row to be worth using.

## Cell 22: MAE table

```python
pd.DataFrame(mae_rows).set_index("series").round(4)
```
- The same layout with MAE in millions of tokens per bucket. There's no CV column, because the CV only computes sMAPE.

## Cell 23: P90 table

```python
pd.DataFrame(p90_rows).set_index("series").round(3)
```
- Shows pinball loss and coverage per series. A good P90 has coverage near 90% and a low pinball loss. Very high coverage (e.g. 99%) with a high pinball loss would mean the margin is wastefully wide.

## Cell 24: forecast plot (test period)

```python
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for row, name in enumerate(WORKLOADS):
    for col, target in enumerate(TARGETS):
        f = forecasts[f"{name} {target}"] / 1e6
        ax = axes[row, col]
```
- Rows are workloads, columns are targets, same as Figure 1. `f` is the saved table for that series, divided by 1e6 to show millions of tokens.

```python
        ax.plot(f.index, f["actual"], color="black", lw=0.8, label="actual")
        ax.plot(f.index, f["XGBoost"], color=COLORS[name], lw=1, label="XGBoost")
        ax.plot(f.index, f["P90"], color=COLORS[name], lw=1, ls="--", label="XGBoost P90")
```
- Actual in black, the point forecast as a solid line, and P90 dashed.

```python
        ax.set_title(...)
        ax.set_ylabel("Million tokens per 5 min")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
axes[0, 0].legend()
plt.tight_layout()
plt.show()
```
- `DayLocator()` puts one tick per day, and the formatter labels it "May 16". The legend appears on the first plot only.

## Cell 25 (markdown): results

Summarizes the tables: XGBoost beats all baselines on code, conv doesn't beat last value (because its test period is a Saturday), linear regression is worse than last value everywhere (the patterns aren't linear), P90 coverage is 85–91%, and suggested next steps.

---

## Cell 26 (markdown): "7. Compare to Neural Network: LSTM"

A section heading. The goal: train an LSTM on the same series and score it on the same test buckets, so it can sit next to XGBoost in one table.

The section has two halves:
- **Cells 27–33: one series, step by step.** Code context tokens only, with just the token values as input. This is where the data prep is built and checked and the model size is explored.
- **Cells 34–37: all four series.** The same steps wrapped in two functions, with time-of-day and weekend inputs added, run in a loop.

## Cell 27: LSTM imports

```python
import tensorflow as tf
```
- TensorFlow, the deep-learning framework Keras runs on.

```python
from keras.models import Sequential
from keras.layers import Dense, LSTM, Input
```
- `Sequential` is a model built as a simple stack of layers.
- `Input` declares the shape of one example. For an LSTM that's (time steps, values per step), e.g. `(24, 1)`.
- `LSTM` is a recurrent layer that reads a **sequence** of time steps (e.g. the last 24 buckets) and keeps a memory as it goes.
- `Dense` is an ordinary fully connected layer. `Dense(1)` is the final layer that outputs the one predicted number.

```python
from sklearn.preprocessing import StandardScaler
```
- Rescales values to mean 0 and standard deviation 1. Neural networks need this (trees don't). Fit it on training rows only.

```python
from sklearn.metrics import mean_squared_error
```
- MSE. Nothing uses it: Keras computes MSE itself as the training loss, and the final scores use sMAPE and MAE in tokens. It's safe to delete.

```python
from keras.callbacks import EarlyStopping
```
- Stops training once the validation loss stops improving, the LSTM version of XGBoost's `early_stopping_rounds`.

```python
import keras

keras.utils.set_random_seed(7)
tf.config.experimental.enable_op_determinism()
```
- `keras.utils.set_random_seed(7)` fixes the random number generators of Python, NumPy and TensorFlow in one call, so the network's starting weights are the same every run.
- **A seed alone isn't enough.** Some TensorFlow operations add numbers in a different order from run to run, and tiny rounding differences grow during training: scores used to move by up to 0.8 sMAPE points between runs. `enable_op_determinism()` forces a fixed order, so every run now gives exactly the same results. It didn't make training noticeably slower here.

## Cell 28: data prep for one series (code context tokens)

```python
df_code = load_buckets(WORKLOADS[0]) # code
df_conv = load_buckets(WORKLOADS[1]) # conversation
dfs = [df_code, df_conv]
```
- Loads both bucketed series. `dfs` isn't used by the later cells.

```python
n = len(df_code)
test_start = int(n * TRAIN_FRAC)
val_start = test_start - BUCKETS_PER_DAY
```
- The same cut points as Cell 17 (1,612 and 1,324), so the LSTM's test set is exactly XGBoost's test set.

```python
LOOKBACK = 24   # how many past buckets the LSTM sees (2 hours)
```
- An LSTM reads a **window**: a short sequence of past values in time order. Each window here is 24 buckets long.

```python
values = np.log(df_code["context_tokens"]).to_numpy().reshape(-1, 1)

scaler = StandardScaler()
scaler.fit(values[:val_start])      # learn mean/std from TRAINING rows only
scaled = scaler.transform(values)   # then apply it to every row
```
- **Log** for the same reason as the STL cell: code's peaks are about 7× its troughs, and the log makes swings proportional to the level.
- **Scale**, because neural networks train badly on values in the tens of millions.
- **`fit` on `[:val_start]` only:** the scaler learns a mean and std. If it saw the validation or test rows, information about them would leak into training. It's the no-peeking rule applied to preprocessing.
- `.reshape(-1, 1)` turns a flat list into one column, the shape `StandardScaler` expects.

```python
X_seq, y_seq, target_rows = [], [], []

for t in range(LOOKBACK + HORIZON - 1, n):
    last_known = t - HORIZON
    X_seq.append(scaled[last_known - LOOKBACK + 1 : last_known + 1])
    y_seq.append(scaled[t, 0])
    target_rows.append(t)
```
- `t` is the row being predicted. Its window is the 24 rows ending at `t - 3`, the same 15-minute gap as `make_features`.
- The loop starts at row 26 because earlier rows don't have 24 known values before them.
- `target_rows` records which bucket each window predicts. The split needs it.

```python
train = target_rows < val_start
val = (target_rows >= val_start) & (target_rows < test_start)
test = target_rows >= test_start

X_train, y_train = X_seq[train], y_seq[train]
...
```
- **A window goes into a split based on the bucket it predicts**, not where its history starts. The first test window predicts May 15 14:20, and its history reaches back into the validation day. That's realistic: in production the forecaster would have that history too.
- Each boolean array (`train`, `val`, `test`) picks rows with `X_seq[train]`. The shapes are `(1298, 24, 1)`, `(288, 24, 1)` and `(404, 24, 1)`: (windows, time steps, values per step), the 3-D shape Keras expects.

## Cell 29: checking the windows line up

```python
last_value = np.exp(scaler.inverse_transform(X_test[:, -1, :]))[:, 0]
actual = df_code["context_tokens"].iloc[test_start:]
smape(actual, last_value)
```
- `X_test[:, -1, :]` is the last value in every test window, i.e. the "last value" baseline.
- `inverse_transform` undoes the scaling, and `np.exp` undoes the log, giving tokens again.
- It prints about **9.4**, the same as "last value" in the sMAPE table (Cell 21). That proves the windows and the split line up with the XGBoost setup. The same two-step undo is used later to turn LSTM predictions into tokens.

## Cell 30: comparing model sizes

```python
for units in [8, 16, 32, 64]:
    model = Sequential([Input(shape=(LOOKBACK, 1)), LSTM(units), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=200, batch_size=32, verbose=0,
                        callbacks=[EarlyStopping(patience=10, restore_best_weights=True)])
    val_scores[units] = min(history.history["val_loss"])
```
- Builds one model per size: one LSTM layer with `units` memory cells, then `Dense(1)` for the output.
- `compile` picks the optimizer (`adam`, a standard choice that adjusts its own step size) and the loss (`mse`, mean squared error on the scaled values).
- `fit` trains for up to 200 **epochs** (passes over the training data), in **batches** of 32 windows.
- `EarlyStopping(patience=10, restore_best_weights=True)` stops once validation loss hasn't improved for 10 epochs and keeps the best version.
- `val_scores` maps each size to its best validation loss.

**Why so few units?** An LSTM layer has `4 × units × (units + inputs + 1)` weights, and there are only 1,298 training windows. At 64 units the model has ~17,000 weights, 13× more than examples, so it can memorize instead of learn.

## Cell 31 (markdown)

16 units gave the lowest validation loss (0.0209). All four sizes are within about 2% of each other, which says model size isn't what's limiting this model. (Before determinism was turned on, an earlier run picked 8 units: with differences this small, the winner can flip from run to run.)

## Cell 32: the "last value" bar to clear

```python
last_val = X_val[:, -1, 0]
np.mean((y_val - last_val) ** 2)
```
- The "last value" baseline's MSE on the validation windows, in the **same scaled units** as `val_loss`. A raw loss like 0.02 means nothing on its own; this gives it a reference point (≈ 0.03 for code context).

## Cell 33 (markdown)

Every LSTM version must get a validation loss below this number to be adding anything beyond "copy the last value".

## Cell 34 (markdown): all four series

Explains the second half: 4 inputs per time step, 8/16/32 units tried per series, and one final test-set score per series.

## Cell 35: `make_lstm_data` and `train_lstm`

Cell 28's steps wrapped in a function, plus two improvements.

### `make_lstm_data(df, target, val_start, test_start)`

```python
    log_vals = np.log(df[target]).to_numpy().reshape(-1, 1)
    scaler = StandardScaler().fit(log_vals[:val_start])
    level = scaler.transform(log_vals)[:, 0]
```
- Same log + scale as Cell 28, fitted on training rows only. `[:, 0]` turns the one-column result back into a flat list.

```python
    hour = df.index.hour + df.index.minute / 60
    inputs = np.column_stack([
        level,
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        (df.index.day_of_week >= 5).astype(int),
    ])
```
- **The main improvement: 4 inputs per bucket instead of 1.** The decomposition showed the series are driven by the time of day and weekday vs. weekend, so the LSTM gets both (XGBoost already had them as `hour` and `is_weekend`).
- `hour` is fractional, e.g. 14:30 → 14.5.
- **Why sin and cos?** As a raw number, hour 23.9 and hour 0 look far apart, though they're minutes apart. Sin and cos together place each time on a circle, so midnight sits next to late evening.
- `np.column_stack` glues the four lists side by side into a table with one row per bucket and 4 columns.

```python
    for t in range(LOOKBACK + HORIZON - 1, len(df)):
        last_known = t - HORIZON
        X_seq.append(inputs[last_known - LOOKBACK + 1 : last_known + 1])
        y_seq.append(level[t])
        target_rows.append(t)
```
- The same windows as Cell 28, but each one now holds all 4 inputs, so a window's shape is `(24, 4)`. The target is still just the scaled level.

```python
    train = target_rows < val_start
    val = (target_rows >= val_start) & (target_rows < test_start)
    test = target_rows >= test_start
    return X_seq[train], y_seq[train], X_seq[val], y_seq[val], X_seq[test], scaler
```
- The same split by predicted row. The cut points are arguments rather than the notebook-wide `val_start` and `test_start`, so section 9 can call it with other splits. It returns the scaler too, because the loop needs it to turn predictions back into tokens. The test targets aren't returned: the loop scores against real tokens from `df` instead.

### `train_lstm(X_train, y_train, X_val, y_val, units)`

```python
    keras.utils.set_random_seed(7)
    model = Sequential([
        Input(shape=(LOOKBACK, X_train.shape[2])),
        LSTM(units),
        Dense(1),
    ])
```
- Reseeds before every model so each size starts from the same random state, which makes the comparison fairer.
- `X_train.shape[2]` is the number of inputs per step (4), so the function works whatever the window holds.
- The `compile` and `fit` lines are the same as Cell 30.

## Cell 36: the loop over all four series

```python
for name in WORKLOADS:
    df = load_buckets(name)
    for target in TARGETS:
        X_train, y_train, X_val, y_val, X_test, scaler = make_lstm_data(df, target, val_start, test_start)
```
- Same loop shape as Cell 20 for XGBoost, with the main split's cut points from Cell 17. Each series gets its own scaler and its own models.

```python
        last_value_loss = np.mean((y_val - X_val[:, -1, 0]) ** 2)
```
- Cell 32's check for every series. `X_val[:, -1, 0]` is the last time step's first input, the scaled level.

```python
        best_model, best_loss, best_units = None, np.inf, None
        for units in [8, 16, 32]:
            model = train_lstm(X_train, y_train, X_val, y_val, units)
            val_loss = model.evaluate(X_val, y_val, verbose=0)
            if val_loss < best_loss:
                best_model, best_loss, best_units = model, val_loss, units
```
- Cell 30's size comparison, but it keeps the winning model. `np.inf` (infinity) is the starting "best" so the first model always replaces it.
- `model.evaluate` returns the validation loss of the restored best weights.
- 64 units is dropped: it was never better, and it costs the most to train.

```python
        pred = np.exp(scaler.inverse_transform(best_model.predict(X_test, verbose=0)))[:, 0]
        actual = df[target].iloc[test_start:]
```
- **The test set, used once.** `predict` returns scaled log values with shape `(404, 1)`. `inverse_transform` and `np.exp` undo the scaling and the log, as in Cell 29, and `[:, 0]` flattens the result.
- `actual` holds the real token counts for the same 404 test buckets XGBoost was scored on.

```python
        lstm_rows.append({"series": ..., "units": best_units, "val loss": best_loss,
                          "val loss (last value)": last_value_loss,
                          "sMAPE %": smape(actual, pred),
                          "MAE (M tokens)": mean_absolute_error(actual, pred) / 1e6})
```
- One results row per series: the chosen size, its validation loss next to the "last value" bar, and the test scores in the same units as Cells 21–22.

**How to read it:** `val loss` should be below `val loss (last value)` in every row. It is, by 28–44%, so the LSTM learns more than "copy the last value". The chosen sizes are 32 units for code context and 8 for the other three series.

## Cell 37: sMAPE comparison table

```python
comparison = pd.DataFrame(smape_rows).set_index("series")[["last value", "Linear regression", "XGBoost"]]
comparison["LSTM"] = lstm_results["sMAPE %"]
comparison.round(1)
```
- Takes the "last value", linear regression and XGBoost columns from Cell 20's results and adds an LSTM column. The rows match up by series name.
- This is the main results table of the project, the sMAPE table in the report's Modeling section.

## Cell 38: MAE comparison table

```python
comparison_mae = pd.DataFrame(mae_rows).set_index("series")[["last value", "Linear regression", "XGBoost"]]
comparison_mae["LSTM"] = lstm_results["MAE (M tokens)"]
comparison_mae.round(4)
```
- The same table with MAE in millions of tokens per bucket. sMAPE says "how wrong in percent", MAE says "how many tokens off", which is what a capacity planner pays for.

## Cell 39 (markdown): LSTM results

The LSTM beats last value on the validation day for every series. On code it's effectively tied with XGBoost. On conv it handles the Saturday much better than XGBoost and ties last value on context tokens. It does better there because it never sees "same time yesterday", the feature that misleads XGBoost (see section 8).

---

## Cell 40 (markdown): "8. Which features matter?"

The rubric asks you to justify the value of each independent variable. This section looks at it in two ways:
- **Importance (gain):** what the model itself reports. Each time a tree splits on a feature, the split reduces the error by some amount (the "gain"). Adding these up per feature shows which features the trees leaned on.
- **Ablation:** an experiment. Remove a group of features, retrain, and see how much worse the test score gets.

The two can disagree. Importance says what the model *used*. Ablation says what the forecast *loses* without it. If two features carry the same information, the model may use both, but removing one costs nothing because the other covers for it.

## Cell 41: importance plot

```python
model = xgb_models[f"{name} {target}"]
importance = pd.Series(model.feature_importances_, index=model.feature_names_in_).sort_values()
```
- `xgb_models` was filled in Cell 20, so nothing is retrained here.
- `feature_importances_` is XGBoost's gain per feature, already scaled to add up to 1. `feature_names_in_` gives the matching feature names. Putting them in a Series and sorting makes the bar chart run from least to most important.

```python
ax.barh(importance.index, importance.values, color=COLORS[name])
```
- `barh` draws horizontal bars, which keeps long feature names readable. Sorted ascending, the most important feature ends up at the top.

**What it shows:** `hour` and `vs_mean_1h` lead for code; `vs_yesterday` and `hour` lead for conv.

## Cell 42: ablation

```python
FEATURE_GROUPS = {
    "nothing (all features)": [],
    "calendar (hour, is_weekend)": ["hour", "is_weekend"],
    ...
}
```
- Each entry is a name and the list of columns to remove. Features are removed in **groups** of related ones (e.g. `vs_30min_ago` and `vs_1h_ago` both describe recent direction), otherwise the twin feature would cover for the one removed.
- The first entry removes nothing, so the table includes the full model as the reference.

```python
        for group, removed in FEATURE_GROUPS.items():
            X_kept = X.drop(columns=removed)
            model = train_xgb(X_kept.iloc[HORIZON:val_start], y_change.iloc[HORIZON:val_start],
                              X_kept.iloc[val_start:test_start], y_change.iloc[val_start:test_start])
            pred = last_test * np.exp(model.predict(X_kept.iloc[test_start:]))
            row[group] = smape(y_test, pred)
```
- For each group: drop those columns, retrain with the same split and early stopping as Cell 20, predict the test set, convert to tokens and score. That's 7 models per series, 28 in total. Trees train fast, so this takes seconds.

```python
ablation = pd.DataFrame(ablation_rows).set_index("series").T
ablation.index.name = "removed"
```
- The rows are built one per series. `.T` flips the table so each row is a removed group and each column a series, which is easier to read down.

## Cell 43: change compared with all features

```python
(ablation - ablation.loc["nothing (all features)"]).drop("nothing (all features)").round(1)
```
- Subtracts the full model's score from every row: pandas lines up the columns by series and subtracts row by row. Then it drops the "nothing" row, which would be all zeros.
- **Positive = the forecast is worse without that group**, so the group helps. Negative = removing it *improves* the score.

## Cell 44 (markdown): feature relevance takeaways

- **Code:** removing the calendar features costs 1.1–1.5 points, the biggest loss. The other groups cost at most 0.4 points each, because they all describe the recent level and cover for each other.
- **Conv:** removing "same time yesterday" *improves* the score by 2.5–2.9 points, to 6.7%, below last value. Yesterday is a Friday when predicting a Saturday. This was found on the test set, so it explains the failure but isn't a fair new model.
- **Requests 15 minutes ago** adds nothing.

---

## Cell 45 (markdown): "9. Does the result depend on where we split?"

Every score so far comes from one split. This section moves the cut to 60%, 70% and 80% of the week and retrains everything. The rubric asks for "varied train-test splits", and the appendix asks how your model holds up when the training data changes compared with the others.

## Cell 46: `score_split(df, target, train_frac, lstm_units)`

```python
    test_start = int(len(df) * train_frac)
    val_start = test_start - BUCKETS_PER_DAY
```
- New cut points for this split. They're **local variables**: inside the function they hide the notebook-wide `val_start` and `test_start` without changing them, so the rest of the notebook is unaffected.

```python
    X, y_change, last = make_features(df, target)
    X_train, y_train = X.iloc[HORIZON:val_start], y_change.iloc[HORIZON:val_start]
    ...
    linear_model = LinearRegression().fit(X_train[complete], y_train[complete])
    xgb_model = train_xgb(X_train, y_train, X_val, y_val)
```
- Exactly Cell 20's split and training, at the new cut points.

```python
    X_train_seq, y_train_seq, X_val_seq, y_val_seq, X_test_seq, scaler = make_lstm_data(df, target, val_start, test_start)
    lstm_model = train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq, lstm_units)
```
- Exactly Cell 36's LSTM, at the new cut points. This is why `make_lstm_data` takes the cut points as arguments. The scaler is refitted on the new (smaller) training rows, so nothing leaks.

```python
    return {
        "last value": smape(y_test, last_test),
        "Linear regression": ...,
        "XGBoost": ...,
        "LSTM": smape(y_test, lstm_pred),
    }
```
- One test sMAPE per model. The test set is everything after the cut, so a 60% split has a longer test period (about 2.8 days) than the 80% split (1.4 days).

## Cell 47: run all splits

```python
for train_frac in [0.6, 0.7, 0.8]:
    for name in WORKLOADS:
        ...
        for target in TARGETS:
            series = f"{name} {target}"
            row = {"series": series, "train %": int(train_frac * 100)}
            row.update(score_split(df, target, train_frac, int(lstm_results.loc[series, "units"])))
            split_rows.append(row)
```
- 3 splits × 4 series = 12 runs, each training linear regression, XGBoost and one LSTM. The LSTMs make this the slowest cell in the notebook (about 20 minutes on a laptop CPU).
- The LSTM reuses the size chosen for each series in Cell 36 (`lstm_results.loc[series, "units"]`) instead of searching sizes again, which would triple the time. `int(...)` turns NumPy's integer type into a plain Python int for Keras.
- `row.update(...)` adds the four scores the function returns to the row dictionary.

```python
split_results = pd.DataFrame(split_rows).set_index(["series", "train %"])
```
- Two columns together as the row label, so `split_results.loc["code context_tokens"]` gives that series' three splits, which the plot uses.
- At 80% the scores are identical to Cells 37 and the LSTM loop, which confirms the function does exactly what the main pipeline does.

## Cell 48: split plot

```python
styles = {"last value": "k--", "Linear regression": "C2-o", "XGBoost": "C0-o", "LSTM": "C3-o"}
```
- Matplotlib shorthand: `k--` is a black dashed line, and `C0-o` is the default colour number 0 with a solid line and circle markers. The baseline is dashed so the learned models stand out.

```python
        scores = split_results.loc[f"{name} {target}"]
        for method in methods:
            ax.plot(scores.index, scores[method], styles[method], label=method)
```
- For each series, one line per model, with the training share (60, 70, 80) on the x-axis and test sMAPE on the y-axis.

## Cell 49 (markdown): split robustness takeaways

- **Code:** XGBoost is the best model or within 0.5 points of it at every split, and its lead over last value grows with more training data.
- **The LSTM needs data:** worse than last value at 60%, matching XGBoost at 80%.
- **Linear regression breaks at 60% (33% error).** It can only use rows with a "same time yesterday" value, which leaves about two days, 91% of them weekend, so it over-predicts the weekdays by up to 3×.
- **Conv:** last value wins at every split.

---

## Quick reference: pandas and NumPy operations used throughout

| Operation | What it does | Example in this notebook |
|---|---|---|
| `df.set_index(col)` | Use a column as the row labels | `TIMESTAMP` becomes the index |
| `df.resample("5min")` | Group rows into time windows | Requests → 5-minute buckets |
| `s.shift(k)` | Move values down *k* rows (look *k* steps into the past) | `shift(3)` = value 15 minutes earlier |
| `s.rolling(12).mean()` | Average over a sliding window of the last 12 rows | Mean of the last known hour |
| `s.groupby(s.index.hour)` | Group by hour of day | Figure 3 |
| `df.iloc[a:b]` | Select rows by **position** | The train / validation / test split |
| `np.log` / `np.exp` | Natural log and its inverse | Change target and converting back to tokens |
| `pd.DataFrame(rows)` | Build a table from a list of row dictionaries | Summary stats and results tables |
| `df.notna().all(axis=1)` | True for rows with no missing value in any column | Rows linear regression can use |
| `df.drop(columns=[...])` | A copy of the table without those columns | The ablation in Cell 42 |
| `df.T` | Transpose (swap rows and columns) | Ablation table: one row per removed group |
| `df.set_index([a, b])` | Use two columns together as the row labels | Split table: series + train % |
