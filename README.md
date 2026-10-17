# Forecasting LLM Inference Demand for GPU Capacity Planning

This project forecasts how many tokens a large language model (LLM) service will need to process in the near future, using real request traces from Microsoft Azure. The goal is to give a GPU autoscaler enough warning to add or remove capacity *before* demand changes, instead of reacting after users are already waiting.

This README defines the forecasting problem: what is being predicted, how far ahead, at what level of detail, and how success is measured. Later sections (pipeline, models, results) are added as the project progresses.

---

## 1. Background: why LLM demand is worth forecasting

### What happens when someone uses an LLM

Every time a user sends a prompt to a service like a coding assistant or a chatbot, the request goes through **inference**: the trained model runs on a GPU to produce a response. Inference happens in two phases:

| Phase | What it does | What it costs |
|---|---|---|
| **Prefill** | The model reads the whole prompt at once. | A short, compute-heavy burst. Cost grows with the length of the input. |
| **Decode** | The model generates the response one token at a time. | A longer phase that ties up GPU memory. Cost grows with the length of the output. |

A **token** is the unit LLMs read and write: roughly a word or part of a word. A single request with a very long prompt can cost more GPU work than dozens of short ones, so this project measures demand in tokens rather than in number of requests.

The trace data splits tokens into two kinds, which map onto the two phases above:

- **Context tokens** (input tokens): the prompt plus any history sent with it. These drive prefill.
- **Generated tokens** (output tokens): the model's response. These drive decode.

### The capacity problem

GPUs are expensive, and a provider has to decide how many to keep running at any moment:

- **Too few GPUs (under-provisioning):** requests queue up, responses slow down, and the service may break its **SLA** (service-level agreement: the latency or availability it promised customers).
- **Too many GPUs (over-provisioning):** the provider pays for hardware sitting idle.

An **autoscaler** is the system that adds or removes servers automatically. The simplest kind is **reactive**: it waits until load rises, then scales up. The catch is that a new GPU server is not ready instantly. It has to start, load model weights (often tens of gigabytes) into memory, and warm up, which can take minutes. During that gap, users feel the slowdown.

A **forecast** closes that gap. If the autoscaler knows demand will rise 15 minutes from now, it can start new capacity now so it is ready when the load arrives.

---

## 2. The data

The project uses the public **Azure LLM inference trace** released by Microsoft, which records anonymized production requests to Azure-hosted LLM services in May 2024.

| Dataset | Workload | Period | Requests |
|---|---|---|---|
| `AzureLLMInferenceTrace_code_1week.csv` | Code completion (coding assistant) | May 10 to 16, 2024 | ~16.8 million |
| `AzureLLMInferenceTrace_conv_1week.csv` | Conversation (chatbot) | May 12 to 18, 2024 | ~27.3 million |

Each row is one request with three fields:

- `TIMESTAMP`: when the request arrived (UTC)
- `ContextTokens`: number of input tokens
- `GeneratedTokens`: number of output tokens

The two workloads behave differently. Code completion tends to send long prompts (surrounding code) and get short answers; conversation tends to produce longer answers. That difference is one reason they are modeled separately.

---

## 3. The forecasting problem

### 3.1 It's a time series problem

A **time series** is a sequence of measurements taken at regular time intervals, such as tokens processed every 5 minutes. **Forecasting** means predicting future values of the series from its past values.

The raw data is not a time series yet: it is a list of individual requests arriving at irregular moments. The first step is **aggregation**: grouping requests into fixed time windows (called **buckets**) and summing the tokens in each window.

### 3.2 What is predicted (the target)

The **target** is the value the model learns to predict. This project has four target series:

| Workload | Target | Drives |
|---|---|---|
| Code | Context tokens per bucket | Prefill compute |
| Code | Generated tokens per bucket | Decode compute and memory |
| Conversation | Context tokens per bucket | Prefill compute |
| Conversation | Generated tokens per bucket | Decode compute and memory |

**Why separate targets instead of one "total tokens" number?** Context and generated tokens stress the GPU in different ways (see the prefill/decode table above), so a capacity planner needs to know both. Keeping the workloads separate also matters because coding and chat traffic follow different daily patterns.

### 3.3 Granularity: 5-minute buckets

**Granularity** is the size of each time bucket. This project uses **5 minutes**.

- At 1 minute, the series is very noisy: random bursts dominate, and they are mostly unpredictable.
- At 1 hour, the series is smooth but too coarse: a spike that lasts 20 minutes disappears into the average.
- 5 minutes keeps the daily rhythm of traffic visible while smoothing out second-by-second noise, and it matches the time scale an autoscaler acts on.

### 3.4 Horizon: 15 minutes ahead

The **forecast horizon** is how far into the future the model predicts. This project predicts **15 minutes (3 buckets) ahead**.

The horizon is chosen from the business need, not from what is easiest to predict:

- It must be at least as long as it takes to bring a new GPU server online. A forecast for 1 minute ahead is accurate but useless if scaling takes 10 minutes.
- Longer horizons give more warning but are less accurate. 15 minutes is a starting point; the project also reports how accuracy drops at longer horizons.

The horizon also sets the most important rule in the whole project, covered next.

### 3.5 The no-peeking rule (avoiding data leakage)

**Data leakage** happens when a model is trained using information it would not actually have when making a real prediction. It produces excellent scores in testing and poor results in production.

In forecasting, the rule is simple: **to predict the value at time *t*, the model may only use data from time *t* minus the horizon or earlier.** For a 15-minute horizon, a prediction for 12:15 may only use data up to 12:00.

Two consequences shape the project:

- Every input feature built from past values (for example, "tokens in the previous bucket") is shifted back by at least the horizon.
- Training, validation and test data are split **by time**, never shuffled at random. The model is always tested on a period that comes after everything it learned from, just as it would be in real use.

---

## 4. The objective

### 4.1 What the model produces

For each bucket, the model produces two forecasts:

- **A point forecast**: a single best estimate of demand, for example "about 2.1 million context tokens between 12:15 and 12:20."
- **A P90 forecast**: a level that actual demand should stay under 90% of the time.

**Why P90?** A point forecast aims for the middle of the likely outcomes, so roughly half the time actual demand comes in above it. Provisioning to the point forecast would mean being under-provisioned about half the time. The **P90** (90th percentile, also called the 0.9 **quantile**) adds a safety margin sized to how uncertain the forecast is. Capacity planning cares about this upper level more than the average. The percentile is a dial: higher means fewer overload events but more idle GPUs.

### 4.2 How success is measured

Model accuracy:

| Metric | What it measures | Why it is used |
|---|---|---|
| **MAE** (mean absolute error) | The average size of the miss, in tokens | Easy to interpret: "on average, off by X tokens per bucket" |
| **sMAPE** (symmetric mean absolute percentage error) | The average miss as a percentage | Lets the code and conversation workloads be compared despite different scales. Regular MAPE breaks when a bucket has zero traffic. |
| **Pinball loss** | How good the P90 forecast is | The standard score for quantile forecasts. It penalizes under-prediction more than over-prediction, matching the 90% target. |
| **Coverage** | The share of buckets where actual demand stayed below the P90 forecast | Checks that the P90 forecast really is exceeded only about 10% of the time |

Baselines: every model must beat simple rules that need no machine learning:

- **Last value**: predict that the next bucket will equal the most recent known bucket.
- **Moving average**: predict the average of the last hour.
- **Same time yesterday**: predict the value from 24 hours earlier.

If a model cannot beat these, it adds no value. Comparing against baselines is what makes the accuracy numbers meaningful.

Business impact: the final measure turns forecasts into GPU counts with a simulated autoscaler (Step 7 of the plan). It compares three policies:

1. **Reactive**: scale to the last observed demand
2. **Forecast-driven**: scale to the point forecast
3. **Forecast-driven with a safety margin**: scale to the P90 forecast

Each policy is scored on **GPU-minutes used** (cost) and **the share of time demand exceeded capacity** (SLA risk). The objective of the project is a forecast-driven policy that lowers cost compared with reactive scaling while keeping overload time low.

---

## 5. Scope and limitations

- **One week per workload.** The data covers about seven days each, so the model can learn the daily cycle but not weekly patterns (for example, weekdays vs weekends). Any weekly effect is out of scope.
- **Unseen days in testing.** Because the test period is the end of the week, it includes days of the week the model never trained on. Features such as "day of week" are therefore not used.
- **Assumed GPU throughput.** The autoscaler simulation needs an assumption about how many tokens one GPU handles per minute. This is a stated, adjustable parameter, not a measured value from Azure.
- **Starting choices.** The 5-minute granularity and 15-minute horizon are starting points chosen for the reasons above. The project reports results at other horizons to show the trade-off.

---

## 6. Project status

- [x] Load traces from S3 and explore the data
- [x] Define the forecasting problem (this document)
- [ ] Data layer: Parquet cache, data checks, DVC versioning
- [ ] Leak-free features and evaluation harness with baselines
- [ ] Models: XGBoost (point and P90), LightGBM, classical seasonal model
- [ ] Experiment tracking with MLflow
- [ ] Autoscaler simulation
- [ ] Pipeline refactor and orchestration