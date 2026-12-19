# Intelligent Multi-Agent System for Energy and Water Management

> **END-OF-STUDIES INTERNSHIP PROJECT**

## Demo

A preview of the platform dashboard, followed by a recording of the end-to-end multi-agent system across its key interfaces:

<p align="center">
  <img src="assets/dashboard.png" alt="dashboard" width="75%">
</p>

<p align="center"><a href="demo/demo.mp4"><b>▶ Watch the full demo video</b></a></p>

---

## 📌 Project Overview

Modern smart-meter infrastructures capture fine-grained consumption data at sub-minute intervals. However, conventional monitoring systems remain **passive visualizers**: they plot historical consumption but leave future demand planning, drift identification and operational guidance entirely to human manual analysis.

This project delivers an end-to-end **Intelligent Multi-Agent System (MAS)** that transforms raw utility data into autonomous, actionable intelligence for commercial and institutional facilities:

1. **Predictive Modeling**: 24h-ahead horizon forecasting for electricity (kWh) and water (litres) using state-of-the-art Deep Learning and Gradient Boosted Trees.
2. **Unsupervised Anomaly Detection**: Deep LSTM Autoencoders coupled with dual-signal thresholding to catch equipment faults and pipe leaks without requiring pre-labeled training anomalies.
3. **Explainable AI (XAI)**: Reconstructed baseline attribution translated by Large Language Models into plain-language diagnostic explanations of abnormal consumption.
4. **Autonomous Multi-Agent Orchestration**: A deterministic state-graph architecture built with LangGraph coordinating specialized deterministic and generative agents over a unified shared state.
5. **Interactive Full-Stack Platform**: Responsive React/TypeScript dashboard, automated PDF reporting engine and an interactive natural-language assistant that answers questions using live meter data.

---

## 🏛 System Architecture

The platform is designed as a **6-Layer Modular Monolith**, ensuring strict decoupling between numerical inference pipelines, generative agents and persistence services.

<p align="center">
  <img src="assets/architecture.png" alt="System architecture" width="75%">
</p>

### Architectural Layers

- **Frontend Layer**: Built with React 18, TypeScript, Tailwind CSS and Vite. Features interactive time-series charts, tariff tier tracking, anomaly charts and an AI chat assistant.
- **API Routing Layer**: FastAPI asynchronous server providing REST endpoints, session routing, request validation and OpenAPI documentation.
- **Multi-Agent Layer (LangGraph)**: Orchestrates tasks as an acyclic state graph. Coordinates six specialized agents via a unified `SharedState` schema.
- **Service Layer**: Decouples business logic from external dependencies (`DataService` for queries and cache, `LLMService` for Claude API token management and `WeatherService` for meteorological data).
- **Persistence Layer**: Relational database (MySQL) for durable entities (readings, user configurations, generated reports) and in-memory cache (Redis) for workflow checkpointing and sub-second analytical retrieval.
- **Integration Layer**: Ingests telemetry streams and utility tariff rate tables.

---

## 🤖 Multi-Agent Orchestration

Rather than relying on a costly and non-deterministic single LLM orchestrator, execution is coordinated by a **deterministic intent-based router** implemented with **LangGraph**.

| Agent | Processing Type | Core Responsibility |
|---|---|---|
| **Data Agent** | Deterministic | Retrieves meter data from MySQL and preprocesses it. |
| **Forecasting Agent** | Deterministic (ML/DL) | Generates 24-hour day-ahead predictions using the selected production model. |
| **Anomaly Agent** | Deterministic (LSTM Autoencoder) | Computes reconstruction loss over 24h sliding sequences via LSTM Autoencoder. |
| **Recommendation Agent** | Generative LLM | Gives energy- and water-saving tips based on consumption, forecasts and anomalies. |
| **Report Agent** | Generative LLM | Generates consumption reports automatically every week or on demand, with PDF export. |
| **Chat Agent** | Generative LLM | Chat assistant that answers questions about consumption using available data. |

> **Cost & Latency Optimization**: Deterministic agents handle all numerical and data-retrieval steps with 0 token overhead. LLM agents operate with isolated, task-specific system prompts (~450–990 tokens), preventing prompt bloat and keeping per-call inference costs below $0.01.

### Walkthrough Highlights

- **Unified Monitoring Dashboard**: Live telemetry tracking for energy (kWh) and water (L/h), utility tariff tier calculations and 7-day consumption history.
- **24-Hour Day-Ahead Forecasting**: Real-time evaluation of predicted demand curves against incoming smart-meter streams, enabling proactive load balancing.
- **Unsupervised Anomaly Detection & XAI**: Visual error-margin tracking from the LSTM Autoencoder, paired with AI-generated explanations of the likely cause of each anomaly.
- **Interactive AI Assistant**: Chat assistant that answers consumption questions, estimates costs and suggests ways to save.

---

## 🗂 Datasets

| | ⚡ Energy | 💧 Water |
|---|---|---|
| **Source** | Enterprise MySQL database (Voltix smart meter) | Building Data Genome 2 (BDG2), office building |
| **Period / volume** | Oct 2024 – Aug 2026, ~16,300 hourly values | Jan 2016 – Dec 2017, 17,544 hourly values |
| **Nature** | Weather-driven: ~0.5 kWh baseload with weekday working-hour peaks, highest in summer (cooling) | Occupancy-driven and zero-inflated (~59% of hours at zero) |

> The platform works with two smart meters: **Voltix** for electricity and **Droppy** for water. Energy data comes from a Voltix meter. Droppy is still in testing and does not yet have enough history to train models, so the public BDG2 dataset is used for water. Its occupancy-driven pattern matches the enterprise's own water use.

---

## 📈 Forecasting Pipeline (Energy & Water)

Both utilities share one pipeline. The only difference is that **energy additionally uses weather features**.

**1. ETL:** clean the raw data into a continuous hourly series with no missing or negative values.

- *Energy:* cap implausible spikes with season-specific percentiles, aggregate to hourly kWh (poorly covered hours are marked missing, **never zero**), impute by gap length (linear interpolation for gaps < 3 h, same hour/season/day-type historical mean for medium gaps, global seasonal average for gaps > 24 h), then remove remaining outliers with a rolling one-week z-score.

  <p align="center">
    <img src="assets/Hourly_energy_consumption.png" alt="Energy Hourly energy consumption" width="70%"><br>
    <em>Energy: hourly consumption profile (Oct 2024 – Aug 2026), with higher peaks in summer due to cooling demand</em>
  </p>

- *Water:* sort and deduplicate; zero runs of **96 h or more** are treated as meter failures and imputed, while shorter zero runs are kept (an office legitimately uses no water off-hours).

  <p align="center">
    <img src="assets/Water_hourly_consumption.png" alt="Water hourly consumption profile" width="70%"><br>
    <em>Water: hourly consumption profile (BDG2 office building), with near-zero nights and weekends</em>
  </p>

**2. Feature engineering:** calendar and cyclic time encodings, working-hour / weekend / holiday flags, lags (up to one week) and rolling statistics. *Energy only:* weather features (temperature, humidity, solar radiation, degree-days, from both observed readings and 24-hour-ahead forecasts).

**3. Feature selection:** some features are redundant and others add noise, so only the features that help are kept, using the training portion only.

**4. Training & evaluation:** Random Forest, XGBoost, LightGBM and CatBoost, plus 2-layer bidirectional **BiGRU** and **BiLSTM** on a lookback window. All splits are chronological and never shuffled. Energy uses 5-fold seasonal walk-forward for the tree models and a chronological 80/20 holdout for the deep models. Water uses a single train/validation/test split, since its data has no seasons.

*Evaluation metrics:*

- **Energy:** R², MAE, CV-RMSE and sMAPE. CV-RMSE is used instead of RMSE because it is a percentage of the mean, so it can be read without knowing the scale of the data. sMAPE is used instead of MAPE because it stays more stable when values are close to zero.
- **Water:** R², MAE, MASE and RMSSE. The water series is zero-inflated (59% zero hours), so percentage metrics such as MAPE diverge. MASE and RMSSE are scale-independent and are measured against a seasonal-naïve baseline (m=168).

**5. Forecasting:** the best model per utility produces 24-hour day-ahead predictions.

---

## 🎛 Deep Learning Hyperparameter Tuning

For energy, BiGRU and BiLSTM share an identical core configuration; for water they differ only in hidden units and dropout. The lookback window is fixed from the autocorrelation analysis (168 h energy, 24 h water) and the loss function is chosen for robustness (Huber for energy), so neither is tuned. The remaining hyperparameters are tuned manually through iterative experiments until training and validation losses converge closely without divergence, with early stopping on validation loss.

| Hyperparameter | ⚡ Energy BiGRU | ⚡ Energy BiLSTM | 💧 Water BiGRU | 💧 Water BiLSTM |
|---|---|---|---|---|
| Recurrent layers | 2 bidirectional | 2 bidirectional | 2 bidirectional | 2 bidirectional |
| Hidden units | 64 | 64 | 96 | 64 |
| Lookback window | 168 h (1 week) | 168 h (1 week) | 24 h | 24 h |
| Dropout | not reported | not reported | 0.1 | 0.15 |
| Batch size | 48 | 48 | 64 | 64 |
| Learning rate | 1e-4 with cosine decay | 1e-4 with cosine decay | 4e-4 | 4e-4 |


## 🏆 Forecasting Model Performance

### ⚡ Energy

| Model | R² | CV-RMSE | MAE (kWh) | sMAPE |
|---|---|---|---|---|
| **BiGRU** 🏆 | **0.900** | **12.09%** | **0.044** | **6.00%** |
| BiLSTM | 0.893 | 12.51% | 0.046 | 6.19% |
| Random Forest | 0.811 | 15.89% | 0.058 | 7.17% |
| XGBoost | 0.795 | 16.46% | 0.060 | 7.46% |
| LightGBM | 0.793 | 16.67% | 0.063 | 7.87% |
| CatBoost | 0.791 | 16.75% | 0.063 | 7.90% |

> BiGRU outperforms the tree ensembles by processing the full 168-hour lookback window as a continuous sequence, capturing sharp occupancy transitions and peak cooling loads.

<p align="center">
  <img src="assets/energy_bigru_loss_curves.png" alt="Energy BiGRU training and validation loss curves" width="60%"><br>
  <em>Energy BiGRU training and validation loss curves: the two track closely across all epochs with no divergence, indicating stable convergence without overfitting</em>
</p>


<p align="center">
  <img src="assets/energy_forecast_bigru.png" alt="Energy BiGRU forecast" width="75%"><br>
  <em>Energy BiGRU 24-hour-ahead forecast (blue, with 90% interval) vs. actual load (black); the shaded block on the right is the genuine day-ahead forecast</em>
</p>

### 💧 Water

| Model | R² | MAE (L/h) | MASE | RMSSE |
|---|---|---|---|---|
| **CatBoost** 🏆 | **0.859** | 27.151 | 0.483 | **0.451** |
| LightGBM | 0.858 | 27.284 | 0.486 | 0.453 |
| Random Forest | 0.858 | 26.698 | 0.475 | 0.453 |
| XGBoost | 0.855 | **25.659** | **0.457** | 0.458 |
| BiLSTM | 0.847 | 27.920 | 0.497 | 0.472 |
| BiGRU | 0.846 | 28.377 | 0.505 | 0.474 |

> All six models fall in a narrow band (R² 0.846 – 0.859). No single model leads every metric, so **RMSSE** was prioritized for the final choice: its squared-error formulation penalizes large hourly errors more strongly. CatBoost's MASE (0.483) and RMSSE (0.451) sit well below 1.0, beating the seasonal-naïve benchmark by over 50%.

<p align="center">
  <img src="assets/water_forecast_catboost.png" alt="Water CatBoost forecast" width="75%"><br>
  <em>Water CatBoost 24-hour-ahead forecast vs. actual use: it reproduces the on/off occupancy pattern and predicts near-zero weekends</em>
</p>

---

## 🚨 Unsupervised Anomaly Detection

Two types of anomalies are detected: **point anomalies** (sudden spikes or dips) and **collective anomalies** (sustained drifts such as leaks or stuck equipment).

**Architecture:** LSTM Encoder-Decoder `(batch, 24, 1)` with an empirical latent bottleneck of dimension 12 selected via dimensionality sweep (evaluating dims 2 through 16):

```text
Encoder: LSTM(1 → 32) → LSTM(32 → 12)
Decoder: Repeat(24) → LSTM(12 → 32) → Linear(32 → 1)
```

**Training Protocol:** Trained strictly on sanitized normal baseline sequences using Adam optimizer, Cosine Annealing learning rate schedule and early stopping.

**Dual-Signal Calibration:**

- Point threshold: `τ_point = μ_err + k_point · σ_err`
- Smoothed threshold: `τ_smooth = μ_smooth + k_smooth · σ_smooth`
- **Energy:** adaptive rolling 168-hour window calibration (`k_point = 3.5`, `k_smooth = 6.0`) to track evolving seasonal baselines.
- **Water:** fixed out-of-sample baseline calibration (`k_point = 3.0`, `k_smooth = 7.5`) on stable occupancy patterns.

**Choosing k:** the hourly error catches point anomalies and the 4-hour smoothed error catches collective ones. The smoothed k is higher so that only persistent deviations trigger it. A higher k gives fewer, more significant alerts; a lower k is more sensitive but produces more false positives. Both were tuned per utility on the validation set.

---

## 📊 Anomaly Detection Pipeline

### Step 1: Two-path ETL

Two ETL paths are built from the same hourly series (insufficient-coverage hours are marked missing, never zero):

- **Clean path (training):** spikes and outliers are removed, missing values imputed and the result smoothed, so it represents normal consumption. The autoencoder learns from this series only.
- **Raw path (detection):** only coverage gaps are filled, so noise and genuine anomalies (leaks, spikes) are preserved and the model is evaluated on realistic, uncleaned data. For water, zero-consumption hours (59%) are kept as valid measurements, not missing data.

### Step 2: Training

The final 15% of each series is kept as the test set; the remaining 85% is split 70% training / 15% validation. The validation set drives early stopping, latent-dimension selection and threshold calibration. Both utilities use the same architecture (LSTM 1→32→12 encoder, 12-dimensional bottleneck, MSE reconstruction loss). On 24 h windows of the clean path, the autoencoder learns to reconstruct normal consumption.

| Setting | ⚡ Energy | 💧 Water |
|---|---|---|
| Optimizer | Adam | Adam |
| Initial learning rate | 2e-3 | 1e-3 |
| Weight decay | 1e-4 | 1e-4 |
| Batch size | 32 | 128 |
| Max epochs | 200 | 250 |
| LR schedule | Cosine annealing with warmup | Cosine annealing |
| Gradient clipping | max norm 1.0 | max norm 1.0 |
| Early stopping | Validation loss | Validation loss, patience 15 |
| Seed | 42 | 42 |

The latent dimension is 12, chosen by a sweep from 2 to 16.

Both autoencoders converge to a stable plateau with a small train/validation gap.

**⚡ Energy:** early stopping selected epoch **96** (validation MSE 0.0180).

<p align="center">
  <img src="assets/energy_ae_training.png" alt="Energy autoencoder training" width="50%"><br>
  <em>Energy autoencoder training</em>
</p>

**💧 Water:** early stopping selected epoch **241** (validation MSE 0.0745).

<p align="center">
  <img src="assets/water_ae_training.png" alt="Water autoencoder training" width="50%"><br>
  <em>Water autoencoder training</em>
</p>

### Step 3: Reconstruction results

**⚡ Energy**

| Set | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Training | 0.9818 | 0.0183 kWh | 0.0291 kWh | 2.67% |
| Validation | 0.9791 | 0.0188 kWh | 0.0277 kWh | 2.90% |

**💧 Water**

| Set | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Training | 0.9378 | 19.73 L/h | 33.28 L/h | 28.66% |
| Validation | 0.9210 | 22.79 L/h | 40.56 L/h | 28.85% |

Both autoencoders reconstruct normal consumption closely, with a small train/validation gap, so they generalize well rather than memorize.

### Step 4: Detection results

The trained autoencoder is applied to the raw path. An hour is flagged when either the hourly error (point signal) or its 4-hour rolling mean (smoothed signal) exceeds its threshold, and consecutive flagged hours form one event.

**⚡ Energy:** 5 events and 62 anomalous hours with the adaptive threshold. The strongest, 13–14 July (22 h), is a sustained deviation during non-operational hours.

<p align="center">
  <img src="assets/energy_anomaly_detection.png" alt="Energy anomaly detection" width="75%"><br>
  <em>Energy: hourly error vs. adaptive point threshold (top) and 4-hour smoothed error vs. adaptive threshold (bottom)</em>
</p>

**💧 Water:** 6 events and 96 anomalous hours with the fixed threshold. A few isolated spikes appear in late October and one long sustained event, 13–15 December (62 h), stands out.

<p align="center">
  <img src="assets/water_anomaly_detection.png" alt="Water anomaly detection" width="75%"><br>
  <em>Water: error vs. fixed point threshold (top) and smoothed error vs. fixed threshold (bottom)</em>
</p>

---

## 🔍 Explainable AI in Operation

Rather than surfacing opaque alert banners, the system translates mathematical autoencoder residuals into contextual operational diagnoses. For each event, the hour with the highest error is compared with the autoencoder's expected value and a plain-language explanation states what happened, how far it deviates from normal and its likely cause:

> **Example Diagnostic:** "On July 13th at 14:00, active energy draw spiked to 1.85 kWh, exceeding the model's reconstructed expected baseline of 0.92 kWh (Delta = +101%, error margin 3.76× above threshold). The sustained 22-hour duration during non-operational hours suggests an unmanaged HVAC chiller override or baseload control failure."

---

## ⏱ System Latency & Quality Metrics

All metrics experimentally measured on the fully deployed containerized stack:

| Request Category | Target SLA | Measured Latency | Operational Status |
|---|---|---|---|
| API Health Ping | < 1.0 s | 0.001 s – 0.020 s | ✅ Met |
| Cached Analytics Lookup | < 1.0 s | 0.008 s – 0.640 s | ✅ Met |
| Cold-Start ML Inference | < 5.0 s | 0.820 s – 4.440 s | ✅ Met |
| LLM Generative Response | < 4.0 s | 2.820 s – 5.100 s | ⚠ Context-assembly bound |
| Dashboard Initial Render (Cached) | < 2.0 s | 0.820 s | ✅ Met |

---

## 🚀 Deployment & Quick Start

The entire multi-tier environment (Frontend, FastAPI Backend, MySQL 8.0, Redis 7.0 and Adminer) is provisioned via Docker Compose with health checks and network isolation.

**1. Clone & Environment Setup**

```bash
git clone <repository_url>
cd project

# Copy environment template
cp .env.example .env
```

Configure your secrets inside `.env`:

```env
MYSQL_ROOT_PASSWORD=your_secure_root_password
MYSQL_PASSWORD=your_secure_db_password
REDIS_PASSWORD=your_secure_redis_password
ANTHROPIC_API_KEY=your_claude_api_key
VITE_API_URL=http://localhost:8000
```

**2. Launch the Stack**

```bash
# Build and run containers in detached mode
docker-compose up -d

# Follow backend startup logs
docker-compose logs -f backend
```

**3. Service Endpoints**

| Component | Endpoint | Description |
|---|---|---|
| Web Dashboard | http://localhost:3000 | Interactive React Application |
| REST API Documentation | http://localhost:8000/docs | Swagger / OpenAPI UI |
| Redis Cache UI | http://localhost:8001 | RedisInsight Dashboard |
| Database Administration | http://localhost:8080 | Adminer (Optional profile: `--profile tools`) |

---

## 🔒 Security & Best Practices

- **Loopback Binding:** every service port is bound strictly to `127.0.0.1`, preventing inadvertent external exposure.
- **Zero Credential Hardcoding:** complete separation of secrets via environment variables mounted read-only at runtime.
- **Deterministic Isolation:** strict architectural barrier ensuring user SQL databases cannot be directly accessed by generative LLM components.
| Loss | Huber (δ = 0.5) | Huber (δ = 0.5) | MSE | MSE |

---
