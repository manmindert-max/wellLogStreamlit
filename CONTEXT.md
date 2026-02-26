# WellLogsAIStreamlit — Project Context (Source of Truth)

Last updated: 2026-02-26

This file is the shared context for implementing the system described in `c:\Users\OVE\Downloads\full_conversation_transcript.docx`.
When requirements or architecture questions come up, update this file first, then implement.

## 1) Goal
Build a Streamlit app + Python/PyTorch codebase that uses **well logs** (plus optional spatial + completion metadata) to improve **multi-stream production forecasting** and **economics** versus traditional **Arps decline fitting**.

Primary outputs:
- Forecasts for **oil / gas / water** rates over time (e.g., monthly over 120 months)
- Derived **EUR** and **NPV**
- Uncertainty (e.g., **P10/P50/P90**) and calibration reporting
- A reproducible **benchmark study** against traditional Arps fitting
- Paper-ready figures/experiments (and later, a manuscript/slides/deck)

## 2) Scope (v1 vs v2)

### v1 (must-have)
- Synthetic dataset generator for demos and tests (logs + well coords + true decline params + noisy production)
- Baseline model: logs → decline parameters (qi, Di, b) per stream → Arps layer → rates
- Traditional baseline: fit Arps to observed production (per well/stream)
- Metrics + plots: RMSE/MAE on rates, EUR error, NPV error; forecast overlays; uncertainty fan chart (if enabled)
- Streamlit app that runs end-to-end on synthetic data (upload optional)

### v2 (should-have)
- Direct logs → production sequence model (hybrid or pure sequence prediction)
- Spatial modeling across wells (simple neighbor aggregation or PyTorch Geometric GNN)
- Uncertainty: Monte Carlo (MC dropout / parameter sampling), calibration (coverage vs nominal)
- Real data ingestion: LAS/CSV, depth alignment, curve QC, normalization, missingness handling

### Out of scope (for now)
- Field-scale full-physics reservoir simulation coupling
- Automated completion optimization
- Production operations workflows (workovers, downtime attribution)

## 3) Key definitions
- **Well logs**: depth-indexed curves (e.g., GR, RHOB, NPHI, DT, Resistivity).
- **Arps decline**: q(t) parameterized by initial rate qi, nominal decline Di, exponent b.
- **Multi-stream**: oil, gas, and water modeled jointly (shared encoder; per-stream heads).
- **Arps layer**: deterministic module that converts (qi, Di, b) into a rate-time sequence.
- **Benchmark**: AI forecast vs Arps-fit forecast on held-out future production.

## 4) Data contracts (proposed)

### 4.1 Well log input (per well)
Minimum fields:
- `well_id` (string)
- `depth_md` (1D array, increasing)
- `curves` (dict of 1D arrays aligned to `depth_md`)
  - recommended curve set: `GR`, `RT` (or `ILD`), `RHOB`, `NPHI`, `DT`
Optional:
- `x`, `y` (coordinates; float)
- completion/ops features (later): lateral length, stages, proppant, fluid, choke, etc.

### 4.2 Production target (per well)
Rate sequences on a fixed time grid (e.g., monthly):
- `t` (0..T-1)
- `q_oil[t]`, `q_gas[t]`, `q_water[t]`
Optional:
- masks for missing months / shut-ins

### 4.3 Decline parameter targets (if supervised on params)
Per stream:
- `qi_stream`, `Di_stream`, `b_stream`

## 5) Modeling approach (reference architecture)

### 5.1 Encoder (logs → embedding)
- 1D CNN over depth-sampled curves (multi-channel)
- Input preparation: resample to fixed depth grid; standardize per-curve; impute or mask missing

### 5.2 Spatial module (optional)
v1: simple neighbor aggregation using distance-weighted mean over nearby wells
v2: PyTorch Geometric graph with radius/kNN edges and message passing

### 5.3 Heads (multi-stream)
Two supported modes:
1) **Param mode**: predict (qi, Di, b) per stream + Arps layer generates rates
2) **Sequence mode** (v2): predict monthly rates directly (optionally regularized toward decline shape)

### 5.4 Uncertainty (v2)
- MC dropout at inference for predictive distributions
- Report P10/P50/P90, and calibration coverage vs nominal

## 6) Benchmark study (must implement in v1)

### 6.1 Experimental setup
- Split by wells (and optionally by spatial blocks)
- Train AI on a training set; evaluate on held-out wells and/or held-out future months

### 6.2 Traditional baseline
- Fit Arps per well per stream on an “history” window (first N months)
- Forecast next M months; compute EUR/NPV

### 6.3 Evaluation metrics
Core:
- Rate forecast: RMSE / MAE (per stream, aggregated)
- EUR error: |EUR_pred − EUR_true| and % error
- NPV error: |NPV_pred − NPV_true|
Uncertainty (if enabled):
- Coverage for P10/P50/P90 bands

## 7) Streamlit app (v1 requirements)
Tabs (minimum):
1) **Demo / Synthetic**: generate dataset, train model, show plots + metrics
2) **Benchmark**: run Arps baseline vs AI on the same split, show comparison plots/tables
3) **Economics**: input price/cost/discount assumptions; show NPV scatter and fan chart

UX constraints:
- All runs should be reproducible via a random seed
- “Run” buttons should log config + runtime + device (CPU/GPU)
- Ability to download figures and a results CSV

## 8) Repository layout (proposed)
This is the target structure to implement:
- `app/streamlit_app.py`
- `welllogsai/`
  - `data/` (synthetic generator, loaders, transforms)
  - `models/` (cnn encoder, optional gnn, multi-stream heads)
  - `physics/arps.py` (arps functions + torch layer)
  - `economics/npv.py`
  - `benchmarks/arps_fit.py`
  - `viz/` (matplotlib helpers)
- `scripts/` (train, eval, make_figures)
- `configs/` (YAML or JSON configs)
- `results/` (gitignored outputs)

## 9) Step-by-step implementation plan
Implement in this order (each step should leave the repo runnable):
1) Create package skeleton + `requirements.txt`
2) Implement synthetic dataset generator + simple dataloader
3) Implement Arps functions + torch Arps layer + unit tests
4) Implement baseline Arps fitting benchmark (scipy optimize) + metrics
5) Implement v1 CNN model (param mode) + training loop + evaluation
6) Add Streamlit app “Demo/Synthetic” tab with training + plots
7) Add Streamlit benchmark tab (AI vs Arps) + downloadable artifacts
8) Add economics module + Streamlit economics tab
9) (v2) Add uncertainty (MC dropout) + calibration report
10) (v2) Add spatial aggregation (simple → PyG GNN) + ablations
11) Add figure scripts for paper-ready plots + experiment runner

## 10) Acceptance criteria (v1)
- `streamlit run app/streamlit_app.py` works on a fresh environment and produces:
  - Synthetic data generation
  - Model training and inference
  - AI vs Arps baseline comparison
  - Plots + metrics + downloadable CSV
- Benchmark code can be run headlessly via a script (no UI)
- Results are reproducible with a fixed seed

## 11) Open questions (fill in before real-data ingestion)
- Target basins/play and typical curve set(s)?
- Time grid: monthly only, or daily support?
- Economics: default assumptions (prices, opex, capex, discount) and units?
- Input formats for real data: LAS + production CSV schema + completion features?

## 12) Change log
- 2026-02-26: Initial context captured from transcript.

