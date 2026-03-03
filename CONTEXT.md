# WellLogsAIStreamlit - Project Context (Source of Truth)

Last updated: 2026-03-02

This file is the shared context for the WellLogsAIStreamlit repo. When requirements or architecture questions come up,
update this file first, then implement.

Note on prior conversations/transcripts:
- Some earlier write-ups describe a LightGBM/Optuna pipeline with files like `dataset_schema.py` / `train_pipeline.py`.
  That is NOT what is implemented in this repo today.
- This repo currently implements a PyTorch 1D CNN that predicts Arps parameters (qi, Di, b) from depth-sampled logs,
  plus Arps baselines, a hybrid "AI prior + Arps fit" mode, economics, and a Streamlit app.

## 1) Goal
Build a Streamlit app + Python/PyTorch codebase that uses well logs (plus optional spatial + completion metadata later)
to improve multi-stream production forecasting and economics versus traditional Arps decline fitting.

Primary outputs:
- Forecasts for oil / gas / water rates over time (monthly over ~120 months)
- Derived EUR and NPV
- Uncertainty (P10/P50/P90) and basic calibration reporting
- A reproducible benchmark study against traditional Arps fitting

## 2) Well Logs Primer (Oil and Gas)
What are well logs?
- A well log is a continuous depth-indexed record of measurements made in a borehole.
- Logs can be acquired while drilling (LWD/MWD) or after drilling via wireline (tools on a cable).
- Log curves are interpreted together (not in isolation) to infer lithology, porosity, fluids, and rock quality.

Common logs (examples of how they are used):
- Gamma Ray (GR): natural radioactivity; high GR typically indicates shale; low GR suggests cleaner sands/carbonates.
  Example: a low-GR interval that thickens across wells can indicate a laterally continuous reservoir body.
- Resistivity (RT/ILD): electrical resistivity; hydrocarbon-bearing zones tend to read higher resistivity than brine.
  Example: low GR + high resistivity is a classic hydrocarbon indicator (confirm with porosity logs).
- Density (RHOB) + Neutron Porosity (NPHI): used together for porosity and gas effects.
  Example: a density-neutron "crossover" can indicate gas (tool and lithology dependent).
- Sonic (DT): acoustic travel time; correlates with porosity and is used for geomechanics and seismic-to-well ties.
- SP: spontaneous potential; helps identify permeable beds and estimate formation water salinity (legacy but useful).
- Image logs (FMI/OBMI) and NMR: higher-end tools for fractures/structure (image) and pore-size/fluid mobility (NMR).

How logs are used operationally:
- Lithology and stratigraphy: correlate sands/shales/carbonates between wells.
- Petrophysics: estimate porosity, water saturation, net pay, and (sometimes) permeability proxies.
- Completions: pick perforation / stage intervals and avoid non-productive rock.
- Surveillance: detect data quality issues (washouts, tool problems) and flag intervals for reprocessing.

## 3) Current Repository Status (as of 2026-02-27)
Implemented (usable now):
- Synthetic dataset generator with depth-sampled logs + multi-stream production via Arps (`welllogsai/data/synthetic.py`)
- Arps decline functions (NumPy) and a Torch Arps layer module (`welllogsai/physics/`)
- Traditional Arps fitting baseline (least-squares) and metrics (`welllogsai/benchmarks/arps_fit.py`)
- CNN param model: logs -> (qi, Di, b) per stream (`welllogsai/models/cnn_param.py`)
- Training loop for CNN param model (`welllogsai/train/trainer.py`)
- Tabular ML baseline: engineered log statistics -> (qi, Di, b) (`welllogsai/experiment/tabular_baseline.py`)
- Economics: per-well cashflows and NPV (`welllogsai/economics/npv.py`)
- Streamlit app that runs end-to-end on synthetic data and exports run artifacts (`app/streamlit_app.py`)
- Uncertainty via MC Dropout and interval coverage utilities (`welllogsai/uncertainty/`)

Ingestion (enabled in the app):
- LAS and production CSV ingestion utilities exist and the ingest tab is enabled in the Streamlit app
  (`welllogsai/data/las_ingest.py`, `welllogsai/data/prod_ingest.py`, `SHOW_INGEST_TAB` in the app).

Not implemented yet (future):
- Spatial modeling (neighbor aggregation / GNN)
- Direct sequence models (logs -> monthly rates) beyond the Arps layer
- Production-grade experiment tracking/model registry (MLflow, etc.)

## 4) Scope (v1 vs v2)

### v1 (benchmarkable core; mostly complete)
- Synthetic dataset for demos and tests (logs + well coords + true decline params + noisy production)
- Baseline AI model (param mode): logs -> decline parameters (qi, Di, b) per stream -> Arps layer -> rates
- Traditional baseline: fit Arps to observed production (per well/stream)
- Hybrid mode: fit Arps on history, regularized toward an AI prior (helps with short/noisy history)
- Metrics + plots: RMSE/MAE on rates; economics via NPV
- Streamlit app that runs end-to-end on synthetic data and produces downloadable artifacts

### v2 (research extensions)
- Direct logs -> production sequence model (hybrid or pure sequence prediction)
- Spatial modeling across wells (simple neighbor aggregation -> PyTorch Geometric GNN)
- Better uncertainty (calibration, more robust intervals)
- Real data ingestion (LAS/CSV), depth alignment, curve QC, normalization, missingness handling, and unit handling

### Out of scope (for now)
- Full-physics reservoir simulation coupling
- Automated completion optimization
- Production operations workflows (workovers, downtime attribution)

## 5) Key definitions
- Well logs: depth-indexed curves (e.g., GR, RT/ILD, RHOB, NPHI, DT).
- Arps decline: q(t) parameterized by initial rate qi, nominal decline Di, and exponent b.
- Multi-stream: oil, gas, and water modeled jointly (shared encoder; per-stream outputs).
- Arps layer: deterministic module that converts (qi, Di, b) into a rate-time sequence.
- Benchmark: AI forecast vs Arps-fit forecast on held-out wells and/or held-out future months.

## 6) Data contracts (current)

### 6.1 Synthetic dataset (used in v1 demos/tests)
See `welllogsai.data.synthetic.SyntheticDataset`:
- `well_id`: (N,)
- `depth_md`: (D,)
- `curves`: (N, C, D) with curve names like GR/RT/RHOB/NPHI/DT
- `xy`: (N, 2) coordinates
- `t`: (T,) monthly grid
- `q`: (N, S, T) multi-stream rates
- `decline_params`: (N, S, 3) true (qi, Di, b)

### 6.2 Ingested dataset (planned for real data)
See `welllogsai.data.ingest_types.IngestedDataset` and helpers in:
- `welllogsai/data/las_ingest.py`
- `welllogsai/data/prod_ingest.py`

Goal: LAS logs + production CSV -> aligned arrays on a fixed depth grid and monthly time grid.

## 7) Modeling approach (current)

### 7.1 Param mode (implemented)
- Encoder: 1D CNN over depth-sampled curves (multi-channel)
- Head: predicts (qi, Di, b) per stream with simple constraints for stability
- Forward model: Arps layer converts predicted params into rate-time curves

### 7.2 Uncertainty (implemented, basic)
- MC Dropout at inference to sample parameter distributions -> convert to rate distributions -> compute quantiles
- Simple calibration metric: interval coverage for P10-P90 bands

## 8) Benchmarking approach (current)
Two key baselines are supported:
- Arps fit baseline: fit (qi, Di, b) to observed history and forecast forward
- Hybrid baseline: use AI-predicted params as a prior and regularize the Arps fit toward that prior (helps with short history)
- For ingested datasets with production, AI training can use Arps-fit parameters as pseudo-labels (logs -> fitted params).

## 9) Streamlit app (current)
Entry point: `app/streamlit_app.py`
- Synthetic demo workflow: generate data, train AI, compare AI prior / hybrid vs Arps, compute NPV, export artifacts
- Uncertainty tab: MC dropout fan charts + P10-P90 coverage
- Ingest tab: upload LAS + optional production CSV -> model-ready NPZ

## 10) Repository layout (current)
- `app/streamlit_app.py`
- `welllogsai/`
  - `data/` (synthetic + ingest utilities)
  - `models/` (CNN param model)
  - `physics/` (Arps functions + torch Arps layer)
  - `economics/` (NPV)
  - `benchmarks/` (Arps fitting baseline)
  - `train/` (trainer + torch dataset/normalizer)
  - `uncertainty/` (MC dropout + quantiles)
  - `experiment/` (splits + eval helpers)
- `scripts/` (headless runners)
- `tests/` (unit tests)

## 11) Next steps (recommended)
- Enable/finish the ingest UI tab and document the expected LAS + production CSV schema.
- Add at least one additional baseline (e.g., tree-based model on engineered log statistics) for comparison.
- Add a proper "held-out future window" benchmark protocol and report rate/EUR/NPV errors by stream.
- Add unit handling and curve QC rules for real LAS data (curve mnemonics, missing curves, bad holes).

## 12) Open questions (before real-data ingestion)
- Target basins/play and typical curve sets?
- Time grid: monthly only, or daily support too?
- Economics: default assumptions (prices, opex, capex, discount) and units?
- Input formats for real data: LAS + production CSV schema + completion features?

## 13) Change log
- 2026-02-26: Initial context captured from transcript.
- 2026-02-27: Updated to match current repo implementation; added well logs primer; replaced non-ASCII punctuation for terminal safety.
- 2026-03-02: Enabled ingest tab in Streamlit; added pseudo-label training option for ingested production (Arps-fit params).
- 2026-03-02: Streamlit run bundle includes synthetic dataset snapshot and default economics for replayability.
