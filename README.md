# WellLogsAIStreamlit

Streamlit app + ML benchmark framework for well logs -> production forecasting, with Arps baselines.

## Quickstart (Windows / PowerShell)

Create venv (already created in this workspace) and install deps:
- `.\.venv\Scripts\python -m pip install -r requirements.txt`

Run the app:
- `.\.venv\Scripts\python -m streamlit run app\streamlit_app.py`

Project requirements and roadmap live in `CONTEXT.md`.

## Replaying synthetic runs

Headless run (writes `results/synthetic_<timestamp>/`):
- `.\.venv\Scripts\python scripts\run_synthetic_experiment.py`

This run now includes:
- Arps fit baseline
- CNN prior + CNN hybrid
- Tabular baseline (engineered log statistics) prior + hybrid

Replay a saved run directory:
- `.\.venv\Scripts\python scripts\replay_synthetic_run.py results\synthetic_<timestamp>`

Replay a Streamlit run bundle ZIP (downloaded from the Benchmark tab):
- `.\.venv\Scripts\python scripts\replay_run_bundle.py path\to\run_bundle.zip --compare`

Headless run bundle ZIP (same format as Streamlit):
- `results\synthetic_<timestamp>\run_bundle.zip`

## Real data ingestion (LAS + Production CSV)

The **Ingest (LAS/CSV)** tab lets you upload:
- One or more LAS files (well logs) and map curves into the canonical set: `GR`, `RT`, `RHOB`, `NPHI`, `DT`
- Optionally a production CSV (oil/gas/water) to enable Arps benchmarking and the AI hybrid workflow

### LAS expectations
- Any LAS curve mnemonics are accepted; the app auto-detects common synonyms and lets you override.
- Depth is read from the LAS index; logs are resampled onto a fixed depth grid (Depth min/max + D samples).

### Production CSV expectations
Minimum columns (names are flexible; the app uses heuristics):
- `well_id` (or `api`/`uwi`/`well` variants)
- `date` (any parseable date)
- At least one of: oil / gas / water

The app aggregates to a monthly grid:
- If values are **rates**, it uses the monthly mean.
- If values are **volumes**, enable "values are volumes" to use monthly sum.
