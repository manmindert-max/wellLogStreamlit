from __future__ import annotations

from dataclasses import asdict
import io
import platform
import sys
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SHOW_INGEST_TAB = True
SHOW_ABOUT_TAB = False

from welllogsai.benchmarks.arps_fit import (
    ArpsParams,
    fit_arps_params_ls,
    fit_arps_params_regularized_ls,
    forecast_arps,
    mae,
    rmse,
)
from welllogsai.data.synthetic import SyntheticDataset, generate_synthetic_dataset
from welllogsai.data.las_ingest import DEFAULT_CURVE_SYNONYMS, auto_map_curves, read_las_bytes, resample_to_grid
from welllogsai.data.prod_ingest import align_prod_to_wells, guess_prod_columns, to_monthly_grid
from welllogsai.data.ingest_types import IngestedDataset
from welllogsai.economics.npv import EconomicsConfig, compute_cashflows, compute_npv_per_well
from welllogsai.experiment.eval import forecast_arps_fit
from welllogsai.experiment.artifacts import zip_bytes_from_files
from welllogsai.experiment.bundles import build_synthetic_run_bundle_files
from welllogsai.experiment.splits import make_train_val_split
from welllogsai.experiment.synthetic_runner import SyntheticBenchmarkConfig, run_synthetic_benchmark
from welllogsai.experiment.tabular_baseline import TabularBaselineConfig
from welllogsai.physics.arps import arps_rate_np
from welllogsai.train.trainer import TrainConfig, train_cnn_param_model
from welllogsai.uncertainty.mc_dropout import predict_params_mc_dropout
from welllogsai.uncertainty.quantiles import interval_coverage


def _dataset_to_params_df(ds: SyntheticDataset) -> pd.DataFrame:
    data: dict[str, object] = {"well_id": ds.well_id, "x": ds.xy[:, 0], "y": ds.xy[:, 1]}
    for s, stream in enumerate(ds.stream_names):
        data[f"{stream}_qi"] = ds.decline_params[:, s, 0]
        data[f"{stream}_Di"] = ds.decline_params[:, s, 1]
        data[f"{stream}_b"] = ds.decline_params[:, s, 2]
    return pd.DataFrame(data)


def _fit_decline_param_labels_from_production(
    t: np.ndarray,
    q: np.ndarray,
    *,
    min_points: int = 8,
) -> np.ndarray:
    """
    Fit per-well per-stream Arps parameters from production and use them as pseudo-labels.

    t: (T,)
    q: (N,S,T)
    returns decline_params: (N,S,3) in (qi, Di, b); NaNs where a fit is not possible.
    """
    t = np.asarray(t, dtype=np.float32).reshape(-1)
    q = np.asarray(q, dtype=np.float32)
    if q.ndim != 3:
        raise ValueError("q must have shape (N,S,T)")
    if q.shape[-1] != t.size:
        raise ValueError("q last dimension must match t")

    N = int(q.shape[0])
    S = int(q.shape[1])
    out = np.full((N, S, 3), np.nan, dtype=np.float32)
    for i in range(N):
        for s in range(S):
            q_obs = q[i, s, :].reshape(-1)
            m = np.isfinite(q_obs) & np.isfinite(t)
            if int(m.sum()) < int(min_points):
                continue
            params = fit_arps_params_ls(t[m], q_obs[m])
            out[i, s, 0] = np.float32(params.qi)
            out[i, s, 1] = np.float32(params.di)
            out[i, s, 2] = np.float32(params.b)
    return out


def _fig_logs(ds: SyntheticDataset, well_index: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    for c, name in enumerate(ds.curve_names):
        ax.plot(ds.curves[well_index, c, :], ds.depth_md, label=name, linewidth=1.2)
    ax.invert_yaxis()
    ax.set_xlabel("Curve value (synthetic)")
    ax.set_ylabel("Depth MD")
    ax.set_title(f"Well logs: {ds.well_id[well_index]}")
    ax.legend(ncol=min(5, len(ds.curve_names)))
    fig.tight_layout()
    return fig


def _fig_rates(ds: SyntheticDataset, well_index: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    for s, name in enumerate(ds.stream_names):
        ax.plot(ds.t, ds.q[well_index, s, :], label=name, linewidth=2.0)
    ax.set_xlabel("Month")
    ax.set_ylabel("Rate (synthetic)")
    ax.set_title("Production rates")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=min(3, len(ds.stream_names)))
    fig.tight_layout()
    return fig


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _npz_bytes(ds: SyntheticDataset) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        well_id=ds.well_id,
        depth_md=ds.depth_md,
        curve_names=np.array(ds.curve_names, dtype=object),
        curves=ds.curves,
        xy=ds.xy,
        t=ds.t,
        stream_names=np.array(ds.stream_names, dtype=object),
        q=ds.q,
        decline_params=ds.decline_params,
    )
    return buf.getvalue()


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")


def _normalizer_npz_bytes(normalizer: object) -> bytes:
    # normalizer is welllogsai.train.torch_data.Normalizer
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        curve_names=np.array(normalizer.curve_names, dtype=object),
        mean=normalizer.mean,
        std=normalizer.std,
    )
    return buf.getvalue()


def _model_state_bytes(model: object) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def _predictions_npz_bytes(
    *,
    eval_idx: np.ndarray,
    q_true: np.ndarray,
    q_arps: np.ndarray | None,
    q_prior: np.ndarray | None,
    q_hybrid: np.ndarray | None,
    prior_params: np.ndarray | None,
) -> bytes:
    buf = io.BytesIO()
    payload: dict[str, object] = {"eval_idx": eval_idx, "q_true": q_true}
    if q_arps is not None:
        payload["q_arps"] = q_arps
    if q_prior is not None:
        payload["q_prior"] = q_prior
    if q_hybrid is not None:
        payload["q_hybrid"] = q_hybrid
    if prior_params is not None:
        payload["prior_params"] = prior_params
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def _uncertainty_npz_bytes(
    *,
    eval_idx: np.ndarray,
    q_p10: np.ndarray,
    q_p50: np.ndarray,
    q_p90: np.ndarray,
    n_mc: int,
) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        eval_idx=np.asarray(eval_idx, dtype=np.int64),
        n_mc=np.array(int(n_mc), dtype=np.int64),
        q_p10=q_p10,
        q_p50=q_p50,
        q_p90=q_p90,
    )
    return buf.getvalue()


def _zip_run_bundle(files: dict[str, bytes]) -> bytes:
    return zip_bytes_from_files(files)


def main() -> None:
    st.set_page_config(page_title="WellLogsAIStreamlit", layout="wide")

    st.title("WellLogsAIStreamlit")
    st.caption("Synthetic demo - generate well logs, benchmark Arps vs AI, and download run artifacts.")

    with st.sidebar:
        st.header("Run Info")
        st.write(f"UTC now: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`")
        st.write(f"Python: `{platform.python_version()}`")
        st.write(f"OS: `{platform.platform()}`")

    tab_labels: list[str] = []
    if SHOW_INGEST_TAB:
        tab_labels.append("Ingest (LAS/CSV)")
    tab_labels += ["Demo / Synthetic", "Benchmark", "Uncertainty", "Economics"]
    if SHOW_ABOUT_TAB:
        tab_labels.append("About")

    tabs = st.tabs(tab_labels)
    _ti = 0
    tab_ingest = tabs[_ti] if SHOW_INGEST_TAB else None
    if SHOW_INGEST_TAB:
        _ti += 1
    tab_synth = tabs[_ti]
    tab_bench = tabs[_ti + 1]
    tab_unc = tabs[_ti + 2]
    tab_econ = tabs[_ti + 3]
    tab_about = tabs[_ti + 4] if SHOW_ABOUT_TAB else None

    if SHOW_INGEST_TAB and tab_ingest is not None:
        with tab_ingest:
            st.subheader("Ingest Real Data (LAS logs + Production CSV)")
            st.markdown(
                """
                Upload one or more LAS files to extract depth-indexed curves, then (optionally) upload a production CSV.
                This is designed to work even if you don't know your exact schemas yet: it uses heuristics and lets you override.
                """
            )

            las_files = st.file_uploader("LAS files", type=["las", "LAS"], accept_multiple_files=True)
            prod_file = st.file_uploader("Production CSV (optional)", type=["csv"], accept_multiple_files=False)

            c0, c1, c2 = st.columns(3)
            with c0:
                depth_samples = st.number_input(
                    "Depth samples (D)",
                    min_value=64,
                    max_value=4096,
                    value=512,
                    step=64,
                    key="ing_depth_samples",
                )
            with c1:
                depth_min = st.number_input("Depth min", value=0.0, step=50.0)
            with c2:
                depth_max = st.number_input("Depth max", value=3000.0, step=50.0)

            st.subheader("Curve Mapping (auto-detected)")
            target_curves = ["GR", "RT", "RHOB", "NPHI", "DT"]
            mapped: dict[str, str | None] = {k: None for k in target_curves}
            available_union: set[str] = set()

            parsed = []
            if las_files:
                for f in las_files:
                    wid, depth, curves, available = read_las_bytes(f.getvalue(), filename_hint=f.name)
                    available_union.update(available)
                    parsed.append((wid, depth, curves, available))
                mapped = auto_map_curves(sorted(available_union))

            map_cols = st.columns(len(target_curves))
            overrides: dict[str, str | None] = {}
            available_list = ["(none)"] + sorted(available_union)
            for i, tgt in enumerate(target_curves):
                with map_cols[i]:
                    default = mapped.get(tgt)
                    default_ix = available_list.index(default) if default in available_list else 0
                    choice = st.selectbox(tgt, options=available_list, index=default_ix)
                    overrides[tgt] = None if choice == "(none)" else choice

            interpret_volumes = st.checkbox("Production CSV values are volumes (sum monthly)", value=False)

            if st.button("Build model-ready dataset", type="primary", use_container_width=True):
                if not parsed:
                    st.error("Upload at least one LAS file.")
                else:
                    depth_grid = np.linspace(float(depth_min), float(depth_max), int(depth_samples), dtype=np.float32)
                    curve_names = tuple(target_curves)
                    well_ids = []
                    curves_arr = []
                    qc_rows = []

                    for wid, depth, curves, available in parsed:
                        well_ids.append(wid)
                        cstack = []
                        for tgt in target_curves:
                            src = overrides.get(tgt)
                            if src is None:
                                c = np.full_like(depth_grid, np.nan, dtype=np.float32)
                                present = False
                            else:
                                v = curves.get(src)
                                if v is None:
                                    c = np.full_like(depth_grid, np.nan, dtype=np.float32)
                                    present = False
                                else:
                                    c = resample_to_grid(depth, v, depth_grid)
                                    present = True
                            cstack.append(c)
                            qc_rows.append(
                                {"well_id": wid, "target_curve": tgt, "source_curve": src, "present": present}
                            )
                        curves_arr.append(np.stack(cstack, axis=0))

                    well_id_arr = np.array(well_ids, dtype=object)
                    curves_np = np.stack(curves_arr, axis=0).astype(np.float32)

                    t = None
                    q = None
                    prod_cols_guess = None
                    if prod_file is not None:
                        df = pd.read_csv(prod_file)
                        prod_cols_guess = guess_prod_columns(df)
                        t_m, per_well = to_monthly_grid(
                            df, prod_cols_guess, interpret_as_volumes=bool(interpret_volumes)
                        )
                        q = align_prod_to_wells(well_id_arr, t_m, per_well)
                        t = t_m

                    ing = IngestedDataset(
                        well_id=well_id_arr,
                        depth_md=depth_grid,
                        curve_names=curve_names,
                        curves=curves_np,
                        t=t,
                        q=q,
                    )
                    st.session_state["ingested"] = {
                        "dataset": ing,
                        "qc": pd.DataFrame(qc_rows),
                        "prod_cols": prod_cols_guess,
                    }
                    st.success("Ingest complete. See QC/preview below and export as NPZ.")

            ing_state = st.session_state.get("ingested")
            if ing_state is not None:
                ing: IngestedDataset = ing_state["dataset"]
                st.subheader("QC Report")
                st.dataframe(ing_state["qc"], use_container_width=True)
                if ing_state["prod_cols"] is not None:
                    st.subheader("Production CSV column guess")
                    st.write(ing_state["prod_cols"])

                st.subheader("Preview")
                wsel = st.selectbox("Well", options=ing.well_id.tolist(), index=0, key="ing_well")
                i = int(np.where(ing.well_id == wsel)[0][0])
                fig, ax = plt.subplots(figsize=(10, 5))
                for c, name in enumerate(ing.curve_names):
                    ax.plot(ing.curves[i, c, :], ing.depth_md, label=name, linewidth=1.2)
                ax.invert_yaxis()
                ax.set_xlabel("Curve value")
                ax.set_ylabel("Depth MD")
                ax.set_title(f"Logs preview: {wsel}")
                ax.grid(True, alpha=0.25)
                ax.legend(ncol=min(5, len(ing.curve_names)))
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, use_container_width=True)

                if ing.q is not None and ing.t is not None:
                    fig2, ax2 = plt.subplots(figsize=(10, 4))
                    for s, name in enumerate(ing.stream_names):
                        ax2.plot(ing.t, ing.q[i, s, :], label=name, linewidth=2.0)
                    ax2.set_xlabel("Month index")
                    ax2.set_ylabel("Value")
                    ax2.set_title("Production preview (monthly grid)")
                    ax2.grid(True, alpha=0.25)
                    ax2.legend()
                    fig2.tight_layout()
                    st.pyplot(fig2, clear_figure=True, use_container_width=True)

                st.subheader("Export")
                export_payload = {
                    "well_id": ing.well_id,
                    "depth_md": ing.depth_md,
                    "curve_names": np.array(ing.curve_names, dtype=object),
                    "curves": ing.curves,
                }
                if ing.t is not None and ing.q is not None:
                    export_payload["t"] = ing.t
                    export_payload["q"] = ing.q
                    export_payload["stream_names"] = np.array(ing.stream_names, dtype=object)

                buf = io.BytesIO()
                np.savez_compressed(buf, **export_payload)
                st.download_button(
                    "Download ingested dataset NPZ",
                    data=buf.getvalue(),
                    file_name="ingested_dataset.npz",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

    with tab_synth:
        st.subheader("Generate Synthetic Dataset")

        c0, c1, c2, c3 = st.columns(4)
        with c0:
            n_wells = st.number_input("Wells (N)", min_value=5, max_value=5000, value=200, step=25, key="synth_n")
        with c1:
            n_months = st.number_input(
                "Months (T)", min_value=12, max_value=600, value=120, step=12, key="synth_t"
            )
        with c2:
            depth_samples = st.number_input(
                "Depth samples (D)", min_value=64, max_value=4096, value=512, step=64, key="synth_depth_samples"
            )
        with c3:
            seed = st.number_input("Seed", min_value=0, max_value=2_000_000_000, value=7, step=1, key="synth_seed")

        b0, b1 = st.columns([1, 1])
        with b0:
            generate_clicked = st.button("Generate", type="primary", use_container_width=True)
        with b1:
            clear_clicked = st.button("Clear", use_container_width=True)

        if clear_clicked:
            st.session_state.pop("synthetic_ds", None)

        if generate_clicked:
            with st.spinner("Generating synthetic dataset..."):
                st.session_state["synthetic_ds"] = generate_synthetic_dataset(
                    n_wells=int(n_wells),
                    n_months=int(n_months),
                    depth_samples=int(depth_samples),
                    seed=int(seed),
                )

        ds: SyntheticDataset | None = st.session_state.get("synthetic_ds")
        if ds is None:
            st.info("Click Generate to create a dataset.")
        else:
            st.divider()
            st.subheader("Summary")
            st.write(
                {
                    "wells": int(ds.well_id.size),
                    "curves": list(ds.curve_names),
                    "streams": list(ds.stream_names),
                    "curves_shape": list(ds.curves.shape),
                    "rates_shape": list(ds.q.shape),
                    "params_shape": list(ds.decline_params.shape),
                }
            )

            params_df = _dataset_to_params_df(ds)
            st.dataframe(params_df.head(25), use_container_width=True)

            st.subheader("Parameter Stats")
            param_cols = [c for c in params_df.columns if c.endswith(("_qi", "_Di", "_b"))]
            st.dataframe(params_df[param_cols].describe().T, use_container_width=True)

            st.subheader("Explore a Well")
            selected_well = st.selectbox("Well", options=list(ds.well_id), index=0)
            well_index = int(np.where(ds.well_id == selected_well)[0][0])

            p0, p1 = st.columns(2)
            with p0:
                fig0 = _fig_logs(ds, well_index)
                st.pyplot(fig0, clear_figure=True, use_container_width=True)
            with p1:
                fig1 = _fig_rates(ds, well_index)
                st.pyplot(fig1, clear_figure=True, use_container_width=True)

            st.subheader("Downloads")
            d0, d1, d2 = st.columns(3)
            with d0:
                st.download_button(
                    "Download params CSV",
                    data=params_df.to_csv(index=False).encode("utf-8"),
                    file_name="synthetic_params.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with d1:
                st.download_button(
                    "Download dataset NPZ",
                    data=_npz_bytes(ds),
                    file_name="synthetic_dataset.npz",
                    mime="application/octet-stream",
                    use_container_width=True,
                )
            with d2:
                combined = _fig_to_png_bytes(_fig_logs(ds, well_index))
                st.download_button(
                    "Download logs PNG",
                    data=combined,
                    file_name=f"{selected_well}_logs.png",
                    mime="image/png",
                    use_container_width=True,
                )

            d3, _, _ = st.columns(3)
            with d3:
                rates_png = _fig_to_png_bytes(_fig_rates(ds, well_index))
                st.download_button(
                    "Download rates PNG",
                    data=rates_png,
                    file_name=f"{selected_well}_rates.png",
                    mime="image/png",
                    use_container_width=True,
                )

    with tab_bench:
        st.subheader("Benchmarks")
        synth_ds: SyntheticDataset | None = st.session_state.get("synthetic_ds")
        ing_state = st.session_state.get("ingested")
        ing_ds: IngestedDataset | None = ing_state["dataset"] if isinstance(ing_state, dict) else None

        sources: list[str] = []
        if synth_ds is not None:
            sources.append("Synthetic")
        if ing_ds is not None and ing_ds.t is not None and ing_ds.q is not None:
            sources.append("Ingested")
        if ing_ds is not None and (ing_ds.t is None or ing_ds.q is None):
            st.caption("Ingested logs are loaded, but production is missing; benchmark requires production.")

        if not sources:
            st.info("Generate a synthetic dataset (Demo / Synthetic) or ingest LAS/CSV (Ingest tab) first.")
        else:
            source = st.selectbox("Dataset source", options=sources, index=0, key="bench_dataset_source")
            is_synth = source == "Synthetic"
            ds: SyntheticDataset | IngestedDataset | None = synth_ds if is_synth else ing_ds

            if ds is None:
                st.info("Selected dataset is not available yet.")
                # don't run the benchmark UI below
                ds = None

        if "ds" in locals() and ds is not None:
            st.markdown(
                """
                Compare:
                - **Arps baseline**: fit decline parameters on the history window, forecast the future.
                - **AI prior**: predict decline parameters from logs only (no history fit).
                - **AI hybrid**: Arps fit on history, regularized toward the AI prior via **lambda**.
                - **Tabular prior/hybrid** (synthetic): engineered log statistics -> params, with the same hybrid calibration.
                """
            )
            if not is_synth:
                st.info("AI prior/hybrid training is currently enabled for the synthetic dataset. Arps baseline works on ingested production if provided.")

            c0, c1, c2, c3 = st.columns(4)
            with c0:
                history_months = st.number_input(
                    "History months",
                    min_value=6,
                    max_value=int(ds.t.size - 1),
                    value=24,
                    step=6,
                )
            with c1:
                max_wells = st.number_input(
                    "Wells to evaluate",
                    min_value=5,
                    max_value=int(ds.well_id.size),
                    value=min(50, int(ds.well_id.size)),
                    step=25,
                )
            with c2:
                epochs = st.number_input("AI epochs", min_value=1, max_value=200, value=25, step=5)
            with c3:
                lambda_reg = st.number_input(
                    "Hybrid lambda (prior weight)", min_value=0.0, max_value=50.0, value=1.0, step=0.5
                )

            c4, c5, c6 = st.columns(3)
            with c4:
                use_holdout = st.checkbox("Use holdout wells (recommended)", value=True)
            with c5:
                train_frac = st.slider("Train fraction", min_value=0.5, max_value=0.95, value=0.8, step=0.05)
            with c6:
                forecast_months_ui = st.number_input(
                    "Forecast months (0=all)",
                    min_value=0,
                    max_value=int(ds.t.size),
                    value=0,
                    step=6,
                )

            st.subheader("Optional baselines")
            tabular_enabled = st.checkbox("Enable tabular baseline (engineered log stats)", value=True)
            t0, t1, t2, t3 = st.columns(4)
            with t0:
                tab_max_iter = st.number_input("Tabular max_iter", min_value=50, max_value=2000, value=250, step=50)
            with t1:
                tab_max_depth = st.number_input("Tabular max_depth", min_value=2, max_value=20, value=6, step=1)
            with t2:
                tab_lr = st.number_input("Tabular learning_rate", min_value=0.01, max_value=0.5, value=0.08, step=0.01)
            with t3:
                tab_l2 = st.number_input("Tabular L2", min_value=0.0, max_value=10.0, value=0.0, step=0.1)

            forecast_months = None if int(forecast_months_ui) <= 0 else int(forecast_months_ui)

            run_full = st.button(
                "Run full benchmark (Arps + AI prior + hybrid)",
                type="primary",
                use_container_width=True,
                disabled=not is_synth,
            )
            run_arps = st.button("Run Arps baseline (history fit)", use_container_width=True)

            has_prod = getattr(ds, "q", None) is not None and getattr(ds, "t", None) is not None
            ai_trainable = bool(is_synth or has_prod)
            run_ai = st.button(
                "Train AI (logs->params) + run hybrid",
                type="primary",
                use_container_width=True,
                disabled=not ai_trainable,
            )

            h = int(history_months)
            n_eval = int(max_wells)
            t = ds.t

            # Shared split/eval index across methods
            split_seed = 7
            if use_holdout:
                train_idx, val_idx = make_train_val_split(n=int(ds.well_id.size), train_frac=float(train_frac), seed=split_seed)
                eval_idx = val_idx[:n_eval]
            else:
                train_idx = np.arange(int(ds.well_id.size), dtype=np.int64)
                eval_idx = np.arange(n_eval, dtype=np.int64)
                val_idx = eval_idx

            if run_full and is_synth:
                started = time.perf_counter()
                cfg = SyntheticBenchmarkConfig(
                    split_seed=int(split_seed),
                    train_seed=int(split_seed),
                    train_frac=float(train_frac) if use_holdout else 1.0,
                    history_months=int(history_months),
                    forecast_months=forecast_months,
                    epochs=int(epochs),
                    batch_size=32,
                    lr=1e-3,
                    weight_decay=1e-4,
                    width=64,
                    dropout_p=0.1,
                    lambda_reg=float(lambda_reg),
                    device="cpu",
                    tabular_enabled=bool(tabular_enabled),
                    tabular=TabularBaselineConfig(
                        max_depth=int(tab_max_depth),
                        learning_rate=float(tab_lr),
                        max_iter=int(tab_max_iter),
                        l2_regularization=float(tab_l2),
                        random_state=int(split_seed),
                    ),
                )

                if use_holdout:
                    train_idx_full, val_idx_full = train_idx, val_idx
                else:
                    # "No holdout": train on all wells, evaluate on the first n_eval wells.
                    train_idx_full = np.arange(int(ds.well_id.size), dtype=np.int64)
                    val_idx_full = np.arange(int(ds.well_id.size), dtype=np.int64)

                with st.spinner("Running full synthetic benchmark..."):
                    bench = run_synthetic_benchmark(
                        ds,
                        config=cfg,
                        max_eval_wells=int(n_eval),
                        train_idx=train_idx_full,
                        val_idx=val_idx_full,
                    )

                # Store Arps baseline results (same shape as previous UI state)
                st.session_state["arps_baseline"] = {
                    "history_months": int(history_months),
                    "forecast_months": forecast_months,
                    "eval_idx": bench.eval_idx,
                    "train_idx": bench.train_idx,
                    "val_idx": bench.val_idx,
                    "preds": bench.arps.q_pred,
                    "metrics": bench.arps.metrics,
                    "meta": {
                        "method": "arps_fit",
                        "device": "cpu",
                        "split_seed": int(split_seed),
                        "train_frac": float(train_frac) if use_holdout else 1.0,
                        "history_months": int(history_months),
                        "forecast_months": forecast_months,
                        "n_eval": int(bench.eval_idx.size),
                        "runtime_sec": float(time.perf_counter() - started),
                    },
                }

                # Store AI prior + hybrid
                prior_df = bench.prior.metrics.rename(columns={"rmse": "rmse_prior", "mae": "mae_prior"})
                hybrid_df = bench.hybrid.metrics.rename(columns={"rmse": "rmse_hybrid", "mae": "mae_hybrid"})
                ai_metrics = prior_df.merge(hybrid_df, on=["well_id", "stream"], how="inner")

                q_tab_prior = None
                q_tab_hybrid = None
                tab_prior_params = None
                tab_prior = getattr(bench, "tabular_prior", None)
                tab_hybrid = getattr(bench, "tabular_hybrid", None)
                tab_params = getattr(bench, "tabular_prior_params", None)
                if tab_prior is not None and tab_hybrid is not None and tab_params is not None:
                    tab_p = tab_prior.metrics.rename(columns={"rmse": "rmse_tabular_prior", "mae": "mae_tabular_prior"})
                    tab_h = tab_hybrid.metrics.rename(
                        columns={"rmse": "rmse_tabular_hybrid", "mae": "mae_tabular_hybrid"}
                    )
                    ai_metrics = ai_metrics.merge(tab_p, on=["well_id", "stream"], how="inner").merge(
                        tab_h, on=["well_id", "stream"], how="inner"
                    )
                    q_tab_prior = tab_prior.q_pred
                    q_tab_hybrid = tab_hybrid.q_pred
                    tab_prior_params = tab_params

                st.session_state["ai_baseline"] = {
                    "history_months": int(history_months),
                    "forecast_months": forecast_months,
                    "eval_idx": bench.eval_idx,
                    "train_idx": bench.train_idx,
                    "val_idx": bench.val_idx,
                    "prior_params": bench.prior_params,
                    "q_prior": bench.prior.q_pred,
                    "q_hybrid": bench.hybrid.q_pred,
                    "tabular_prior_params": tab_prior_params,
                    "q_tabular_prior": q_tab_prior,
                    "q_tabular_hybrid": q_tab_hybrid,
                    "metrics": ai_metrics,
                    "model": bench.model,
                    "normalizer": bench.normalizer,
                    "meta": {
                        "method": "ai_prior_and_hybrid",
                        "label_source": "synthetic_true_params",
                        "device": "cpu",
                        "split_seed": int(split_seed),
                        "train_frac": float(train_frac) if use_holdout else 1.0,
                        "history_months": int(history_months),
                        "forecast_months": forecast_months,
                        "epochs": int(epochs),
                        "lambda_reg": float(lambda_reg),
                        "n_eval": int(bench.eval_idx.size),
                        "runtime_sec": float(time.perf_counter() - started),
                    },
                }

                st.success("Full synthetic benchmark complete.")

            if run_arps:
                started = time.perf_counter()
                h = int(history_months)
                rows = []

                if is_synth:
                    arps_res = forecast_arps_fit(
                        ds,
                        eval_idx,
                        history_months=h,
                        forecast_months=forecast_months,
                    )
                    preds = arps_res.q_pred
                    metrics_df = arps_res.metrics
                else:
                    preds = np.zeros((eval_idx.size, len(ds.stream_names), t.size), dtype=np.float32)

                    progress = st.progress(0)
                    total = max(1, int(eval_idx.size) * len(ds.stream_names))
                    done = 0

                    for j, i in enumerate(eval_idx.tolist()):
                        for s in range(len(ds.stream_names)):
                            q_obs = ds.q[i, s, :]
                            params = fit_arps_params_ls(t[:h], q_obs[:h])
                            q_hat = forecast_arps(t, params)
                            preds[j, s, :] = q_hat

                            sl = slice(h, t.size) if forecast_months is None else slice(h, min(t.size, h + int(forecast_months)))
                            rows.append(
                                {
                                    "well_id": ds.well_id[i],
                                    "stream": ds.stream_names[s],
                                    "rmse": rmse(q_obs[sl], q_hat[sl]),
                                    "mae": mae(q_obs[sl], q_hat[sl]),
                                }
                            )
                            done += 1
                            progress.progress(min(done / total, 1.0))

                    metrics_df = pd.DataFrame(rows)

                st.session_state["arps_baseline"] = {
                    "history_months": h,
                    "forecast_months": forecast_months,
                    "eval_idx": eval_idx,
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                    "preds": preds,
                    "metrics": metrics_df,
                    "meta": {
                        "method": "arps_fit",
                        "device": "cpu",
                        "split_seed": int(split_seed),
                        "train_frac": float(train_frac) if use_holdout else 1.0,
                        "history_months": int(h),
                        "forecast_months": forecast_months,
                        "n_eval": int(eval_idx.size),
                        "runtime_sec": float(time.perf_counter() - started),
                    },
                }
                st.success("Arps baseline complete.")

            if run_ai:
                if getattr(ds, "q", None) is None or getattr(ds, "t", None) is None:
                    st.error("This dataset has no production array; AI hybrid requires production.")
                    st.stop()

                started = time.perf_counter()
                ds_ai: SyntheticDataset | None = ds if isinstance(ds, SyntheticDataset) else None
                if ds_ai is None:
                    with st.spinner("Fitting Arps parameters for training labels (pseudo-labels)..."):
                        decline_params = _fit_decline_param_labels_from_production(ds.t, ds.q)
                        valid = np.isfinite(decline_params).all(axis=(1, 2))
                        valid_idx = np.where(valid)[0].astype(np.int64)

                    if valid_idx.size < 10:
                        st.error(
                            "Not enough wells with complete production streams to train AI. "
                            "Ensure oil/gas/water columns exist and have sufficient data."
                        )
                        st.stop()

                    train_idx_ai = np.intersect1d(train_idx, valid_idx, assume_unique=False)
                    val_idx_ai = np.intersect1d(val_idx, valid_idx, assume_unique=False)
                    if train_idx_ai.size < 5 or val_idx_ai.size < 3:
                        st.error("Not enough valid wells in train/val split to train AI.")
                        st.stop()

                    ds_ai = SyntheticDataset(
                        well_id=np.asarray(ds.well_id, dtype=object),
                        depth_md=np.asarray(ds.depth_md, dtype=np.float32),
                        curve_names=tuple(ds.curve_names),
                        curves=np.asarray(ds.curves, dtype=np.float32),
                        xy=np.zeros((int(ds.well_id.size), 2), dtype=np.float32),
                        t=np.asarray(ds.t, dtype=np.float32),
                        q=np.asarray(ds.q, dtype=np.float32),
                        stream_names=tuple(ds.stream_names),
                        decline_params=decline_params.astype(np.float32),
                    )
                else:
                    train_idx_ai = train_idx
                    val_idx_ai = val_idx

                with st.spinner("Training AI model (CNN logs->(qi,Di,b))..."):
                    out = train_cnn_param_model(
                        ds_ai,
                        train_idx=train_idx_ai,
                        val_idx=val_idx_ai,
                        config=TrainConfig(epochs=int(epochs), batch_size=32, lr=1e-3, device="cpu"),
                    )
                    model = out["model"]
                    normalizer = out["normalizer"]

                # Predict prior params for evaluated wells
                import torch

                model.eval()
                with torch.no_grad():
                    x = torch.from_numpy(normalizer.transform(ds_ai.curves[eval_idx])).to(dtype=torch.float32)
                    prior_params = model(x).cpu().numpy().astype(np.float32)  # (n_eval,S,3)

                # Prior-only forecast (no history)
                q_prior = arps_rate_np(t, prior_params[:, :, 0], prior_params[:, :, 1], prior_params[:, :, 2])

                q_hybrid = np.zeros((eval_idx.size, len(ds_ai.stream_names), t.size), dtype=np.float32)
                rows = []
                progress = st.progress(0)
                total = max(1, int(eval_idx.size) * len(ds_ai.stream_names))
                done = 0
                for j, i in enumerate(eval_idx.tolist()):
                    for s in range(len(ds_ai.stream_names)):
                        q_obs = ds_ai.q[i, s, :]
                        p = ArpsParams(
                            qi=float(prior_params[j, s, 0]),
                            di=float(prior_params[j, s, 1]),
                            b=float(prior_params[j, s, 2]),
                        )
                        ph = fit_arps_params_regularized_ls(t[:h], q_obs[:h], prior=p, lambda_reg=float(lambda_reg))
                        q_hat = forecast_arps(t, ph)
                        q_hybrid[j, s, :] = q_hat

                        sl = (
                            slice(h, t.size)
                            if forecast_months is None
                            else slice(h, min(t.size, h + int(forecast_months)))
                        )
                        rows.append(
                            {
                                "well_id": ds_ai.well_id[i],
                                "stream": ds_ai.stream_names[s],
                                "rmse_prior": rmse(q_obs[sl], q_prior[j, s, sl]),
                                "mae_prior": mae(q_obs[sl], q_prior[j, s, sl]),
                                "rmse_hybrid": rmse(q_obs[sl], q_hat[sl]),
                                "mae_hybrid": mae(q_obs[sl], q_hat[sl]),
                            }
                        )
                        done += 1
                        progress.progress(min(done / total, 1.0))

                st.session_state["ai_baseline"] = {
                    "history_months": h,
                    "forecast_months": forecast_months,
                    "eval_idx": eval_idx,
                    "train_idx": np.asarray(out["train_idx"], dtype=np.int64),
                    "val_idx": np.asarray(out["val_idx"], dtype=np.int64),
                    "prior_params": prior_params,
                    "q_prior": q_prior,
                    "q_hybrid": q_hybrid,
                    "metrics": pd.DataFrame(rows),
                    "model": model,
                    "normalizer": normalizer,
                    "meta": {
                        "method": "ai_prior_and_hybrid",
                        "label_source": ("synthetic_true_params" if isinstance(ds, SyntheticDataset) else "arps_fit_pseudo_labels"),
                        "device": "cpu",
                        "split_seed": int(split_seed),
                        "train_frac": float(train_frac) if use_holdout else 1.0,
                        "history_months": int(h),
                        "forecast_months": forecast_months,
                        "epochs": int(epochs),
                        "lambda_reg": float(lambda_reg),
                        "n_eval": int(eval_idx.size),
                        "runtime_sec": float(time.perf_counter() - started),
                    },
                }
                st.success("AI prior + hybrid baseline complete.")

            result = st.session_state.get("arps_baseline")
            if result is not None:
                meta = result.get("meta")
                if meta is not None:
                    st.caption(f"Run meta: `{meta}`")
                metrics_df: pd.DataFrame = result["metrics"]
                st.subheader("Forecast Metrics (forecast window only)")
                st.dataframe(
                    metrics_df.groupby("stream")[["rmse", "mae"]].agg(["mean", "median"]),
                    use_container_width=True,
                )
                st.download_button(
                    "Download Arps metrics CSV",
                    data=metrics_df.to_csv(index=False).encode("utf-8"),
                    file_name="arps_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                st.subheader("Arps Run Bundle")
                include_ingested_npz = st.checkbox(
                    "Include ingested dataset NPZ (if using ingested)",
                    value=False,
                    key="arps_bundle_include_ingested",
                )
                cfg = {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "method": "arps_fit",
                    "device": "cpu",
                    "history_months": int(result["history_months"]),
                    "split_seed": int(meta.get("split_seed", 7)) if meta else 7,
                    "train_frac": float(meta.get("train_frac", 1.0)) if meta else 1.0,
                    "n_eval": int(np.asarray(result["eval_idx"]).size),
                    "runtime_sec": float(meta.get("runtime_sec")) if meta else None,
                }
                split = {
                    "train_idx": np.asarray(result.get("train_idx", []), dtype=np.int64).astype(int).tolist(),
                    "val_idx": np.asarray(result.get("val_idx", []), dtype=np.int64).astype(int).tolist(),
                    "eval_idx": np.asarray(result["eval_idx"], dtype=np.int64).astype(int).tolist(),
                }
                eval_idx_arr = np.asarray(result["eval_idx"], dtype=np.int64)
                q_true = ds.q[eval_idx_arr] if getattr(ds, "q", None) is not None else None
                if q_true is None:
                    st.info("No production array available for this dataset; bundle will omit q_true.")
                    q_true = np.zeros_like(result["preds"], dtype=np.float32)

                bundle_files: dict[str, bytes] = {
                    "config.json": _json_bytes(cfg),
                    "split.json": _json_bytes(split),
                    "arps_metrics.csv": metrics_df.to_csv(index=False).encode("utf-8"),
                    "predictions.npz": _predictions_npz_bytes(
                        eval_idx=eval_idx_arr,
                        q_true=q_true,
                        q_arps=result["preds"],
                        q_prior=None,
                        q_hybrid=None,
                        prior_params=None,
                    ),
                }

                # Optionally include ingested dataset export if present
                if include_ingested_npz:
                    ing_state = st.session_state.get("ingested")
                    ing_ds = ing_state["dataset"] if isinstance(ing_state, dict) else None
                    if ing_ds is not None and ing_ds.t is not None and ing_ds.q is not None:
                        buf = io.BytesIO()
                        export_payload = {
                            "well_id": ing_ds.well_id,
                            "depth_md": ing_ds.depth_md,
                            "curve_names": np.array(ing_ds.curve_names, dtype=object),
                            "curves": ing_ds.curves,
                            "t": ing_ds.t,
                            "q": ing_ds.q,
                            "stream_names": np.array(ing_ds.stream_names, dtype=object),
                        }
                        np.savez_compressed(buf, **export_payload)
                        bundle_files["ingested_dataset.npz"] = buf.getvalue()
                    else:
                        st.info("Ingested dataset with production not found in session.")

                st.download_button(
                    "Download Arps run bundle ZIP",
                    data=_zip_run_bundle(bundle_files),
                    file_name="arps_run_bundle.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

            ai_result = st.session_state.get("ai_baseline")
            if ai_result is not None:
                meta = ai_result.get("meta")
                if meta is not None:
                    st.caption(f"Run meta: `{meta}`")
                st.subheader("AI Prior + Hybrid Metrics (forecast window only)")
                m: pd.DataFrame = ai_result["metrics"]
                metric_cols = [c for c in m.columns if c.startswith(("rmse_", "mae_"))]
                st.dataframe(m.groupby("stream")[metric_cols].agg(["mean", "median"]), use_container_width=True)
                st.download_button(
                    "Download AI/Hybrid metrics CSV",
                    data=m.to_csv(index=False).encode("utf-8"),
                    file_name="ai_hybrid_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                if result is not None:
                    st.subheader("Arps vs AI (Prior/Hybrid) - Direct Comparison")

                    arps_m = result["metrics"].copy()
                    arps_m = arps_m.rename(columns={"rmse": "rmse_arps", "mae": "mae_arps"})
                    comp = m.merge(arps_m, on=["well_id", "stream"], how="inner")

                    dropped = int(m.shape[0] - comp.shape[0])
                    if dropped > 0:
                        st.warning(
                            f"Comparison uses the intersection of evaluated wells/streams (dropped {dropped} rows). "
                            "For a full comparison, run Arps and AI/Hybrid with the same holdout settings."
                        )

                    comp["rmse_hybrid_minus_arps"] = comp["rmse_hybrid"] - comp["rmse_arps"]
                    comp["mae_hybrid_minus_arps"] = comp["mae_hybrid"] - comp["mae_arps"]
                    comp["rmse_hybrid_minus_prior"] = comp["rmse_hybrid"] - comp["rmse_prior"]
                    comp["mae_hybrid_minus_prior"] = comp["mae_hybrid"] - comp["mae_prior"]
                    if "rmse_tabular_hybrid" in comp.columns:
                        comp["rmse_tabular_hybrid_minus_arps"] = comp["rmse_tabular_hybrid"] - comp["rmse_arps"]
                        comp["rmse_tabular_hybrid_minus_tabular_prior"] = (
                            comp["rmse_tabular_hybrid"] - comp["rmse_tabular_prior"]
                        )

                    st.download_button(
                        "Download comparison CSV",
                        data=comp.to_csv(index=False).encode("utf-8"),
                        file_name="comparison_metrics.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                    st.markdown("**Negative deltas mean improvement** (e.g., `rmse_hybrid_minus_arps < 0`).")
                    st.dataframe(
                        comp.groupby("stream")[
                            [
                                "rmse_arps",
                                "rmse_prior",
                                "rmse_hybrid",
                                "rmse_hybrid_minus_arps",
                                "rmse_hybrid_minus_prior",
                            ]
                        ].agg(["mean", "median"]),
                        use_container_width=True,
                    )

                    streams = list(ds.stream_names)
                    fig, axes = plt.subplots(1, len(streams), figsize=(5 * len(streams), 4), sharey=True)
                    if len(streams) == 1:
                        axes = [axes]
                    for ax, stream in zip(axes, streams, strict=False):
                        sub = comp[comp["stream"] == stream]
                        labels = ["Arps", "CNN prior", "CNN hybrid"]
                        data = [sub["rmse_arps"].values, sub["rmse_prior"].values, sub["rmse_hybrid"].values]
                        if "rmse_tabular_prior" in sub.columns and "rmse_tabular_hybrid" in sub.columns:
                            labels += ["Tab prior", "Tab hybrid"]
                            data += [sub["rmse_tabular_prior"].values, sub["rmse_tabular_hybrid"].values]
                        ax.boxplot(data, tick_labels=labels, showfliers=False)
                        ax.set_title(f"{stream} RMSE")
                        ax.grid(True, alpha=0.25)
                    axes[0].set_ylabel("RMSE (forecast window)")
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True, use_container_width=True)

                st.subheader("Run Bundle")
                include_weights = st.checkbox("Include model weights in ZIP", value=False)
                include_unc = st.checkbox("Include uncertainty outputs in ZIP (if available)", value=True)

                # Build a bundle that can be used outside Streamlit
                cfg = {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "n_wells": int(ds.well_id.size),
                    "months": int(ds.t.size),
                    "depth_samples": int(ds.depth_md.size),
                    "seed": 7,
                    "split_seed": 7,
                    "use_holdout": bool(use_holdout),
                    "train_frac": float(train_frac),
                    "history_months": int(ai_result["history_months"]),
                    "forecast_months": ai_result.get("forecast_months"),
                    "epochs": int(epochs),
                    "width": 64,
                    "dropout_p": 0.1,
                    "weight_decay": 1e-4,
                    "lambda_reg": float(lambda_reg),
                }
                split = {
                    "train_idx": np.asarray(ai_result["train_idx"]).astype(int).tolist(),
                    "val_idx": np.asarray(ai_result["val_idx"]).astype(int).tolist(),
                    "eval_idx": np.asarray(ai_result["eval_idx"]).astype(int).tolist(),
                }

                bundle_files: dict[str, bytes] = {}
                bundle_files["ai_hybrid_metrics.csv"] = m.to_csv(index=False).encode("utf-8")
                if result is not None:
                    bundle_files["arps_metrics.csv"] = result["metrics"].to_csv(index=False).encode("utf-8")

                if is_synth and isinstance(ds, SyntheticDataset):
                    core = build_synthetic_run_bundle_files(
                        ds=ds,
                        config=cfg,
                        split=split,
                        eval_idx=np.asarray(ai_result["eval_idx"], dtype=np.int64),
                        q_arps=(result["preds"] if result is not None else None),
                        q_prior=np.asarray(ai_result["q_prior"], dtype=np.float32),
                        q_hybrid=np.asarray(ai_result["q_hybrid"], dtype=np.float32),
                        prior_params=np.asarray(ai_result["prior_params"], dtype=np.float32),
                        q_tabular_prior=(
                            None
                            if ai_result.get("q_tabular_prior") is None
                            else np.asarray(ai_result["q_tabular_prior"], dtype=np.float32)
                        ),
                        q_tabular_hybrid=(
                            None
                            if ai_result.get("q_tabular_hybrid") is None
                            else np.asarray(ai_result["q_tabular_hybrid"], dtype=np.float32)
                        ),
                        tabular_prior_params=(
                            None
                            if ai_result.get("tabular_prior_params") is None
                            else np.asarray(ai_result["tabular_prior_params"], dtype=np.float32)
                        ),
                        normalizer=ai_result["normalizer"],
                        model=(ai_result["model"] if include_weights else None),
                        include_weights=bool(include_weights),
                        economics_cfg=EconomicsConfig(),
                    )
                    bundle_files.update(core)
                else:
                    bundle_files["config.json"] = _json_bytes(cfg)
                    bundle_files["split.json"] = _json_bytes(split)

                if include_unc:
                    unc = st.session_state.get("uncertainty")
                    if unc is not None and np.array_equal(
                        np.asarray(unc.get("eval_idx")), np.asarray(ai_result["eval_idx"])
                    ):
                        bundle_files["uncertainty_quantiles.npz"] = _uncertainty_npz_bytes(
                            eval_idx=np.asarray(unc["eval_idx"], dtype=np.int64),
                            q_p10=unc["q_p10"],
                            q_p50=unc["q_p50"],
                            q_p90=unc["q_p90"],
                            n_mc=int(unc["n_mc"]),
                        )
                        # also include coverage
                        cover_rows = []
                        hh = int(unc.get("history_months", int(ai_result["history_months"])))
                        fm = ai_result.get("forecast_months")
                        end = int(ds.t.size) if fm is None else min(int(ds.t.size), hh + int(fm))
                        eval_idx_arr = np.asarray(ai_result["eval_idx"], dtype=np.int64)
                        for s, stream in enumerate(ds.stream_names):
                            y = ds.q[eval_idx_arr, s, :]
                            lo = unc["q_p10"][:, s, :]
                            hi = unc["q_p90"][:, s, :]
                            cover_rows.append(
                                {
                                    "stream": stream,
                                    "coverage_all": interval_coverage(y, lo, hi),
                                    "coverage_forecast": interval_coverage(
                                        y[:, hh:end], lo[:, hh:end], hi[:, hh:end]
                                    ),
                                }
                            )
                        cover_df = pd.DataFrame(cover_rows)
                        bundle_files["uncertainty_coverage.csv"] = cover_df.to_csv(index=False).encode("utf-8")
                    else:
                        st.info("Uncertainty outputs not found (or eval wells differ). Run the Uncertainty tab first.")

                zip_bytes = _zip_run_bundle(bundle_files)
                st.download_button(
                    "Download run bundle ZIP",
                    data=zip_bytes,
                    file_name="run_bundle.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

                st.subheader("Example Well Comparison")
                well_options = ai_result["metrics"]["well_id"].unique().tolist()
                wsel = st.selectbox("Well (evaluated subset)", options=well_options, index=0)
                global_i = int(np.where(ds.well_id == wsel)[0][0])
                eval_idx = ai_result["eval_idx"]
                j = int(np.where(eval_idx == global_i)[0][0])
                h = int(ai_result["history_months"])
                fm = ai_result.get("forecast_months")
                end = int(ds.t.size) if fm is None else min(int(ds.t.size), h + int(fm))

                fig, ax = plt.subplots(figsize=(10, 4))
                for s, name in enumerate(ds.stream_names):
                    ax.plot(ds.t, ds.q[global_i, s, :], label=f"{name} true", linewidth=2.0)
                    if result is not None:
                        arps_eval_idx = result.get("eval_idx")
                        if arps_eval_idx is not None and global_i in set(arps_eval_idx.tolist()):
                            jj = int(np.where(arps_eval_idx == global_i)[0][0])
                            ax.plot(
                                ds.t,
                                result["preds"][jj, s, :],
                                linestyle="--",
                                label=f"{name} arps",
                                linewidth=1.6,
                            )
                    if ai_result is not None:
                        ax.plot(
                            ds.t,
                            ai_result["q_prior"][j, s, :],
                            linestyle=":",
                            label=f"{name} ai-prior",
                            linewidth=1.6,
                        )
                        ax.plot(
                            ds.t,
                            ai_result["q_hybrid"][j, s, :],
                            linestyle="-.",
                            label=f"{name} ai-hybrid",
                            linewidth=1.6,
                        )
                        if ai_result.get("q_tabular_prior") is not None:
                            ax.plot(
                                ds.t,
                                ai_result["q_tabular_prior"][j, s, :],
                                linestyle=":",
                                alpha=0.7,
                                label=f"{name} tab-prior",
                                linewidth=1.2,
                            )
                        if ai_result.get("q_tabular_hybrid") is not None:
                            ax.plot(
                                ds.t,
                                ai_result["q_tabular_hybrid"][j, s, :],
                                linestyle="-.",
                                alpha=0.7,
                                label=f"{name} tab-hybrid",
                                linewidth=1.2,
                            )
                ax.axvline(h, color="k", alpha=0.25)
                ax.axvline(end, color="k", alpha=0.15)
                ax.axvspan(h, end, color="k", alpha=0.04)
                ax.set_xlabel("Month")
                ax.set_ylabel("Rate")
                ax.set_title(f"History window ends at {h} months; forecast window ends at {end} months")
                ax.grid(True, alpha=0.3)
                ax.legend(ncol=2)
                ax.set_xlim(0, end)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, use_container_width=True)

    with tab_econ:
        st.subheader("Economics (EUR / NPV)")
        ds: SyntheticDataset | None = st.session_state.get("synthetic_ds")
        ai_result = st.session_state.get("ai_baseline")
        arps_result = st.session_state.get("arps_baseline")

        if ds is None:
            st.info("Generate a synthetic dataset in the Demo / Synthetic tab first.")
        elif ai_result is None:
            st.info("Run the AI prior + hybrid benchmark first (Benchmark tab) to populate predictions.")
        else:
            st.markdown("Compute NPV on the evaluated wells for **true**, **Arps**, **AI prior**, and **AI hybrid**.")

            c0, c1, c2 = st.columns(3)
            with c0:
                price_oil = st.number_input("Oil price", value=70.0, step=5.0)
                cost_oil = st.number_input("Oil variable cost", value=8.0, step=1.0)
            with c1:
                price_gas = st.number_input("Gas price", value=3.0, step=0.25)
                cost_gas = st.number_input("Gas variable cost", value=1.0, step=0.25)
            with c2:
                cost_water = st.number_input("Water handling cost", value=2.0, step=0.25)
                fixed_opex = st.number_input("Fixed OPEX ($/mo)", value=15000.0, step=1000.0)

            c3, c4, c5 = st.columns(3)
            with c3:
                capex = st.number_input("Upfront CAPEX ($)", value=5_000_000.0, step=250_000.0)
            with c4:
                discount = st.number_input("Discount rate (annual)", value=0.10, step=0.01, format="%.2f")
            with c5:
                dt_months = st.number_input("dt (months)", value=1.0, step=0.5)

            cfg = EconomicsConfig(
                price_oil=float(price_oil),
                price_gas=float(price_gas),
                price_water=0.0,
                cost_oil=float(cost_oil),
                cost_gas=float(cost_gas),
                cost_water=float(cost_water),
                fixed_opex_monthly=float(fixed_opex),
                capex_upfront=float(capex),
                discount_rate_annual=float(discount),
                dt_months=float(dt_months),
            )

            eval_idx = np.asarray(ai_result["eval_idx"], dtype=np.int64)
            wells = ds.well_id[eval_idx]

            q_true = ds.q[eval_idx]
            q_prior = ai_result["q_prior"]
            q_hybrid = ai_result["q_hybrid"]

            q_arps = None
            if arps_result is not None:
                arps_eval_idx = np.asarray(arps_result.get("eval_idx", []), dtype=np.int64)
                if arps_eval_idx.size == eval_idx.size and np.all(arps_eval_idx == eval_idx):
                    q_arps = arps_result["preds"]
                else:
                    st.info("Run Arps baseline with the same holdout settings to include Arps in economics comparisons.")

            npv_true = compute_npv_per_well(q_true, cfg)
            npv_prior = compute_npv_per_well(q_prior, cfg)
            npv_hybrid = compute_npv_per_well(q_hybrid, cfg)
            npv_arps = compute_npv_per_well(q_arps, cfg) if q_arps is not None else None

            # EUR (discrete sum); synthetic units
            eur_true = (q_true.sum(axis=-1) * np.float32(cfg.dt_months)).sum(axis=-1)
            eur_prior = (q_prior.sum(axis=-1) * np.float32(cfg.dt_months)).sum(axis=-1)
            eur_hybrid = (q_hybrid.sum(axis=-1) * np.float32(cfg.dt_months)).sum(axis=-1)
            eur_arps = (q_arps.sum(axis=-1) * np.float32(cfg.dt_months)).sum(axis=-1) if q_arps is not None else None

            df = pd.DataFrame(
                {
                    "well_id": wells,
                    "eur_true_total": eur_true,
                    "eur_ai_prior_total": eur_prior,
                    "eur_ai_hybrid_total": eur_hybrid,
                    "npv_true": npv_true,
                    "npv_ai_prior": npv_prior,
                    "npv_ai_hybrid": npv_hybrid,
                }
            )
            if npv_arps is not None:
                df["npv_arps"] = npv_arps
            if eur_arps is not None:
                df["eur_arps_total"] = eur_arps

            st.subheader("NPV Summary")
            st.dataframe(df.describe(), use_container_width=True)

            st.download_button(
                "Download NPV CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="npv_results.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.subheader("NPV Scatter (Hybrid vs True)")
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(df["npv_true"], df["npv_ai_hybrid"], alpha=0.7, s=18)
            mn = float(np.nanmin([df["npv_true"].min(), df["npv_ai_hybrid"].min()]))
            mx = float(np.nanmax([df["npv_true"].max(), df["npv_ai_hybrid"].max()]))
            ax.plot([mn, mx], [mn, mx], color="k", alpha=0.3)
            ax.set_xlabel("True NPV")
            ax.set_ylabel("Hybrid NPV")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=False)

            st.subheader("NPV Error Distribution")
            fig3, ax3 = plt.subplots(figsize=(10, 4))
            ax3.hist((df["npv_ai_prior"] - df["npv_true"]).values, bins=30, alpha=0.5, label="AI prior - true")
            ax3.hist((df["npv_ai_hybrid"] - df["npv_true"]).values, bins=30, alpha=0.5, label="AI hybrid - true")
            if "npv_arps" in df.columns:
                ax3.hist((df["npv_arps"] - df["npv_true"]).values, bins=30, alpha=0.5, label="Arps - true")
            ax3.axvline(0, color="k", alpha=0.3)
            ax3.set_xlabel("NPV error ($)")
            ax3.set_ylabel("Count")
            ax3.grid(True, alpha=0.25)
            ax3.legend()
            fig3.tight_layout()
            st.pyplot(fig3, clear_figure=True, use_container_width=True)

            st.subheader("Cashflow Example")
            wsel = st.selectbox("Well (evaluated)", options=df["well_id"].tolist(), index=0, key="econ_well")
            j = int(np.where(wells == wsel)[0][0])
            cf_true = compute_cashflows(q_true[j : j + 1], cfg)[0]
            cf_h = compute_cashflows(q_hybrid[j : j + 1], cfg)[0]
            fig2, ax2 = plt.subplots(figsize=(10, 3.5))
            ax2.plot(ds.t, cf_true, label="true cashflow", linewidth=2.0)
            ax2.plot(ds.t, cf_h, label="hybrid cashflow", linestyle="-.", linewidth=1.8)
            ax2.axhline(0, color="k", alpha=0.2)
            ax2.set_xlabel("Month")
            ax2.set_ylabel("Cashflow ($)")
            ax2.grid(True, alpha=0.25)
            ax2.legend()
            fig2.tight_layout()
            st.pyplot(fig2, clear_figure=True, use_container_width=True)

    if SHOW_ABOUT_TAB and tab_about is not None:
        with tab_about:
            st.subheader("Status")
            st.markdown(
                """
                Implemented:
                - Synthetic dataset generation (logs + multi-stream rates)
                - Benchmarking: Arps baseline vs AI prior vs AI hybrid (synthetic)
                - Holdout-well evaluation + downloadable run bundles (ZIP)
                - Uncertainty: MC Dropout fan charts + coverage (synthetic)
                - Economics: EUR/NPV comparisons (synthetic)
                - Ingest: LAS logs + optional production CSV -> model-ready NPZ
                """
            )

            st.subheader("Next Up")
            st.markdown(
                """
                - Run Arps baseline on ingested production data
                - Wire ingested datasets into the benchmark export bundle (Arps-only)
                - Improve AI training/eval once real schemas are confirmed
                """
            )
            st.subheader("Project Context")
            st.write("Source of truth (in repo): `CONTEXT.md`.")

    with tab_unc:
        st.subheader("Uncertainty (MC Dropout)")
        ds: SyntheticDataset | None = st.session_state.get("synthetic_ds")
        ai_result = st.session_state.get("ai_baseline")
        if ds is None:
            st.info("Generate a synthetic dataset in the Demo / Synthetic tab first.")
        elif ai_result is None:
            st.info("Run the AI prior + hybrid benchmark first (Benchmark tab) to train a model.")
        else:
            st.markdown(
                """
                This tab uses **MC Dropout** to produce a distribution over predicted decline parameters,
                then converts each sample to a production forecast via the Arps layer.
                """
            )

            c0, c1, c2 = st.columns(3)
            with c0:
                n_mc = st.number_input("MC samples", min_value=10, max_value=500, value=100, step=10)
            with c1:
                batch_size = st.number_input("Batch size", min_value=8, max_value=512, value=64, step=8)
            with c2:
                show_all_streams = st.checkbox("Show all streams", value=True)

            run_unc = st.button("Run MC Dropout", type="primary", use_container_width=True)

            if run_unc:
                eval_idx = np.asarray(ai_result["eval_idx"], dtype=np.int64)
                model = ai_result["model"]
                normalizer = ai_result["normalizer"]

                started = time.perf_counter()
                with st.spinner("Sampling parameter distributions..."):
                    mc = predict_params_mc_dropout(
                        model,
                        normalizer,
                        ds.curves[eval_idx],
                        n_samples=int(n_mc),
                        batch_size=int(batch_size),
                        device="cpu",
                    )

                # Forecast samples (K,E,S,T)
                t = ds.t
                K = mc.params_samples.shape[0]
                E = mc.params_samples.shape[1]
                S = mc.params_samples.shape[2]
                q_samp = np.zeros((K, E, S, t.size), dtype=np.float32)
                for k in range(K):
                    p = mc.params_samples[k]
                    q_samp[k] = arps_rate_np(t, p[:, :, 0], p[:, :, 1], p[:, :, 2])

                q_p10 = np.quantile(q_samp, 0.10, axis=0).astype(np.float32)
                q_p50 = np.quantile(q_samp, 0.50, axis=0).astype(np.float32)
                q_p90 = np.quantile(q_samp, 0.90, axis=0).astype(np.float32)

                st.session_state["uncertainty"] = {
                    "eval_idx": eval_idx,
                    "n_mc": int(n_mc),
                    "q_p10": q_p10,
                    "q_p50": q_p50,
                    "q_p90": q_p90,
                    "history_months": int(ai_result["history_months"]),
                    "meta": {
                        "method": "mc_dropout",
                        "device": "cpu",
                        "n_mc": int(n_mc),
                        "batch_size": int(batch_size),
                        "runtime_sec": float(time.perf_counter() - started),
                    },
                }
                st.success("Uncertainty run complete.")

            unc = st.session_state.get("uncertainty")
            if unc is None:
                st.info("Click Run MC Dropout.")
            else:
                meta = unc.get("meta")
                if meta is not None:
                    st.caption(f"Run meta: `{meta}`")

                eval_idx = unc["eval_idx"]
                wells = ds.well_id[eval_idx]

                st.subheader("Calibration (P10-P90 coverage)")
                # coverage on full timeline and forecast-only
                h = int(unc["history_months"])
                fm = ai_result.get("forecast_months") if ai_result is not None else None
                end = int(ds.t.size) if fm is None else min(int(ds.t.size), h + int(fm))
                cover_rows = []
                for s, stream in enumerate(ds.stream_names):
                    y = ds.q[eval_idx, s, :]
                    lo = unc["q_p10"][:, s, :]
                    hi = unc["q_p90"][:, s, :]
                    cover_rows.append(
                        {
                            "stream": stream,
                            "coverage_all": interval_coverage(y, lo, hi),
                            "coverage_forecast": interval_coverage(y[:, h:end], lo[:, h:end], hi[:, h:end]),
                        }
                    )
                cover_df = pd.DataFrame(cover_rows)
                st.dataframe(cover_df, use_container_width=True)
                st.download_button(
                    "Download coverage CSV",
                    data=cover_df.to_csv(index=False).encode("utf-8"),
                    file_name="uncertainty_coverage.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.subheader("Fan Chart (single well)")
                wsel = st.selectbox("Well", options=wells.tolist(), index=0, key="unc_well")
                j = int(np.where(wells == wsel)[0][0])

                fig, ax = plt.subplots(figsize=(10, 4))
                streams_to_plot = list(range(len(ds.stream_names))) if show_all_streams else [0]
                for s in streams_to_plot:
                    stream = ds.stream_names[s]
                    ax.plot(ds.t, ds.q[eval_idx[j], s, :], label=f"{stream} true", linewidth=2.0)
                    ax.plot(ds.t, unc["q_p50"][j, s, :], label=f"{stream} p50", linewidth=1.8)
                    ax.fill_between(
                        ds.t,
                        unc["q_p10"][j, s, :],
                        unc["q_p90"][j, s, :],
                        alpha=0.18,
                        label=f"{stream} p10-p90",
                    )
                ax.axvline(h, color="k", alpha=0.25)
                ax.set_xlabel("Month")
                ax.set_ylabel("Rate")
                ax.set_title(f"MC Dropout fan chart (history line at {h} months)")
                ax.grid(True, alpha=0.25)
                ax.legend(ncol=2)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, use_container_width=True)

                st.subheader("Downloads")
                st.download_button(
                    "Download uncertainty NPZ (P10/P50/P90)",
                    data=_uncertainty_npz_bytes(
                        eval_idx=eval_idx,
                        q_p10=unc["q_p10"],
                        q_p50=unc["q_p50"],
                        q_p90=unc["q_p90"],
                        n_mc=int(unc["n_mc"]),
                    ),
                    file_name="uncertainty_quantiles.npz",
                    mime="application/octet-stream",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
