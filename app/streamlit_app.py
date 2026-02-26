from __future__ import annotations

import io
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.data.synthetic import SyntheticDataset, generate_synthetic_dataset


def _dataset_to_params_df(ds: SyntheticDataset) -> pd.DataFrame:
    data: dict[str, object] = {"well_id": ds.well_id, "x": ds.xy[:, 0], "y": ds.xy[:, 1]}
    for s, stream in enumerate(ds.stream_names):
        data[f"{stream}_qi"] = ds.decline_params[:, s, 0]
        data[f"{stream}_Di"] = ds.decline_params[:, s, 1]
        data[f"{stream}_b"] = ds.decline_params[:, s, 2]
    return pd.DataFrame(data)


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


def main() -> None:
    st.set_page_config(page_title="WellLogsAIStreamlit", layout="wide")

    st.title("WellLogsAIStreamlit")
    st.caption("Synthetic demo UI (Step 2B) — generate logs + decline params + multi-stream rates.")

    with st.sidebar:
        st.header("Run Info")
        st.write(f"UTC now: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`")
        st.write(f"Python: `{platform.python_version()}`")
        st.write(f"OS: `{platform.platform()}`")

    tab_synth, tab_about = st.tabs(["Demo / Synthetic", "About"])

    with tab_synth:
        st.subheader("Generate Synthetic Dataset")

        c0, c1, c2, c3 = st.columns(4)
        with c0:
            n_wells = st.number_input("Wells (N)", min_value=5, max_value=5000, value=200, step=25)
        with c1:
            n_months = st.number_input("Months (T)", min_value=12, max_value=600, value=120, step=12)
        with c2:
            depth_samples = st.number_input(
                "Depth samples (D)", min_value=64, max_value=4096, value=512, step=64
            )
        with c3:
            seed = st.number_input("Seed", min_value=0, max_value=2_000_000_000, value=7, step=1)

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
            return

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

    with tab_about:
        st.subheader("Next Steps")
        st.markdown(
            """
            - Step 3: Implement Arps physics layer (NumPy + Torch) + tests
            - Step 4: Implement traditional Arps fitting baseline (SciPy) + benchmark metrics/plots
            - Then: Train the ML model to predict (qi, Di, b) from logs (Step 5)
            """
        )
        st.subheader("Project Context")
        st.write("Source of truth: `CONTEXT.md`.")


if __name__ == "__main__":
    main()
