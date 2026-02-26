from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def arps_rate(
    t: np.ndarray,
    qi: np.ndarray,
    di: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Arps decline.

    t: shape (T,)
    qi/di/b: shape (...,)
    returns: shape (..., T)
    """
    t = np.asarray(t, dtype=np.float32)
    qi = np.asarray(qi, dtype=np.float32)
    di = np.asarray(di, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    t_b = t.reshape((1,) * qi.ndim + (t.size,))
    qi_b = qi[..., None]
    di_b = di[..., None]
    b_b = b[..., None]

    # b==0 => exponential decline
    exp_mask = np.isclose(b_b, 0.0)
    q_exp = qi_b * np.exp(-di_b * t_b)

    # hyperbolic for b!=0
    denom = (1.0 + b_b * di_b * t_b).clip(min=1e-6)
    q_hyp = qi_b / np.power(denom, 1.0 / b_b.clip(min=1e-6))

    return np.where(exp_mask, q_exp, q_hyp).astype(np.float32)


@dataclass(frozen=True)
class SyntheticDataset:
    well_id: np.ndarray  # (N,) dtype=str
    depth_md: np.ndarray  # (D,) float32
    curve_names: tuple[str, ...]
    curves: np.ndarray  # (N, C, D) float32
    xy: np.ndarray  # (N, 2) float32
    t: np.ndarray  # (T,) float32
    q: np.ndarray  # (N, S, T) float32; rates for streams
    stream_names: tuple[str, ...]
    decline_params: np.ndarray  # (N, S, 3) float32; (qi, Di, b)


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)


def generate_synthetic_dataset(
    n_wells: int = 200,
    n_months: int = 120,
    depth_samples: int = 512,
    seed: int = 7,
    stream_names: tuple[str, ...] = ("oil", "gas", "water"),
    curve_names: tuple[str, ...] = ("GR", "RT", "RHOB", "NPHI", "DT"),
) -> SyntheticDataset:
    """
    Generate a reproducible synthetic dataset:
    - Depth-indexed logs (multi-curve)
    - Well coordinates (x,y)
    - Per-stream Arps decline parameters and resulting rate sequences
    """
    rng = np.random.default_rng(seed)

    n_streams = len(stream_names)
    n_curves = len(curve_names)

    depth_md = np.linspace(0.0, 3000.0, depth_samples, dtype=np.float32)
    t = np.arange(n_months, dtype=np.float32)

    # Coordinates (km-scale)
    xy = rng.normal(loc=0.0, scale=5_000.0, size=(n_wells, 2)).astype(np.float32)

    # Latent geology/reservoir factors
    shale_frac = rng.beta(a=2.0, b=4.0, size=n_wells).astype(np.float32)  # 0..1
    porosity = rng.uniform(0.05, 0.25, size=n_wells).astype(np.float32)  # fraction
    hydrocarbon_sat = rng.uniform(0.2, 0.9, size=n_wells).astype(np.float32)  # 0..1
    perm_index = rng.lognormal(mean=0.0, sigma=0.6, size=n_wells).astype(np.float32)

    # Depth structures: reservoir interval center + thickness
    top = rng.uniform(800.0, 1600.0, size=n_wells).astype(np.float32)
    thickness = rng.uniform(30.0, 120.0, size=n_wells).astype(np.float32)
    center = top + 0.5 * thickness

    # Construct per-well pay mask along depth (soft)
    depth = depth_md[None, :]  # (1, D)
    center_b = center[:, None]
    half_thick_b = (0.5 * thickness)[:, None].clip(min=10.0)
    pay_shape = np.exp(-0.5 * ((depth - center_b) / half_thick_b) ** 2).astype(np.float32)
    pay_shape = pay_shape / (pay_shape.max(axis=1, keepdims=True) + 1e-6)

    # Create curves (N, D), then stack into (N, C, D)
    # GR: higher with shale, lower in pay
    gr_base = 40.0 + 120.0 * shale_frac[:, None]
    gr_pay_drop = 35.0 * pay_shape * (1.0 - shale_frac[:, None])
    GR = (gr_base - gr_pay_drop + rng.normal(0, 5.0, size=(n_wells, depth_samples))).astype(
        np.float32
    )

    # RT: higher with hydrocarbon saturation, lower with shale; boosted in pay
    rt_log10 = (
        0.4
        + 1.2 * hydrocarbon_sat[:, None] * pay_shape
        - 0.5 * shale_frac[:, None]
        + 0.25 * _zscore(np.log(perm_index + 1e-6))[:, None] * pay_shape
        + rng.normal(0, 0.08, size=(n_wells, depth_samples))
    ).astype(np.float32)
    RT = (10.0 ** rt_log10).astype(np.float32)

    # RHOB: decreases with porosity in pay; slightly increases with shale
    RHOB = (
        2.65
        + 0.10 * shale_frac[:, None]
        - 0.55 * porosity[:, None] * pay_shape
        + rng.normal(0, 0.02, size=(n_wells, depth_samples))
    ).astype(np.float32)

    # NPHI: increases with porosity; shale adds apparent porosity
    NPHI = (
        0.02
        + 1.10 * porosity[:, None] * pay_shape
        + 0.12 * shale_frac[:, None]
        + rng.normal(0, 0.015, size=(n_wells, depth_samples))
    ).astype(np.float32)
    NPHI = np.clip(NPHI, 0.0, 0.6).astype(np.float32)

    # DT: increases with porosity (slower velocity); shale slightly slower
    DT = (
        55.0
        + 90.0 * porosity[:, None] * pay_shape
        + 8.0 * shale_frac[:, None]
        + rng.normal(0, 1.2, size=(n_wells, depth_samples))
    ).astype(np.float32)

    curve_map: dict[str, np.ndarray] = {"GR": GR, "RT": RT, "RHOB": RHOB, "NPHI": NPHI, "DT": DT}
    curves = np.stack([curve_map[name] for name in curve_names], axis=1).astype(np.float32)

    # Summaries for parameter generation (use pay-weighted means)
    w = pay_shape / (pay_shape.sum(axis=1, keepdims=True) + 1e-6)
    gr_pay = (GR * w).sum(axis=1)
    rt_pay = (np.log(RT + 1e-6) * w).sum(axis=1)
    rhob_pay = (RHOB * w).sum(axis=1)
    nphi_pay = (NPHI * w).sum(axis=1)

    # Map log summaries to decline params
    # qi: scales with porosity, hydrocarbon saturation, and pay quality; reduced by shale
    base_quality = (
        0.9 * _zscore(nphi_pay)
        + 0.6 * _zscore(rt_pay)
        - 0.5 * _zscore(gr_pay)
        - 0.3 * _zscore(rhob_pay)
    )
    base_quality = (base_quality - base_quality.min()) / (np.ptp(base_quality) + 1e-6)
    base_quality = base_quality.astype(np.float32)

    # Stream-specific multipliers
    stream_scale = {
        "oil": 900.0,
        "gas": 2_500.0,
        "water": 700.0,
    }

    decline_params = np.zeros((n_wells, n_streams, 3), dtype=np.float32)
    for s, stream in enumerate(stream_names):
        # Initial rates
        qi = stream_scale.get(stream, 1_000.0) * (0.25 + 1.25 * base_quality)
        qi *= rng.lognormal(mean=0.0, sigma=0.15, size=n_wells).astype(np.float32)
        qi = np.clip(qi, 10.0, None)

        # Decline rates: higher decline for lower perm and thinner pay
        log_perm = np.log(perm_index + 1e-6)
        di = 0.02 + 0.12 * (
            1.0
            - (log_perm - log_perm.min()) / (np.ptp(log_perm) + 1e-6)
        )
        di += 0.03 * (1.0 - (thickness - thickness.min()) / (np.ptp(thickness) + 1e-6))
        di *= rng.lognormal(mean=0.0, sigma=0.10, size=n_wells).astype(np.float32)
        di = np.clip(di, 0.005, 0.35)

        # b-factor: broad but bounded; correlate with heterogeneity (shale + low perm)
        b = 0.15 + 1.0 * (
            0.5 * shale_frac
            + 0.5 * (1.0 - (perm_index - perm_index.min()) / (np.ptp(perm_index) + 1e-6))
        )
        b += rng.normal(0.0, 0.07, size=n_wells).astype(np.float32)
        b = np.clip(b, 0.0, 1.5)

        # Water stream tweaks: tends to increase in relative importance
        if stream == "water":
            qi = qi * (0.35 + 0.9 * (1.0 - hydrocarbon_sat))
            di = np.clip(di * 0.7, 0.003, 0.25)
            b = np.clip(b * 0.8 + 0.05, 0.0, 1.3)

        decline_params[:, s, 0] = qi
        decline_params[:, s, 1] = di
        decline_params[:, s, 2] = b

    q_clean = arps_rate(
        t=t,
        qi=decline_params[:, :, 0],
        di=decline_params[:, :, 1],
        b=decline_params[:, :, 2],
    )  # (N, S, T)

    # Add measurement noise and occasional missingness/shut-in periods
    noise = rng.normal(0.0, 0.06, size=q_clean.shape).astype(np.float32)
    q_noisy = q_clean * (1.0 + noise)
    q_noisy = np.clip(q_noisy, 0.0, None).astype(np.float32)

    # Simulate rare shut-in months: 1–3 random windows per well
    for i in range(n_wells):
        n_windows = rng.integers(0, 3)
        for _ in range(int(n_windows)):
            start = int(rng.integers(0, max(1, n_months - 6)))
            length = int(rng.integers(1, 5))
            q_noisy[i, :, start : start + length] *= rng.uniform(0.0, 0.2)

    well_id = np.array([f"WELL_{i:05d}" for i in range(n_wells)], dtype=object)

    return SyntheticDataset(
        well_id=well_id,
        depth_md=depth_md,
        curve_names=curve_names,
        curves=curves,
        xy=xy,
        t=t,
        q=q_noisy,
        stream_names=stream_names,
        decline_params=decline_params,
    )
