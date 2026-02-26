from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EconomicsConfig:
    # Prices ($ per unit of rate * month). For synthetic demos, treat rate units as arbitrary.
    price_oil: float = 70.0
    price_gas: float = 3.0
    price_water: float = 0.0  # typically no revenue

    # Variable costs ($ per unit of rate * month)
    cost_oil: float = 8.0
    cost_gas: float = 1.0
    cost_water: float = 2.0  # disposal/handling

    # Fixed monthly cost per well ($/month)
    fixed_opex_monthly: float = 15_000.0

    # Upfront cost per well ($)
    capex_upfront: float = 5_000_000.0

    # Discounting
    discount_rate_annual: float = 0.10

    # Time step in months for rate sequences
    dt_months: float = 1.0


def compute_cashflows(q_streams: np.ndarray, cfg: EconomicsConfig) -> np.ndarray:
    """
    q_streams: (..., 3, T) for (oil, gas, water)
    returns cashflows: (..., T) in $
    """
    q = np.asarray(q_streams, dtype=np.float32)
    if q.ndim < 2 or q.shape[-2] != 3:
        raise ValueError("q_streams must have shape (..., 3, T) for (oil, gas, water)")

    oil = q[..., 0, :] * np.float32(cfg.dt_months)
    gas = q[..., 1, :] * np.float32(cfg.dt_months)
    water = q[..., 2, :] * np.float32(cfg.dt_months)

    revenue = (
        np.float32(cfg.price_oil) * oil
        + np.float32(cfg.price_gas) * gas
        + np.float32(cfg.price_water) * water
    )
    var_cost = (
        np.float32(cfg.cost_oil) * oil
        + np.float32(cfg.cost_gas) * gas
        + np.float32(cfg.cost_water) * water
    )
    fixed_cost = np.float32(cfg.fixed_opex_monthly) * np.ones_like(revenue, dtype=np.float32)
    return (revenue - var_cost - fixed_cost).astype(np.float32)


def compute_npv(cashflows: np.ndarray, cfg: EconomicsConfig) -> np.ndarray:
    """
    cashflows: (..., T) in $
    returns npv: (...) in $
    """
    cf = np.asarray(cashflows, dtype=np.float32)
    t = np.arange(cf.shape[-1], dtype=np.float32)
    # convert annual discount rate to effective monthly
    r_m = np.float32((1.0 + float(cfg.discount_rate_annual)) ** (1.0 / 12.0) - 1.0)
    disc = 1.0 / np.power(1.0 + r_m, t)
    npv = (cf * disc).sum(axis=-1)
    return (npv - np.float32(cfg.capex_upfront)).astype(np.float32)


def compute_npv_per_well(q_well_streams: np.ndarray, cfg: EconomicsConfig) -> np.ndarray:
    """
    q_well_streams: (N, 3, T)
    returns: (N,)
    """
    cf = compute_cashflows(q_well_streams, cfg)
    return compute_npv(cf, cfg)

