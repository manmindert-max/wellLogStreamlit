from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProdColumns:
    well_id: str
    date: str
    oil: str | None
    gas: str | None
    water: str | None


def guess_prod_columns(df: pd.DataFrame) -> ProdColumns:
    cols = {c.lower(): c for c in df.columns}

    def pick(options: tuple[str, ...]) -> str | None:
        for o in options:
            if o in cols:
                return cols[o]
        return None

    well_id = pick(("well_id", "well", "wellname", "well_name", "api", "uwi", "id")) or df.columns[0]
    date = pick(("date", "prod_date", "production_date", "month", "time", "datetime")) or df.columns[1]

    oil = pick(("oil", "oil_rate", "qo", "q_oil", "oprod", "oil_bopd", "oil_rate_bopd"))
    gas = pick(("gas", "gas_rate", "qg", "q_gas", "gprod", "gas_mscfd", "gas_rate_mscfd"))
    water = pick(("water", "water_rate", "qw", "q_water", "wprod", "water_bwpd", "water_rate_bwpd"))

    return ProdColumns(well_id=well_id, date=date, oil=oil, gas=gas, water=water)


def to_monthly_grid(
    df: pd.DataFrame,
    cols: ProdColumns,
    *,
    interpret_as_volumes: bool = False,
    streams: tuple[str, ...] = ("oil", "gas", "water"),
) -> tuple[np.ndarray, dict[str, pd.DataFrame]]:
    """
    Returns:
    - global month index vector t (T,) starting at 0 for the earliest month in df
    - per-well dataframe indexed by month integer, with columns oil/gas/water

    If interpret_as_volumes=False, aggregates by monthly mean (rates).
    If True, aggregates by monthly sum (volumes).
    """
    d = df.copy()
    d[cols.well_id] = d[cols.well_id].astype(str)
    d[cols.date] = pd.to_datetime(d[cols.date], errors="coerce")
    d = d.dropna(subset=[cols.date])

    d["month"] = d[cols.date].dt.to_period("M").dt.to_timestamp()
    agg_fn = "sum" if interpret_as_volumes else "mean"

    value_cols = {}
    for s in streams:
        c = getattr(cols, s)
        if c is not None and c in d.columns:
            value_cols[s] = c

    if not value_cols:
        raise ValueError("No production stream columns detected (oil/gas/water).")

    g = d.groupby([cols.well_id, "month"])[list(value_cols.values())].agg(agg_fn).reset_index()

    # global month axis
    months = pd.to_datetime(g["month"]).sort_values().unique()
    t = np.arange(len(months), dtype=np.float32)
    month_to_i = {m: i for i, m in enumerate(months)}

    per_well: dict[str, pd.DataFrame] = {}
    for wid, sub in g.groupby(cols.well_id):
        idx = [month_to_i[m] for m in pd.to_datetime(sub["month"]).tolist()]
        out = pd.DataFrame(index=pd.Index(idx, name="t"))
        for s, c in value_cols.items():
            out[s] = sub[c].astype(float).to_numpy()
        per_well[str(wid)] = out.sort_index()

    return t, per_well


def align_prod_to_wells(
    well_ids: np.ndarray,
    t: np.ndarray,
    per_well: dict[str, pd.DataFrame],
    *,
    streams: tuple[str, ...] = ("oil", "gas", "water"),
) -> np.ndarray:
    """
    Returns q: (N,3,T) with NaNs where missing.
    """
    N = int(well_ids.size)
    T = int(t.size)
    q = np.full((N, 3, T), np.nan, dtype=np.float32)
    for i, wid in enumerate(well_ids.tolist()):
        sub = per_well.get(str(wid))
        if sub is None:
            continue
        for s_idx, s in enumerate(streams):
            if s in sub.columns:
                idx = sub.index.to_numpy().astype(int)
                vals = sub[s].to_numpy(dtype=np.float32)
                ok = (idx >= 0) & (idx < T)
                q[i, s_idx, idx[ok]] = vals[ok]
    return q

