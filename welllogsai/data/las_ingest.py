from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Iterable

import numpy as np

try:
    import lasio
except Exception as e:  # pragma: no cover
    lasio = None  # type: ignore[assignment]
    _LASIO_IMPORT_ERROR = e


@dataclass(frozen=True)
class LasCurvePick:
    target: str
    candidates: tuple[str, ...]


DEFAULT_CURVE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "GR": ("GR", "CGR", "GAMMA", "GAM", "SGR"),
    "RT": ("RT", "ILD", "LLD", "RDEP", "RES", "AT90", "RILD"),
    "RHOB": ("RHOB", "DEN", "RHOZ", "ZDEN", "BDEN"),
    "NPHI": ("NPHI", "NEUT", "PHIN", "TNPH", "CNL"),
    "DT": ("DT", "DTC", "SONIC", "AC", "DTCO"),
}


def _require_lasio() -> None:
    if lasio is None:  # pragma: no cover
        raise ImportError("lasio is required for LAS ingestion") from _LASIO_IMPORT_ERROR


def _pick_curve(curve_names: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    names_upper = {c.upper(): c for c in curve_names}
    for cand in candidates:
        if cand.upper() in names_upper:
            return names_upper[cand.upper()]
    return None


def _get_well_id(las: "lasio.LASFile", filename_hint: str) -> str:
    # Prefer UWI/API if present; otherwise WELL; otherwise filename.
    for key in ("UWI", "API", "WELL", "WELLID", "WELL_ID"):
        try:
            v = las.well.get(key)
            if v is not None and getattr(v, "value", None):
                s = str(v.value).strip()
                if s and s.lower() != "null":
                    return s
        except Exception:
            continue
    return filename_hint


def read_las_bytes(
    data: bytes,
    *,
    filename_hint: str,
) -> tuple[str, np.ndarray, dict[str, np.ndarray], list[str]]:
    """
    Returns:
    - well_id
    - depth_md (D,)
    - curves dict name->(D,)
    - available curve names (as in file)
    """
    _require_lasio()

    las = lasio.read(BytesIO(data))

    # Identify depth index curve: las.index is typically depth
    depth = np.asarray(las.index, dtype=np.float32)
    if depth.ndim != 1:
        depth = depth.reshape(-1).astype(np.float32)

    available = [c.mnemonic for c in las.curves]

    curves: dict[str, np.ndarray] = {}
    for mnemonic in available:
        try:
            curves[mnemonic] = np.asarray(las[mnemonic], dtype=np.float32).reshape(-1)
        except Exception:
            continue

    well_id = _get_well_id(las, filename_hint=filename_hint)
    return well_id, depth, curves, available


def auto_map_curves(
    available_curves: Iterable[str],
    *,
    curve_synonyms: dict[str, tuple[str, ...]] = DEFAULT_CURVE_SYNONYMS,
) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for target, cands in curve_synonyms.items():
        out[target] = _pick_curve(available_curves, cands)
    return out


def resample_to_grid(depth_md: np.ndarray, values: np.ndarray, target_depth_md: np.ndarray) -> np.ndarray:
    depth_md = np.asarray(depth_md, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    target = np.asarray(target_depth_md, dtype=np.float32)

    # Sort by depth if needed
    if depth_md.size == 0:
        return np.full_like(target, np.nan, dtype=np.float32)
    order = np.argsort(depth_md)
    d = depth_md[order]
    v = values[order]

    # Remove NaNs for interpolation
    m = np.isfinite(d) & np.isfinite(v)
    if m.sum() < 2:
        return np.full_like(target, np.nan, dtype=np.float32)

    d2 = d[m]
    v2 = v[m]
    # Clamp outside range to NaN
    out = np.interp(target, d2, v2).astype(np.float32)
    out[(target < d2.min()) | (target > d2.max())] = np.nan
    return out

