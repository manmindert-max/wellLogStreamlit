from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WellLogs:
    well_id: str
    depth_md: np.ndarray  # (D,)
    curves: dict[str, np.ndarray]  # name -> (D,)


@dataclass(frozen=True)
class IngestedDataset:
    well_id: np.ndarray  # (N,) object
    depth_md: np.ndarray  # (D,) float32
    curve_names: tuple[str, ...]
    curves: np.ndarray  # (N,C,D) float32 (NaNs allowed)

    # Optional production (aligned monthly)
    t: np.ndarray | None  # (T,) float32
    q: np.ndarray | None  # (N,3,T) float32 (NaNs allowed)
    stream_names: tuple[str, ...] = ("oil", "gas", "water")

