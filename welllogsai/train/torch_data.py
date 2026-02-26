from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from welllogsai.data.synthetic import SyntheticDataset


@dataclass(frozen=True)
class Normalizer:
    curve_names: tuple[str, ...]
    mean: np.ndarray  # (C,)
    std: np.ndarray  # (C,)

    def transform(self, curves: np.ndarray) -> np.ndarray:
        """
        curves: (..., C, D)
        """
        x = curves.astype(np.float32, copy=True)
        for i, name in enumerate(self.curve_names):
            if name.upper() in {"RT", "ILD"}:
                x[..., i, :] = np.log10(np.clip(x[..., i, :], 1e-6, None))
        x = (x - self.mean.reshape((1,) * (x.ndim - 2) + (-1, 1))) / (
            self.std.reshape((1,) * (x.ndim - 2) + (-1, 1)) + 1e-6
        )
        # Replace missing values with 0 after normalization
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x.astype(np.float32)


def make_normalizer(ds: SyntheticDataset) -> Normalizer:
    x = ds.curves.astype(np.float32, copy=True)
    for i, name in enumerate(ds.curve_names):
        if name.upper() in {"RT", "ILD"}:
            x[:, i, :] = np.log10(np.clip(x[:, i, :], 1e-6, None))
    mean = np.nanmean(x, axis=(0, 2))
    std = np.nanstd(x, axis=(0, 2)) + 1e-6
    return Normalizer(curve_names=ds.curve_names, mean=mean.astype(np.float32), std=std.astype(np.float32))


class TorchWellLogDataset(Dataset):
    def __init__(self, ds: SyntheticDataset, indices: np.ndarray, normalizer: Normalizer):
        self.ds = ds
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalizer = normalizer

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = int(self.indices[idx])
        x = self.normalizer.transform(self.ds.curves[i : i + 1])[0]  # (C,D)
        y = self.ds.decline_params[i]  # (S,3)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
