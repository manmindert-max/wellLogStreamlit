from __future__ import annotations

import numpy as np


def make_train_val_split(n: int, train_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < train_frac < 1.0):
        raise ValueError("train_frac must be in (0,1)")
    if n < 2:
        raise ValueError("n must be >= 2")

    idx = np.arange(int(n), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(idx)
    n_train = int(round(float(train_frac) * idx.size))
    n_train = int(np.clip(n_train, 1, idx.size - 1))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]
    return train_idx, val_idx

