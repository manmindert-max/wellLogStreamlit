from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from welllogsai.train.torch_data import Normalizer


@dataclass(frozen=True)
class McParamsResult:
    params_samples: np.ndarray  # (K, E, S, 3)
    params_p10: np.ndarray  # (E, S, 3)
    params_p50: np.ndarray  # (E, S, 3)
    params_p90: np.ndarray  # (E, S, 3)


def _enable_dropout(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


def predict_params_mc_dropout(
    model: torch.nn.Module,
    normalizer: Normalizer,
    curves: np.ndarray,
    *,
    n_samples: int = 50,
    batch_size: int = 64,
    device: str = "cpu",
) -> McParamsResult:
    """
    Returns samples and parameter quantiles for (qi, Di, b).

    curves: (E, C, D)
    """
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")

    device_t = torch.device(device)
    x_np = normalizer.transform(curves)
    x = torch.from_numpy(x_np).to(device=device_t, dtype=torch.float32)

    model = model.to(device_t)
    model.eval()
    _enable_dropout(model)

    K = int(n_samples)
    E = int(x.shape[0])

    samples: list[np.ndarray] = []
    with torch.no_grad():
        for k in range(K):
            preds = []
            for start in range(0, E, int(batch_size)):
                xb = x[start : start + int(batch_size)]
                pb = model(xb).detach().cpu().numpy().astype(np.float32)
                preds.append(pb)
            samples.append(np.concatenate(preds, axis=0))

    params_samples = np.stack(samples, axis=0)  # (K,E,S,3)
    params_p10 = np.quantile(params_samples, 0.10, axis=0).astype(np.float32)
    params_p50 = np.quantile(params_samples, 0.50, axis=0).astype(np.float32)
    params_p90 = np.quantile(params_samples, 0.90, axis=0).astype(np.float32)

    return McParamsResult(
        params_samples=params_samples,
        params_p10=params_p10,
        params_p50=params_p50,
        params_p90=params_p90,
    )

