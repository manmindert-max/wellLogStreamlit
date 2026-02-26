from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from welllogsai.data.synthetic import SyntheticDataset
from welllogsai.experiment.splits import make_train_val_split
from welllogsai.models.cnn_param import CnnParamModel
from welllogsai.train.torch_data import TorchWellLogDataset, make_normalizer


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 7
    batch_size: int = 32
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 64
    dropout_p: float = 0.1
    device: str = "cpu"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_cnn_param_model(
    ds: SyntheticDataset,
    *,
    train_frac: float = 0.8,
    split_seed: int | None = None,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
    config: TrainConfig = TrainConfig(),
) -> dict[str, object]:
    _set_seed(int(config.seed))

    n = int(ds.well_id.size)
    if train_idx is None or val_idx is None:
        split_seed_final = int(config.seed if split_seed is None else split_seed)
        train_idx, val_idx = make_train_val_split(n=n, train_frac=float(train_frac), seed=split_seed_final)
    else:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)

    normalizer = make_normalizer(ds)
    train_ds = TorchWellLogDataset(ds, train_idx, normalizer)
    val_ds = TorchWellLogDataset(ds, val_idx, normalizer)

    train_loader = DataLoader(train_ds, batch_size=int(config.batch_size), shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=int(config.batch_size), shuffle=False, drop_last=False)

    device = torch.device(config.device)
    model = CnnParamModel(
        n_curves=ds.curves.shape[1],
        n_streams=len(ds.stream_names),
        width=int(config.width),
        dropout_p=float(config.dropout_p),
    )
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(config.lr), weight_decay=float(config.weight_decay))
    loss_fn = torch.nn.MSELoss()

    history: list[dict[str, float]] = []

    def loss_params(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        qi_p, di_p, b_p = pred[..., 0], pred[..., 1], pred[..., 2]
        qi_y, di_y, b_y = y[..., 0], y[..., 1], y[..., 2]

        qi_p_l = torch.log(torch.clamp(qi_p, min=1e-6))
        di_p_l = torch.log(torch.clamp(di_p, min=1e-6))
        qi_y_l = torch.log(torch.clamp(qi_y, min=1e-6))
        di_y_l = torch.log(torch.clamp(di_y, min=1e-6))
        return loss_fn(torch.stack([qi_p_l, di_p_l, b_p], dim=-1), torch.stack([qi_y_l, di_y_l, b_y], dim=-1))

    for epoch in range(int(config.epochs)):
        model.train()
        train_loss = 0.0
        train_count = 0
        for x, y in train_loader:
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.float32)

            pred = model(x)
            loss = loss_params(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            train_loss += float(loss.item()) * x.shape[0]
            train_count += int(x.shape[0])

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device=device, dtype=torch.float32)
                y = y.to(device=device, dtype=torch.float32)
                pred = model(x)
                loss = loss_params(pred, y)
                val_loss += float(loss.item()) * x.shape[0]
                val_count += int(x.shape[0])

        row = {
            "epoch": float(epoch + 1),
            "train_mse": float(train_loss / max(1, train_count)),
            "val_mse": float(val_loss / max(1, val_count)),
        }
        history.append(row)

    return {
        "model": model,
        "normalizer": normalizer,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "history": history,
    }
