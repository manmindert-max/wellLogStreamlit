from __future__ import annotations

import torch


def arps_rate_torch(t: torch.Tensor, qi: torch.Tensor, di: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if t.ndim != 1:
        raise ValueError("t must be 1D (T,)")

    t_b = t.view(*([1] * qi.ndim), -1)
    qi_b = qi.unsqueeze(-1)
    di_b = di.unsqueeze(-1)
    b_b = b.unsqueeze(-1)

    eps = torch.tensor(1e-6, dtype=t.dtype, device=t.device)
    exp_mask = torch.isclose(b_b, torch.zeros((), dtype=b_b.dtype, device=b_b.device))
    q_exp = qi_b * torch.exp(-di_b * t_b)

    denom = torch.clamp(1.0 + b_b * di_b * t_b, min=eps)
    b_safe = torch.clamp(b_b, min=eps)
    q_hyp = qi_b / torch.pow(denom, 1.0 / b_safe)

    return torch.where(exp_mask, q_exp, q_hyp)


class ArpsLayer(torch.nn.Module):
    def __init__(self, t: torch.Tensor):
        super().__init__()
        self.register_buffer("t", t.detach().clone())

    def forward(self, qi: torch.Tensor, di: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return arps_rate_torch(self.t, qi, di, b)

