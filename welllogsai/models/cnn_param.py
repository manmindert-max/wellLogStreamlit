from __future__ import annotations

import torch


class CnnParamModel(torch.nn.Module):
    """
    Simple 1D CNN encoder over depth-sampled well logs that predicts Arps parameters
    for each stream: (qi, Di, b).
    """

    def __init__(self, n_curves: int, n_streams: int, width: int = 64, dropout_p: float = 0.1):
        super().__init__()
        self.n_streams = int(n_streams)
        self.dropout_p = float(dropout_p)

        self.encoder = torch.nn.Sequential(
            torch.nn.Conv1d(n_curves, width, kernel_size=9, padding=4),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=self.dropout_p),
            torch.nn.Conv1d(width, width, kernel_size=7, padding=3),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=self.dropout_p),
            torch.nn.Conv1d(width, width, kernel_size=5, padding=2),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool1d(1),
        )
        self.head = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(width, width),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=self.dropout_p),
            torch.nn.Linear(width, self.n_streams * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, D)
        returns params: (B, S, 3) with constraints:
          - qi > 0
          - Di > 0
          - 0 <= b <= 1.5
        """
        h = self.encoder(x)
        raw = self.head(h).view(x.shape[0], self.n_streams, 3)

        # Clamp to realistic ranges for stability (synthetic defaults):
        # qi roughly [10, ~5000+] => log ~ [2.3, 8.5]; allow some headroom.
        # Di roughly [0.003, 0.35] => log ~ [-5.8, -1.0]; allow some headroom.
        log_qi = torch.clamp(raw[..., 0], min=0.0, max=10.0)
        log_di = torch.clamp(raw[..., 1], min=-8.0, max=0.0)
        b_raw = raw[..., 2]

        qi = torch.exp(log_qi)
        di = torch.exp(log_di)
        b = 1.5 * torch.sigmoid(b_raw)

        return torch.stack([qi, di, b], dim=-1)
