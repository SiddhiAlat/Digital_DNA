"""Digital DNA Network: Causal GRU with mid-level multimodal fusion (Section 8.2)."""

from __future__ import annotations

import torch
import torch.nn as nn


class DigitalDNANet(nn.Module):
    """Per-week risk from fused academic / behavioural / engagement streams.

    Exact architecture from Section 8.2 of the Digital DNA specification.
    """

    def __init__(
        self,
        d_acad: int,
        d_beh: int,
        d_eng: int,
        d_static: int,
        enc: int = 32,
        hid: int = 64,
        drop: float = 0.2,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        # BUG-11 FIX: replaced lambda assignment (ruff E731) with a named inner function.
        def _make_encoder(d: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(d, enc), nn.ReLU(), nn.Dropout(drop))

        self.e_acad = _make_encoder(d_acad)
        self.e_beh = _make_encoder(d_beh)
        self.e_eng = _make_encoder(d_eng)
        self.e_static = nn.Sequential(nn.Linear(d_static, enc), nn.ReLU())
        self.gru = nn.GRU(enc * 4, hid, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hid, 1))
        self.modality_dropout = modality_dropout

    def _md(self, z: torch.Tensor) -> torch.Tensor:
        """Randomly blank a whole modality in training (modality dropout)."""
        if self.training and self.modality_dropout > 0:
            keep = (torch.rand(z.size(0), 1, 1, device=z.device) > self.modality_dropout).float()
            return z * keep
        return z

    def forward(
        self,
        x_acad: torch.Tensor,
        x_beh: torch.Tensor,
        x_eng: torch.Tensor,
        x_static: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x_acad: (B, T, d_acad)
            x_beh: (B, T, d_beh)
            x_eng: (B, T, d_eng)
            x_static: (B, d_static)

        Returns:
            logits: (B, T)
            embeddings: (B, T, hid) — learned Digital DNA embedding trajectory
        """
        T = x_acad.size(1)
        s = self.e_static(x_static).unsqueeze(1).expand(-1, T, -1)
        z = torch.cat(
            [
                self._md(self.e_acad(x_acad)),
                self._md(self.e_beh(x_beh)),
                self._md(self.e_eng(x_eng)),
                s,
            ],
            dim=-1,
        )
        h, _ = self.gru(z)  # (B, T, hid) <- learned "Digital DNA embedding"
        return self.head(h).squeeze(-1), h  # logits (B, T), embeddings (B, T, hid)
