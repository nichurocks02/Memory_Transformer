# src/mrt/layers/critic_head.py
"""
Small MLP that predicts p(rewrite) ∈ (0,1) from the
mean pooled scratch-pad embedding.
"""

import torch.nn as nn
import torch

class CriticHead(nn.Module):
    def __init__(self, hidden: int, inner: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, inner, bias=False),
            nn.SiLU(),
            nn.Linear(inner, 1, bias=False)
        )

    def forward(self, pad_states: torch.Tensor) -> torch.Tensor:
        """
        pad_states : [B, N_pad, d]
        Returns     : [B, 1]  probability BEFORE sigmoid
        """
        pooled = pad_states.mean(dim=1)       # [B, d]
        return self.net(pooled)               # logits
