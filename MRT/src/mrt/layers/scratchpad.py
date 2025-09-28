# src/mrt/layers/scratchpad.py
"""
Learnable scratch-pad token bank.
Each forward() simply appends the pad to the batch.
"""

import torch, torch.nn as nn

class ScratchPad(nn.Module):
    def __init__(self, n_tokens: int, hidden: int):
        super().__init__()
        # shape: [1, N_pad, d]
        self.pad = nn.Parameter(torch.zeros(1, n_tokens, hidden))
        nn.init.normal_(self.pad, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Args
        ----
        hidden : [B, T, d]  original sequence hidden states
        Returns
        -------
        out    : [B, T+N_pad, d]
        """
        B = hidden.size(0)
        return torch.cat([hidden, self.pad.expand(B, -1, -1)], dim=1)
