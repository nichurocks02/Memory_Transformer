# src/mrt/layers/critic_gate.py
"""
Implements the probabilistic halting-gate used by MRT.
Straight-through estimator allows gradients to flow.
"""

import torch
import torch.nn.functional as F

class CriticGate(torch.autograd.Function):
    """
    Forward:   hard decision (0/1) with tau threshold.
    Backward:  identity (STE).
    """

    @staticmethod
    def forward(ctx, p: torch.Tensor, tau: float):
        ctx.save_for_backward(p)
        ctx.tau = tau
        return (p >= tau).float()   # 0 or 1

    @staticmethod
    def backward(ctx, grad_out):
        (p,) = ctx.saved_tensors
        # derivative of sigmoid ≈ gate for STE
        grad_in = grad_out * torch.sigmoid(p) * (1 - torch.sigmoid(p))
        return grad_in, None  # tau has no grad
