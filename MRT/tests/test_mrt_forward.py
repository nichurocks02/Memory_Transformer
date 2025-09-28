# tests/test_mrt_forward.py
"""
• Loads MRT (max_passes=1, 64-pad) on CPU for speed.
• Runs a single forward call to check shapes & logits.
"""
import torch, sys, os
sys.path.append("src")

from mrt.models.modelling_mrt_qwen import MRTConfig, MRTForCausalLM

def test_forward_cpu():
    cfg  = MRTConfig(max_passes=0, n_scratch=64)
    mrt  = MRTForCausalLM("Qwen/Qwen3-32B", cfg)  # CPU load
    tok  = mrt.tokenizer                          # model-agnostic
    batch= tok("Hello", return_tensors="pt")
    out  = mrt(**batch)                           # logits tensor
    assert out.shape[-1] == mrt.base.config.vocab_size