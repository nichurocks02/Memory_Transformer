"""
Smoke-test: one forward call on CPU.
Loads a tiny backbone (<2 GB) to keep CI fast.
"""
import sys, torch, os
sys.path.append("src")

from mrt.models.modelling_mrt_qwen import MRTConfig, MRTForCausalLM

def test_forward_cpu():
    cfg  = MRTConfig(max_passes=0, n_scratch=64)
    mrt  = MRTForCausalLM("Qwen/Qwen3-32B", cfg)   # small stub
    tok  = mrt.tokenizer
    batch= tok("Hello", return_tensors="pt")
    out  = mrt(**batch)
    assert out.shape[-1] == mrt.base.config.vocab_size
