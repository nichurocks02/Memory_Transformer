#!/usr/bin/env python
"""
load_models.py
Loads the two foundation checkpoints to verify GPU placement
and prints VRAM usage plus a 2-token test completion.

Usage:
    # MUST have exported PYTHONPATH so 'mrt' is importable
    PYTHONPATH=$PWD/src python scripts/load_models.py
"""
import os, torch
from mrt.utils.model_loader import load_model
from mrt.utils import gpu_selection

def pretty_mem(idx):
    mb = torch.cuda.memory_allocated(idx) / 1e9
    return f"{mb:.1f} GB"

def print_cache_path(model_name):
    """Optional: show where Hugging Face has cached the model."""
    from transformers.utils.hub import cached_file
    try:
        path = cached_file(model_name, "config.json")
        print(f"✓ Model '{model_name}' already cached at:\n   {path}")
    except Exception as e:
        print(f"Warning: Could not verify cache for {model_name}: {e}")


def main():
    # ── pick two GPUs  (0 for Qwen, 1 for Llama)
    qwen_gpu, llama_gpu = 0, 1
    print(f"➡️  Loading Qwen 3-32B on GPU{qwen_gpu}")
    print_cache_path("Qwen/Qwen3-32B")
    tok_q, qwen = load_model("Qwen/Qwen3-32B", device=f"cuda:{qwen_gpu}")
    print("   VRAM after load:", pretty_mem(qwen_gpu))

    print(f"➡️  Loading Llama-3-70B on GPU{llama_gpu}")
    tok_l, llama = load_model("meta-llama/Meta-Llama-3-70B",
                              device=f"cuda:{llama_gpu}")
    print("   VRAM after load:", pretty_mem(llama_gpu))

    # ── Quick sanity check for Qwen
    print("🧪 Generating 2 tokens from Qwen...")
    test = tok_q("Hello, I'm MRT.", return_tensors="pt").to(f"cuda:{qwen_gpu}")
    out = qwen.generate(**test, max_new_tokens=2)
    print("Qwen says:", tok_q.decode(out[0]))

    # ── Optional: sanity check Llama too
    print("🧪 Generating 2 tokens from Llama...")
    test_l = tok_l("This model can critique:", return_tensors="pt").to(f"cuda:{llama_gpu}")
    out_l = llama.generate(**test_l, max_new_tokens=2)
    print("Llama says:", tok_l.decode(out_l[0]))

if __name__ == "__main__":
    main()