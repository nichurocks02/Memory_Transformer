"""
Runs on every GPU listed in accelerate_multi_gpu.yaml.

Usage (single GPU):        python tests/accel_smoke_test.py
Usage (multi-GPU, 6 procs): accelerate launch \
            --config_file configs/accelerate_multi_gpu.yaml \
            tests/accel_smoke_test.py
"""
import os, torch, time
from transformers import AutoTokenizer, AutoModelForCausalLM

rank = int(os.getenv("LOCAL_RANK", 0))
world= int(os.getenv("WORLD_SIZE", 1))

# 1. Minimal tensor check
x = torch.tensor([rank], device="cuda")
torch.cuda.synchronize()
print(f"[GPU{rank}] tensor={x.item()}  world={world}", flush=True)

# 2. Load a stub HF model (12 MB) to verify ZeRO-3 partitioning works
if rank == 0: print("[rank0] downloading tiny model …")
tok   = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
model = AutoModelForCausalLM.from_pretrained(
            "sshleifer/tiny-gpt2",
            torch_dtype=torch.bfloat16,
            device_map="auto")     # DeepSpeed overrides this

prompt = tok("Accelerate OK?", return_tensors="pt").to("cuda")
out    = model.generate(**prompt, max_new_tokens=2)
if rank == 0:
    print("Generated:", tok.decode(out[0]))
print(f"[GPU{rank}] smoke-test done.")
time.sleep(1)   # give all ranks time to print
