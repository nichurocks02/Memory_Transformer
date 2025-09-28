# gpu_select.py
import pynvml, os, torch
pynvml.nvmlInit()
free_gpus = []
for idx in range(torch.cuda.device_count()):
    h = pynvml.nvmlDeviceGetHandleByIndex(idx)
    meminfo = pynvml.nvmlDeviceGetMemoryInfo(h)
    free_gbps = meminfo.free / 1024**3          # GiB
    if free_gbps > 170:                         # ≈ totally idle B200
        free_gpus.append(idx)
print("Idle GPUs:", free_gpus)
