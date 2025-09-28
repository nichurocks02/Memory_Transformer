from datasets import load_dataset
import warnings

def _safe_load(name, config=None, split="train"):
    try:
        ds = load_dataset(name, config, split=split)
        if len(ds) == 0:
            warnings.warn(f"Loaded dataset {name} (config='{config}') but empty for split '{split}'.")
            return None
        return ds
    except Exception as e:
        who = f"'{name}'" + (f" config='{config}'" if config else "")
        warnings.warn(f"Could not load dataset {who}: {e}")
        return None

def iter_prompts():
    # 1) Math & Logic (gsm8k) ~374 prompts in 5% slice
    ds = _safe_load("gsm8k", "main", split="train[:50%]")
    if ds:
        for row in ds:
            yield ("math", row["question"])

    # 2) Academic (MMLU) - Use 'all' config for full domain coverage (~5,800 prompts)
    ds = _safe_load("cais/mmlu", "all", split="test")
    if ds:
        for row in ds:
            yield ("mmlu", row["question"])

    # You can add other datasets here if desired and available
