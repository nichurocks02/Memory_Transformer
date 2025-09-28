# src/mrt/utils/model_loader.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def load_model(model_name: str,
               device: str = "cuda:0",
               dtype: str = "bf16",
               trust_remote_code: bool = True):
    """
    Load a HuggingFace causal-LM onto a single device.
    dtype: 'bf16' or 'fp16'
    Returns (tokenizer, model).
    """
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_name,
                                        trust_remote_code=trust_remote_code,use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": device},
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code
    )
    model.eval()
    return tok, model
