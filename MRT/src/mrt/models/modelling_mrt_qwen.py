# src/mrt/models/modeling_mrt_qwen.py
"""
Meta-Reasoning Transformer wrapper around Qwen-3-32B.
"""

import torch, torch.nn as nn
from transformers import AutoModelForCausalLM, PretrainedConfig, AutoTokenizer
from mrt.layers import ScratchPad, CriticHead, CriticGate


def _find_block_list(base):
    """
    Return the list/ModuleList that holds the transformer layers
    for any HF causal model family.
    """
    candidates = [
        ["transformer", "h"],            # GPT-J, GPT-NeoX
        ["model", "layers"],             # Qwen, Mistral, ChatGLM3
        ["gpt_neox", "layers"],          # StableLM
        ["decoder", "layers"],           # OPT
    ]
    for path in candidates:
        obj = base
        ok  = True
        for p in path:
            if hasattr(obj, p):
                obj = getattr(obj, p)
            else:
                ok = False; break
        if ok and isinstance(obj, (list, torch.nn.ModuleList)):
            return obj
    raise AttributeError("Cannot locate transformer block list in model.")

def _get_last_hidden(model, input_ids, **kw):
    """
    Returns final hidden state [B,T,d] for any HF causal model.

    • If model has .model attribute (Qwen, Mistral, Falcon) call it.
    • Else call the top-level model but request hidden_states.
    """
    kw = dict(kw)                       # shallow copy
    kw["output_hidden_states"] = True

    if hasattr(model, "model"):         # Qwen / Mistral / Falcon
        out = model.model(input_ids, **kw)
    else:                               # Llama / GPT-NeoX / OPT
        out = model(input_ids, **kw)

    return out.hidden_states[-1]        # final layers

def _dtype_of(model):
    """Return the dtype of the backbone’s first parameter."""
    return next(model.parameters()).dtype


class MRTConfig(PretrainedConfig):
    model_type = "mrt_qwen"
    def __init__(self,
                 n_scratch=64,
                 critic_hidden=2048,
                 gate_tau=0.4,
                 max_passes=1,
                 K_repair=8,  # top-K shared blocks
                 **kwargs):
        super().__init__(**kwargs)
        self.n_scratch = n_scratch
        self.critic_hidden = critic_hidden
        self.gate_tau = gate_tau
        self.max_passes = max_passes
        self.K_repair = K_repair

class MRTForCausalLM(nn.Module):
    """
    Wrapper that turns ANY HuggingFace decoder-only model into a
    Meta-Reasoning Transformer (MRT) with:
      • learnable scratch-pad tokens,
      • critic-probability head,
      • optional repair pass using weight-tied top-K blocks.
    """
    def __init__(self, base_id: str, cfg: MRTConfig):
        super().__init__()
        self.cfg = cfg

        #  load backbone – use float32 on CPUs, bf16/float16 on GPUs
        want_dtype = torch.float32 if not torch.cuda.is_available() else torch.bfloat16
        #   Load backbone weights (frozen or trainable via LoRA)
        self.base  = AutoModelForCausalLM.from_pretrained(base_id,
                       torch_dtype=want_dtype, device_map=None)

        #  Attach tokenizer so every MRT instance exposes .tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_id, use_fast=False)

        #   New learnable modules
        d        = self.base.config.hidden_size
        base_dt  = _dtype_of(self.base)       # bf16 or f32
        self.scratch = ScratchPad(cfg.n_scratch, d).to(base_dt)
        self.critic  = CriticHead(d, cfg.critic_hidden).to(base_dt)

        #   Re-enter (weight-tied) top-K layers for one repair pass
        blocks = _find_block_list(self.base)        # model-agnostic
        self.delta_blocks = nn.ModuleList(
            blocks[-cfg.K_repair:])                 # ≈ top 8

        #   Re-use original LM head for logits
        self.lm_head = self.base.lm_head            # tied weights
        self.epsilon = 1e-2                         # halting eps

    def forward(self, input_ids, **kw):
        hidden = _get_last_hidden(self.base, input_ids, **kw) # [B,T,d] # draft
        hidden = hidden.to(self.scratch.pad.dtype) 
        hidden = self.scratch(hidden)                         # +pad

        for _ in range(self.cfg.max_passes):
            pad_states = hidden[:, -self.cfg.n_scratch:]      # B,N,d
            p = torch.sigmoid(self.critic(pad_states))        # B,1
            gate = CriticGate.apply(p, self.cfg.gate_tau)     # STE
            if gate.max() < 0.5:                              # all good
                break
            # repair only samples where gate==1
            mask = gate.view(-1, 1, 1)
            hidden = mask * self._repair(hidden) + (1-mask) * hidden

        return self.lm_head(hidden)

    def _repair(self, h):
        """
        Runs the top-K weight-tied blocks one extra time.
        Works for Qwen-3 (needs rotary args) and all other HF models.
        """
        for blk in self.delta_blocks:
            # ---- fast path (Llama, Mistral, Falcon, OPT …) -------------
            try:
                h = blk(h)[0]
                continue
            except (TypeError, ValueError):
                pass

            # ---- Qwen-3 path -------------------------------------------
            try:
                # Qwen blocks accept keyword args like hidden_states=...
                h = blk(
                    hidden_states=h,
                    position_ids=None,       # lets the block create rotary emb
                    attention_mask=None,
                    past_key_value=None,
                    use_cache=False,
                )[0]
            except Exception as e:           # still safe-guard
                raise RuntimeError(
                    f"Block call failed for {blk.__class__.__name__}: {e}"
                ) from e
        return h