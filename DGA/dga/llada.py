"""LLaDA-8B-Instruct loading, LoRA adapters and masked-diffusion sampling.

The sampler follows the official LLaDA / d1 semi-autoregressive procedure: the completion is split into
blocks of `block_length` tokens, each block is denoised in `steps // num_blocks` steps, and at every step
the `k` most confident (low-confidence remasking) predicted tokens of the current block are committed.
"""

import math

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"
MASK_ID = 126336
# LoRA targets used by d1 (diffu-GRPO). In LLaDA only q/k/v/up_proj exist among d1's list
# ["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"], so these four are what d1 adapts.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "up_proj"]


def load_tokenizer(model_id=MODEL_ID):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_id=MODEL_ID, device="cuda"):
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    return model.to(device)


def lora_config(r, alpha, dropout):
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, bias="none")


def attach_adapters(model, adapters):
    """Wrap `model` with one or more named LoRA adapters. `adapters` maps name -> LoraConfig."""
    names = list(adapters)
    peft_model = get_peft_model(model, adapters[names[0]], adapter_name=names[0])
    for name in names[1:]:
        peft_model.add_adapter(name, adapters[name])
    peft_model.set_adapter(names[0])
    return peft_model


def set_gradient_checkpointing(model, enabled):
    from importlib import import_module

    llada_model = model.get_base_model().model if hasattr(model, "get_base_model") else model.model
    cfg_mod = import_module(type(llada_model.config).__module__)
    strategy = cfg_mod.ActivationCheckpointingStrategy.whole_layer if enabled else None
    llada_model.set_activation_checkpointing(strategy)


def num_transfer_tokens(mask_index, steps):
    """Number of tokens to unmask at each of `steps` steps (LLaDA's linear schedule)."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    out = base.expand(-1, steps).clone()
    out[torch.arange(steps, device=mask_index.device).unsqueeze(0) < remainder] += 1
    return out


@torch.no_grad()
def generate(model, prompt_ids, gen_length=256, steps=128, block_length=32, temperature=0.0, mask_id=MASK_ID):
    """LLaDA semi-autoregressive sampling with low-confidence remasking.

    prompt_ids: (B, P) left-padded prompts. Returns (B, P + gen_length) token ids.
    With temperature > 0 tokens are drawn with the Gumbel-max trick in float64 (as recommended by LLaDA);
    the confidence used for remasking is the (temperature-free) softmax probability of the drawn token.
    Softmax / sampling is only evaluated on the current block: earlier blocks and the prompt contain no
    mask tokens and later blocks are excluded from selection, so this is identical to the reference code.
    """
    bsz, plen = prompt_ids.shape
    x = torch.full((bsz, plen + gen_length), mask_id, dtype=torch.long, device=prompt_ids.device)
    x[:, :plen] = prompt_ids
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks
    for b in range(num_blocks):
        s, e = plen + b * block_length, plen + (b + 1) * block_length
        n_transfer = num_transfer_tokens(x[:, s:e] == mask_id, steps_per_block)
        for i in range(steps_per_block):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).logits[:, s:e]
            block = x[:, s:e]  # view: in-place writes below update x
            block_mask = block == mask_id
            if temperature > 0:
                u = torch.rand(logits.shape, dtype=torch.float64, device=logits.device)
                gumbel = -torch.log(-torch.log(u))
                x0 = torch.argmax(logits.double() / temperature + gumbel, dim=-1)
            else:
                x0 = torch.argmax(logits, dim=-1)
            p = F.softmax(logits.float(), dim=-1)
            conf = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
            conf = torch.where(block_mask, conf, -math.inf)
            for j in range(bsz):
                k = int(n_transfer[j, i])
                if k > 0:
                    idx = torch.topk(conf[j], k=k).indices
                    block[j, idx] = x0[j, idx]
    return x


def completion_mask(completion_ids, eos_id):
    """1 for tokens up to and including the first EOS, 0 afterwards (as in d1)."""
    is_eos = completion_ids == eos_id
    L = completion_ids.size(1)
    eos_idx = torch.where(is_eos.any(1), is_eos.int().argmax(1), torch.full_like(is_eos[:, 0], L, dtype=torch.long))
    return (torch.arange(L, device=completion_ids.device).unsqueeze(0) <= eos_idx.unsqueeze(1)).long()
