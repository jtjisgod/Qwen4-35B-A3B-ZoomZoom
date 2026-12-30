"""Merge LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA (lm_head, rank 37, scale 1.0)
into the pi-adapted merged shadow cache. lm_head is BF16 [248320, 2048] in
model-00010-of-00011.safetensors, which we already rewrote for pi-adapted —
load it, add the delta, write back in place."""
import json
import os

import torch
from safetensors.torch import load_file, save_file

HOME = os.path.expanduser("~")
SNAP = os.path.join(HOME, "qwen4-cache-pi/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots",
                    "7d83fac3c8f038eebf69d6373e332853fb5001a7")
ADAPTER = os.path.join(HOME, "lpf_peft.safetensors")
SHARD = "model-00010-of-00011.safetensors"
SCALE = 1.0  # alpha = rank = 37

ad = load_file(ADAPTER)
A = ad["base_model.model.lm_head.lora_A.weight"]      # [37, 2048]
B = ad["base_model.model.lm_head.lora_B.weight"]      # [248320, 37]
delta = (B.float() @ A.float()) * SCALE               # [248320, 2048]
print("delta norm", delta.norm().item(), "rms", delta.pow(2).mean().sqrt().item(),
      "max", delta.abs().max().item())

p = os.path.join(SNAP, SHARD)
sd = load_file(p)
W = sd["lm_head.weight"]
assert tuple(W.shape) == delta.shape, (W.shape, delta.shape)
Wn = (W.float() + delta).to(torch.bfloat16)
# sanity: rows of the delta should be ~zero for untouched languages (en, code rows sampled)
row_norms = delta.norm(dim=1)
print("delta row-norm median", row_norms.median().item(), "p90", row_norms.quantile(0.9).item())
sd["lm_head.weight"] = Wn
tmp = p + ".tmp"
save_file(sd, tmp)
os.replace(tmp, p)
print("wrote", p, round(os.path.getsize(p) / 2**30, 2), "GiB")
print("MERGE DONE")
