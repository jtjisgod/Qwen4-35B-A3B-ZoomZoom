"""Merge Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA (r=16, alpha=16, scale 1.0, 190
attention tensors) into the shadow cache on top of pi-adapted + LPFchan lm_head.
BF16 delta add, in place, per shard."""
import json
import os

import torch
from safetensors.torch import load_file, save_file

HOME = os.path.expanduser("~")
SNAP = os.path.join(HOME, "qwen4-cache-pi/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots",
                    "7d83fac3c8f038eebf69d6373e332853fb5001a7")
ADAPTER = os.path.join(HOME, "bagu_adapter.safetensors")
SCALE = 1.0  # alpha = r = 16, no rslora

ad = load_file(ADAPTER)
print("adapter tensors:", len(ad))

# group lora_A/B pairs by base proj key
pairs = {}
for k in ad.keys():
    if k.endswith(".lora_A.weight"):
        base = k[: -len(".lora_A.weight")]
        pairs.setdefault(base, {})["A"] = (k, ad[k])
for k in ad.keys():
    if k.endswith(".lora_B.weight"):
        base = k[: -len(".lora_B.weight")]
        pairs.setdefault(base, {})["B"] = (k, ad[k])

idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))["weight_map"]
shards = {}
for base, ab in pairs.items():
    assert "A" in ab and "B" in ab, base
    full = base.replace("base_model.model.", "") + ".weight"
    assert full in idx, full
    shards.setdefault(idx[full], []).append((full, base))

print("shards:", len(shards), "| merges:", sum(len(v) for v in shards.values()))

for shard, items in sorted(shards.items()):
    p = os.path.join(SNAP, shard)
    sd = load_file(p)
    for full, base in sorted(items):
        A = ab = None
        ab = pairs[base]
        A = ab["A"][1].float()
        B = ab["B"][1].float()
        W = sd[full]
        delta = (B @ A) * SCALE
        assert tuple(W.shape) == delta.shape, (full, W.shape, delta.shape)
        sd[full] = (W.float() + delta).to(torch.bfloat16)
    tmp = p + ".tmp"
    save_file(sd, tmp)
    os.replace(tmp, p)
    del sd
    print("merged", shard, len(items), "tensors", flush=True)

print("MERGE DONE")
