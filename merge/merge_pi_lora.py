"""Merge harness-hub/Qwen4-35B-A3B-pi-adapted LoRA into the RadixArk NVFP4 checkpoint
in a shadow HF cache (hardlinked), leaving the original cache untouched."""
import json
import os

import torch
from safetensors.torch import load_file, save_file

HOME = os.path.expanduser("~")
ORIG_HUB = os.path.join(HOME, ".cache/huggingface/hub")
SHADOW_HUB = os.path.join(HOME, "qwen4-cache-pi/hub")
ADAPTER = os.path.join(HOME, "pi_adapted.safetensors")
REV = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
KEY = "models--RadixArk--Qwen4-35B-A3B-NVFP4"
DRAFT_KEY = "models--RadixArk--Qwen4-35B-A3B-Dflash2"
ALPHA, R = 64.0, 32
SCALE = ALPHA / R

os.makedirs(SHADOW_HUB, exist_ok=True)
for k in (KEY, DRAFT_KEY):
    dst = os.path.join(SHADOW_HUB, k)
    if not os.path.exists(dst):
        rc = os.system(f"cp -al '{os.path.join(ORIG_HUB, k)}' '{dst}'")
        assert rc == 0, f"cp -al failed for {k}"
        print("linked", k)

ad = load_file(ADAPTER)
print("adapter tensors:", len(ad))

snap = os.path.join(SHADOW_HUB, KEY, "snapshots", REV)
idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]

targets = {}
for ak in ad:
    if not ak.endswith(".lora_A.weight"):
        continue
    base = ak[: -len(".lora_A.weight")]
    wk = base.replace("base_model.model.", "") + ".weight"
    assert wk in idx, f"missing checkpoint tensor {wk}"
    targets.setdefault(idx[wk], {})[wk] = (ak, base + ".lora_B.weight")
print("shards to patch:", len(targets), "tensors:", sum(len(v) for v in targets.values()))

for shard, m in sorted(targets.items()):
    p = os.path.join(snap, shard)
    print("loading", shard, len(m), "merges")
    sd = load_file(p)  # follows the snapshot symlink to the original blob
    for wk, (ak, bk) in sorted(m.items()):
        W = sd[wk]
        A, B = ad[ak], ad[bk]
        assert tuple(A.shape) == (R, W.shape[1]), (wk, W.shape, A.shape)
        assert tuple(B.shape) == (W.shape[0], R), (wk, W.shape, B.shape)
        delta = (B.float() @ A.float()) * SCALE
        Wn = (W.float() + delta).to(torch.bfloat16)
        print(f"  {wk}: Wnorm={W.float().norm().item():.2f} dnorm={delta.norm().item():.2f} "
              f"dmax={delta.abs().max().item():.3f} dtype={Wn.dtype}")
        sd[wk] = Wn
    tmp = p + ".tmp"
    save_file(sd, tmp)
    os.replace(tmp, p)  # replaces the symlink with the merged file
    n = os.path.getsize(p)
    del sd
    print("wrote", shard, round(n / 2**30, 2), "GiB", "islink=", os.path.islink(p))

print("MERGE DONE")
