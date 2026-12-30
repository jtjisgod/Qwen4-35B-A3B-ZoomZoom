# merge/ — LoRA stack merge scripts

Run **in this order** against a copy of the RadixArk NVFP4 snapshot. All three are idempotent
per-target: each verifies tensor shapes and BF16 dtype before writing, adds the LoRA delta in
float32, rounds once to BF16, and writes the shard back in place.

The scripts operate on a **shadow HF cache** (`~/qwen4-cache-pi`) hardlink-cloned from the real
one, so the pristine checkpoint in `~/.cache/huggingface` stays servable and the delta is
reversible (re-clone the snapshot, or re-apply merges to a fresh clone).

Tensor overlap between the adapters is zero (verified):

| Script | Adapter | Rank/α | Weights |
|---|---|---|---|
| `merge_pi_lora.py` | [harness-hub/Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) | 32/64 | 40× `self_attn` q/k/v/o, layers 3,7,…,39 |
| `merge_lpf.py` | [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | 37/37 | 1× `lm_head` |
| `merge_bagu.py` | [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) | 16/16 | 190× `self_attn` + GDN `in_proj_*`/`out_proj`, layers 0–39 |

```bash
pip install safetensors torch   # a CPU torch is enough; the Hibana venv works too

# the pi script creates ~/qwen4-cache-pi (hardlink clone) and needs the adapter at
# ~/pi_adapted.safetensors; the other two need ~/lpf_peft.safetensors and
# ~/bagu_adapter.safetensors respectively (download from the HF links above)
python merge/merge_pi_lora.py
python merge/merge_lpf.py
python merge/merge_bagu.py
```

Then point Hibana at the shadow cache (already set in `tools/hibana-fast.env`):

```ini
HIBANA_HF_CACHE=~/qwen4-cache-pi
HIBANA_SSD_DIR=~/.local/share/hibana/ssd-pi   # fresh SSD epoch for the new weights
```

Hibana stores the snapshot's weight identity (size+mtime hash) in its SSD prefix-cache keys,
so even without a separate SSD directory the changed weights cannot restore the old cache;
a separate directory just keeps the two epochs on disk.

Rollback: `HIBANA_HF_CACHE` unset (upstream config) serves the pristine checkpoint; the merged
shadow cache can be deleted without touching anything else.
