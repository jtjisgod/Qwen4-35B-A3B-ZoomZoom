# Qwen4-35B-A3B on NVIDIA DGX Spark — Korean-optimized serving stack

One DGX Spark (GB10, 128 GB unified memory) serving **Qwen4-35B-A3B** through the
[Hibana](https://github.com/sharar-project/hibana) speculative engine, tuned for Korean-language
coding-agent workloads: **~220 tok/s prose, ~275 tok/s code, ~200 tok/s sampled agent turns**,
262K context, with three stacked LoRAs that fix Qwen4's language-leak defect and adapt it to the
pi coding agent.

```
                      ┌──────────────────────────────────────────┐
   pi coding agent ──▶│  Hibana engine (fast profile)            │
   Hermes desktop ───▶│  Qwen4-35B-A3B NVFP4 @ 262K ctx          │──▶ 195–275 tok/s
   OpenAI clients ───▶│  3-bit routed experts, DFlash2 spec 12   │    $0/mo, local
                      │  KV pool 2.5M tok (8×256K sessions)      │
                      └──────────────────────────────────────────┘
```

## Results

Output tok/s, single request, GB10 @ driver 580.178.04, Hibana fork `prestonlogan/hibana` @ `4073e1f`,
model `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3`. Median of 3 runs (variance < ±1% on greedy).

| Workload | tok/s | Notes |
|---|---:|---|
| Prose (greedy, T=0) | **218.7** | upsteam recipe reports 158 with the prose profile |
| Prose (sampled, T=1) | **160.9** | recipe: 131 |
| Code (greedy, T=0) | **274.9** | recipe: 175–200 |
| Agent turns (sampled, thinking on) | **225.4** median | recipe: 195.8 |

`tools/check.py` (upstream capability gate): **9/9** — tool calls round-trip, streaming,
image input, thinking on/off, speed gate.

### Quality gates (this build)

| Gate | Result |
|---|---|
| 300-item list copy (T=1.0, 5 runs) | **5/5 exact**, 0 repeat loops |
| Widgets riddle (thinking on) | correct (5) |
| "r" count in strawberry | correct (3) |
| 30K-token prompt summarize | ok, no OOM |
| 4 concurrent 500-tok generations | all ok, 8.0 s wall |
| Korean answers (8 prompts × 2, T=0.7) | 8/16 contain Hanja — **all intentional glosses** (李舜臣, 韓方/漢方 disambiguation), no random script mixing observed |

### Memory safety (GB10 unified memory)

- Hibana's own memory guard: host floor 10 GiB, engine exits before freeze
- `memguard.py` supervisor + `earlyoom` as second layer
- Watchdog (`watch-fast.sh`): restarts on engine failure within ~90 s
  (`HIBANA_EXIT_ON_FAILURE=1`; a CUDA fault under load is the one known crash — see
  [docs/known-issues.md](docs/known-issues.md))
- Peak measured: 95/121 GiB used under serving + 4 concurrent generations; no OOM at
  30K-token prompts or 4-way concurrency. KV pool sized 2.5M tokens = 8 × 256K sessions.

## The three LoRAs (and why they stack)

Qwen4-35B-A3B has a [known multilingual-leak defect](https://github.com/QwenLM/Qwen4/issues/15):
Chinese characters and English words bleed into non-English answers. Three independent LoRAs
attack different weights; we merge all three plus the pi-coding-agent adapter into the NVFP4
checkpoint in place (BF16 delta-add on the BF16 tensors; the NVFP4 experts and trunk are untouched).

| LoRA | Rank | Weights touched | Purpose |
|---|---|---|---|
| [harness-hub/Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) | 32 | 40 tensors: `self_attn` q/k/v/o at layers 3,7,…,39 | −19–33% output tokens, −7–17% tool calls at equal accuracy **under the pi agent** |
| [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) v3.2 | 37 | 1 tensor: `lm_head` | 37 language-detector vectors × token masks; downweights foreign scripts at the output |
| [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) v1.0 | 16 | 190 tensors: all `self_attn` + all GDN `in_proj_qkv/z/a/b`, `out_proj` | trunk-side language consistency |

Tensor overlap between the three: **zero** (verified per-tensor before merging), so they stack.
Measured Korean leak counts (8 history/culture prompts × 2, T=0.7, thinking off): 9/16 → 8/16 with
the full stack — the residual is almost entirely *intentional* Hanja glosses (이순신(李舜臣),
한의학(韓醫學)), which the upstream benchmark's detector also counts as leaks. Random mid-sentence
script switching was not observed in this build.

All merges are reproducible with the scripts in [`merge/`](merge/):
`merge_pi_lora.py` → `merge_lpf.py` → `merge_bagu.py` (run in that order against a copy of the
RadixArk snapshot). Each script verifies shapes and dtype (BF16-only targets) before writing, and
writes a log of the delta norms.

## Repository layout

```
tools/
  hibana-fast.env          # the tuned Hibana config (see below)
  hibana-fast.env.bak-*    # rollback snapshots
  watch-fast.sh            # supervisor: restart on engine failure / /health 503
  check.py                 # upstream capability gate (pinned)
  kotest.py                # Korean leak spot-check
  bench.py                 # throughput bench (4 workloads × 3 runs)
merge/
  merge_pi_lora.py         # pi-adapted → NVFP4 snapshot (shadow cache)
  merge_lpf.py             # LPFchan lm_head → same snapshot
  merge_bagu.py            # Baguvics attention → same snapshot
docs/
  known-issues.md          # the CUDA assert crash, cause + fix we carry
bench/
  bench_result.json        # raw numbers from this machine
```

## Tuned settings (`tools/hibana-fast.env`)

Differences from the upstream `tools/hibana-fast.env` (v1.8.0 "Keep #13" / T197) are marked.
Everything else is upstream's measured default.

```ini
HIBANA_PROFILE=fast
HIBANA_VISION=1
HIBANA_KV_POOL_TOKENS=2500000        # +0.5M vs upstream 2M: 8 × 256K sessions (MemAvailable 27–29 GiB, safe)
HIBANA_HOST_FLOOR_GIB=10
HIBANA_SPEC=12
HIBANA_SPEC_STEP_COST=0.05
HIBANA_DRAFT_PAGES=0
HIBANA_DRAFT_VOCAB=98304             # draft-head vocabulary trim (248K → 98K), exact verification keeps outputs identical
HIBANA_NGRAM_DRAFT=6:15
HIBANA_DRAFT_FAST=1
HIBANA_DRAFT_KV_BATCH=1
HIBANA_ACCEPT_SOFT=0                 # exact sampled verification (soft acceptance degraded list300 in upstream tests)
HIBANA_ACCEPT_SOFT_GATE=off
HIBANA_DEVICE_ACCEPT=1
HIBANA_ACCEPT_PACKED=1
HIBANA_FLASHNEXT_EXPERTS=w3          # 3-bit routed experts (17 GiB less resident than NVFP4)
HIBANA_W3_DECODE=1
HIBANA_MOE_BUDGET=20:64
HIBANA_MOE_EDGE_LAYERS=4
HIBANA_ROUTE_COMPACT=1
HIBANA_FLASHNEXT_TRUNK=nvfp4
HIBANA_PLE_RESIDENT=1                # measured −31% tok/s with 0 — never disable on one Spark
HIBANA_HYPER_MIX_CUDA=16
HIBANA_TRUNK_TC_ROWS=16
HIBANA_SMALL_GEMM_PF=1
HIBANA_NVFP4_TC_1N_MAXN=2048
HIBANA_GDN_FUSED_COMMIT=1
HIBANA_KV_WRITE_FUSED=1
HIBANA_QSA_SIDE=1
HIBANA_COMMIT_FUSED=1
HIBANA_FEEDBACK_ROWS_FUSED=1
# Korean-serving additions (from upstream prose profile, added without its depth/budget change)
HIBANA_DRAFT_FUSE=1
HIBANA_LEAF_ALTS=2,1
HIBANA_LEAF_MAX_DEPTH=4
HIBANA_LEAF_MAX_ROWS=7
# Failure handling
HIBANA_EXIT_ON_FAILURE=1             # engine failure ends the process; watch-fast.sh restarts it
# pi-adapted + LoRA stack shadow cache (original HF cache untouched)
HIBANA_HF_CACHE=~/qwen4-cache-pi
HIBANA_SSD_DIR=~/.local/share/hibana/ssd-pi
HIBANA_REASONING_EFFORT=low          # default effort for clients that don't set one
```

Engine pin: `prestonlogan/hibana` @ `4073e1f` (v1.8.0 recipe pin), Hibana config file format v1.

## Quick start

```bash
# 0) one DGX Spark, driver 580.x, CUDA 13 toolkit, uv, docker-free path
git clone https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark qwen4-nvfp4
cd qwen4-nvfp4
echo "MODE=fast"       >> .env
echo "PORT=8888"       >> .env
cp /path/to/this/repo/tools/hibana-fast.env tools/hibana-fast.env   # our tuned config

# 1) build the LoRA stack (optional — skip for vanilla base model)
pip install safetensors torch   # or use the Hibana venv
python merge/merge_pi_lora.py   # creates ~/qwen4-cache-pi (hardlink clone + merged shards)
python merge/merge_lpf.py
python merge/merge_bagu.py

# 2) serve (first start compiles Triton kernels, a few minutes)
./start.sh
./tools/check.py --url http://127.0.0.1:8888     # expect 9/9

# 3) supervisor (optional but recommended)
setsid nohup ./watch-fast.sh >/dev/null 2>&1 &
```

Client config is plain OpenAI-compatible: `base_url=http://<spark>:8888/v1`, model
`Qwen4-35B-A3B`, `reasoning_effort` / `chat_template_kwargs.enable_thinking` both work.

## What we changed vs upstream, and why

1. **KV pool 2M → 2.5M tokens.** Upstream sizes 2M; 2.5M guarantees eight concurrent 256K
   sessions (our pi + Hermes usage). Cost: ~5 GiB more resident; MemAvailable stays ≥ 27 GiB.
   We measured the tempting alternative — `HIBANA_PLE_RESIDENT=0` + 3M pool — at **−31% tok/s**
   (the PLE verification path falls back to host memory-map reads). Don't.
2. **Prose-profile leaf additions without its depth/budget change.** Upstream's prose profile
   trades agent-turn depth (12→9) and expert budget (20:64→16:64) for prose speed. We took only
   its `DRAFT_FUSE` + sibling-leaf verify knobs, keeping the agent-turn tuning: prose 163–219,
   code 275, agent 194–236 tok/s — at or above both upstream profiles.
3. **`HIBANA_EXIT_ON_FAILURE=1` + watchdog.** Upstream leaves a failed engine answering 503;
   we prefer process-exit and supervised restart (~90 s downtime, automated).
4. **LoRA stack** (above) merged in a shadow HF cache so the pristine checkpoint stays servable.
5. **A carried fix for an upstream crash** — see [docs/known-issues.md](docs/known-issues.md).

## Known issues

- **CUDA device-side assert on image prompts** (fixed here): the n-gram draft path could copy
  negative image-placeholder token ids into drafts, asserting in verification. Details and the
  carried patch: [docs/known-issues.md](docs/known-issues.md).
- Qwen4's multilingual leak is a model defect; the LoRA stack reduces but does not eliminate it.
  A training-free alternative, [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix),
  targets SGLang and does not port to Hibana.

## References

- Upstream recipe: [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) (v1.8.0, its README is the source of the fast/standard numbers we compare against)
- Engine: [sharar-project/hibana](https://github.com/sharar-project/hibana), fork pin [prestonlogan/hibana@4073e1f](https://github.com/prestonlogan/hibana/tree/4073e1f)
- Model: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) @ `7d83fac3`
- Drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `cb9d9b2`
- 3-bit experts: [prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana) @ `4c786e3`
- pi agent adapter: [harness-hub/Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (methodology: [One Qwen4 harness adapter for every reasoning level](https://huggingface.co/blog/qwen4-harness-adapters))
- Language-leak LoRAs: [LPFchan v3.2](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) ([writeup](https://lost.plus/qwen4-lora)), [Baguvics v1.0](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) ([repo](https://github.com/baguvics/qwen4-langleak-fix))
- Leak benchmark: [baguvics/langleak-bench](https://github.com/baguvics/langleak-bench) (DOI [10.5281/zenodo.25027455](https://doi.org/10.5281/zenodo.25027455)), leaderboard: [baguvics.github.io/langleak-bench](https://baguvics.github.io/langleak-bench/)
- SGLang-side alternative fix: [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix)
- Upstream defect report: [QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15), [HF discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)
- Community merged checkpoint (same two leak LoRAs, BF16 full model): [Bibek/Qwen4-35B-A3B-Korean-Language-Fix-BF16](https://huggingface.co/Bibek/Qwen4-35B-A3B-Korean-Language-Fix-BF16)

## License

Apache-2.0, matching the model and all referenced components. Benchmark configs and scripts
provided as-is; numbers are from one machine and one unit (a single DGX Spark), so treat
single-run medians as indicative, not definitive.
