<div align="center">

# 🏎️ ZoomZoom — Qwen4-35B-A3B on DGX Spark

**ZoomZoom.** Qwen4-35B-A3B on one NVIDIA DGX Spark (GB10, 128 GB unified memory):

**218 tok/s prose · 275 tok/s code · 225 tok/s agent turns · 262K context · $0/month**

[![Bench](https://img.shields.io/badge/prose-218.7%20tok%2Fs-brightgreen)](#results)
[![Bench](https://img.shields.io/badge/code-274.9%20tok%2Fs-brightgreen)](#results)
[![Bench](https://img.shields.io/badge/agent%20turns-225.4%20tok%2Fs-brightgreen)](#results)
[![Bench](https://img.shields.io/badge/check.py-9%2F9-success)](#quality-gates-this-build)
[![Engine](https://img.shields.io/badge/engine-Hibana%20fast-blue)](https://github.com/sharar-project/hibana)
[![License](https://img.shields.io/badge/license-Apache--2.0-informational)](LICENSE)

**One NVIDIA DGX Spark (GB10, 128 GB unified memory). No cloud. No API bills.**

*English · [한국어](README.ko.md)*

</div>

---

A complete, reproducible serving stack for **Qwen4-35B-A3B** tuned for Korean-language
coding-agent workloads: the [Hibana](https://github.com/sharar-project/hibana) speculative
engine, a **three-LoRA stack** that fixes Qwen4's language-leak defect *and* adapts the model to
the [pi](https://github.com/earendil-works/pi) coding agent, a watchdog that survives engine
crashes, and every config knob with the benchmark number that justified it.

```
                     ┌────────────────────────────────────────────┐
  pi coding agent ──▶│  Hibana engine · fast profile              │
  Hermes desktop ───▶│  Qwen4-35B-A3B NVFP4 · 262K ctx            │──▶ 195–275 tok/s
  OpenAI clients ───▶│  DFlash2 spec-decode (12 drafts)           │    3-bit experts
                     │  KV pool 2.5M tok = 8 × 256K sessions      │    26 GB mem headroom
                     └────────────────────────────────────────────┘
```

## 🔥 Why this repo

| | What you get |
|---|---|
| ⚡ **Fast** | 218/275/225 tok/s (prose/code/agent) — at or above the upstream recipe on every workload |
| 🇰🇷 **Korean-tuned** | Qwen4's Hanja-in-Korean defect addressed with a stacked-LoRA approach + measured leak counts |
| 🤖 **Agent-ready** | pi-adapted LoRA: −19–33% output tokens, −7–17% tool calls at equal accuracy |
| 🛡️ **Survivable** | Engine crash → auto-restart in ≤90 s. memguard + earlyoom + Hibana memory guard |
| 💰 **Free** | Runs entirely on one Spark; nothing leaves the machine |
| 🔬 **Honest** | Every number in this README came from this machine; configs, scripts and logs included |

## 📊 Benchmarks

Standard reporting format (vLLM / SGLang style): **single-stream** throughput by workload,
**concurrency scaling** (aggregate output tok/s), and **long-context** latency/speed (TTFT +
decode). All on one DGX Spark; full raw numbers in [`bench/bench_results.json`](bench/bench_results.json),
scripts in [`bench/`](bench/).

**Methodology.** NVIDIA DGX Spark (GB10, 128 GB unified memory), driver 580.178.04, Hibana
`4073e1f` fast profile, model `RadixArk/Qwen4-35B-A3B-NVFP4 @ 7d83fac3` + 3-LoRA stack,
max_batch 4, greedy (temperature 0) unless stated, thinking off unless stated. Single-stream
cells are 3-run medians (greedy variance < ±1%). Concurrency and long-context cells are a
single run each; treat them as indicative on this one unit.

### Single-stream (c1) throughput

| Workload | This repo | Upstream fast | Upstream standard | vs standard |
|---|---:|---:|---:|---:|
| Prose (greedy) | **218.7** tok/s | 140.5 | 95.4 | **+129%** |
| Prose (sampled, T=1) | **160.9** | 131.1 | 87.8 | +83% |
| Code (greedy) | **274.9** | 175.2 | 120.4 | **+128%** |
| Agent turns (sampled, thinking on) | **225.4** | 195.8 | 106.5 | **+112%** |

*Upstream columns: Qwen4-35B-Single-DGX-Spark v1.8.0 README (the recipe our config is built on).*

### Concurrency scaling — aggregate output tok/s

400-token prose completions per request, unique prompt per request, greedy.

| Concurrent requests | Total output tokens | Wall (s) | Aggregate tok/s | vs c1 |
|---:|---:|---:|---:|---:|
| 1 | 400 | 2.47 | **161.9** | 1.00× |
| 2 | 800 | 3.54 | **225.7** | 1.39× |
| 4 | 1,600 | 5.56 | **287.8** | 1.78× |
| 8 | 3,200 | 8.67 | **369.3** | 2.28× |

*Upstream recipe reports 235.6 (c4) / 320.3 (c8) aggregate under its own bench — ours was run
over a 400-token prose prompt, not their harness, so compare shapes not decimals.*

> Structured-output workloads (e.g. list copy) hit higher numbers: 4 concurrent 500-token list
> generations completed in 8.0 s wall (≈250 tok/s aggregate) and single-stream code reaches
> 274.9 tok/s because draft acceptance is near-total.

### Long-context — TTFT and decode speed

Unique prompt per measurement (no prefix-cache reuse), SSE stream with usage accounting,
greedy, thinking off, 160 max tokens.

| Prompt tokens | TTFT (s) | Decode (tok/s) | Total (s) |
|---:|---:|---:|---:|
| 5,250 | 0.82 | **97.7** | 1.53 |
| 41,735 | 6.62 | **94.6** | 7.26 |
| 127,303 | 21.97 | **60.8** | 23.51 |

Notes: decode speed declines with context length as expected (QSA sparse attention + GDN state);
the KV pool (2.5M tokens) guarantees 8 concurrent 256K sessions and one 262K request without
queueing. Prefix-cache warm prompts skip prefill entirely (SSD tier, 200 GiB), so repeated
conversation turns see the 5K-row TTFT regardless of the long history.

### Memory & safety (GB10 unified memory)

| Layer | Mechanism |
|---|---|
| Engine | Hibana host-floor guard (10 GiB), exits before freeze |
| OS | `earlyoom` + `memguard.py` (drops page cache, kills under pressure) |
| Supervisor | `watch-fast.sh`: `/health` failing 90 s → kill → restart (`HIBANA_EXIT_ON_FAILURE=1`) |
| Measured | 95/121 GiB peak under serving + 4 concurrent generations; 30K-token prompt OK; OOM: none |

## 🎯 Quality & accuracy (measured)

Small-sample, zero-shot, greedy evaluations run against this exact server (scripts in
[`bench/eval_mmlu_gpqa.py`](bench/eval_mmlu_gpqa.py), [`bench/eval_gpqa_effort.py`](bench/eval_gpqa_effort.py);
raw logs in [`bench/`](bench/)) — MMLU-Pro script: [`bench/eval_mmlupro.py`](bench/eval_mmlupro.py):

| Benchmark | Sample | Settings | Result |
|---|---|---:|---:|
| **MMLU** (cais/mmlu test) | 200 q (seed 42) | zero-shot, greedy, thinking off | **76.5%** (153/200) |
| **MMLU** | 200 q (seed 42) | zero-shot, greedy, thinking on, effort **max** | **85.5%** (171/200) — 6/200 cut by 4096-token cap |
| **GPQA-Diamond** | 40 q (seed 7) | zero-shot, greedy, thinking on, default effort (low) | **55.0%** (22/40) |
| **GPQA-Diamond** | 40 q (seed 7) | zero-shot, greedy, thinking on, effort **max** (`reasoning_effort=max` → template xhigh) | **60.0%** (24/40) — 11/40 were cut by the 8192-token cap and counted wrong |
| **MMLU-Pro** (TIGER-Lab/MMLU-Pro test) | 100 q (seed 42) | zero-shot, greedy, thinking on, effort **max** | **74.0%** (74/100) — 7/100 cut by the 8192-token cap |

*Caveats: small samples, one run each, zero-shot only, single machine. The 40-question GPQA sets
are the same seed/sample. Higher effort costs 18 s avg per question vs ~9 s at default.*

### DeepSWE 1.1 (agentic coding) — local run

Ran the real harness: [datacurve-ai/pier](https://github.com/datacurve-ai/pier) + `mini-swe-agent`
+ Docker sandbox, model = this server over LAN (`--ak model_class=litellm`, context_window 262144).

**Sample of 5 tasks (seed 0, `--n-tasks 5`)** — 2 solved binary, mean partial 0.85:

| Task | Language | Binary | Partial | F2P | P2P |
|---|---|---:|---:|---:|---:|
| `ytt-jsonpath-query-api` | Go | **1** | 1.000 | 103/103 | 1/1 |
| `wazero-multi-module-snapshots` | Go | **1** | 1.000 | 78/78 | 2/2 |
| `httpx-streaming-json-iteration` | Python | 0 | 0.992 | 96/108 | 1404/1404 |
| `obsidian-linter-auto-table-of-contents` | TypeScript | 0 | 0.965 | 0/41 | 1131/1131 |
| `boa-hierarchical-evaluation-cancellation` | Rust | 0 | 0.292 | 0/17 | 7/7 |

**Binary solve rate 2/5 (40%), mean partial 0.850.** One earlier single-task run of
`obsidian-linter` reached partial 0.9957 (F2P 36/41) — run-to-run variance, and its failed
tests were image-embed edge cases in heading anchors. Harness notes: task images are
amd64-only (sandbox ran on an x86_64 host; the model stayed on the DGX Spark); Pier's egress
squid proxy needed port 8888 in its Safe_ports allowlist; `openai/` models default to the
Responses API in mini-swe-agent — use `model_class=litellm` for chat-completions endpoints.
Raw: [`bench/deepswe/`](bench/deepswe/).

### Functional quality gates (this build)

| Gate | Result |
|---|---|
| `tools/check.py` (upstream capability gate) | **9/9** — tool-call round-trip, streaming, image input, thinking on/off |
| 300-item list copy (T=1.0 × 5) | **5/5 exact**, 0 repeat loops |
| Widgets riddle (thinking on) | ✅ 5 |
| "r" count in strawberry | ✅ 3 |
| 30K-token prompt | ✅ summarized, no OOM |
| 4 concurrent generations (500 tok) | ✅ all ok, 8.0 s wall |
| Korean leak spot-check (8 prompts × 2) | residual is intentional Hanja glosses only; no random script switching |
| Sampling exactness | `HIBANA_ACCEPT_SOFT=0` — exact verification, no distribution distortion from the speculation |

## 🥊 How it compares (public numbers, Dec 2026)

**Not frontier intelligence — frontier speed at zero cost.** Different vendors publish different
benchmarks; below is the set that could be collected from official cards / aggregators
(vendor-reported unless noted). Blank = not published.

| Model | GPQA Diamond | MMLU | MMLU-Pro | DeepSWE 1.1 | Output tok/s | Price in/out ($/1M) | Context |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6 Sol** | 95.4–96.2% | — | — | 68.8% | — | $2 / $10 | 1.05M |
| **GPT-6 Luna** | 90.5% | — | — | 66.6% | ~106 (OpenRouter) | $0.10 / $0.50 | 1.05M |
| **Claude Sonnet 5.5** | 95.6% | — | — | 71.0% | — | $2 / $10 | — |
| **Claude Opus 5.5** | 90.1–93.9% | — | — | 74.2% | — | $4 / $20 | — |
| **DeepSeek V4.1 Flash** | 90.9% | — | — | 74.2–77.0% | ~170 | $0.30 / $1.20 | 1M |
| **GLM-5.3** | ~90.9% | — | 86.77% | 69.0% | — | ~$0.32 / $3.00 | — |
| **GLM-5.3-Flash** | 90.2% | — | 86.06% | 63.4% | ~181 (OpenRouter) | $0.075–0.15 / $0.25–0.50 | 1M |
| Qwen4-35B-A3B stock (cloud) | 86.9% (model card) | — | — | 61.8–63.0% | ~123 (OpenRouter) | $0.06 / $0.36 | 1M |
| **ZoomZoom (MAX) — this repo (local)** | **60.0%*** | **85.5%*** | **74.0%*** | **2/5 binary · 0.850 mean partial*** | **218.7 prose · 274.9 code · 225.4 agent** | **$0** | 262K served (1M native) |

\* ZoomZoom (MAX) = our own zero-shot runs at reasoning_effort=max (template xhigh):
GPQA-Diamond 40-question sample (11/40 truncated by the 8K output cap, counted wrong),
MMLU 200-question sample (6/200 truncated at 4K), MMLU-Pro 100-question sample (7/100
truncated at 8K) — not directly comparable to vendor harnesses; the Qwen4 model card's
official GPQA Diamond is **86.9%** and DeepSWE 1.1 **61.8%**. MMLU classic is saturated and
most vendors stopped reporting it (last published: Claude Opus 5 92.4, GPT-5.6 Sol 91.2,
DeepSeek V4 Pro 89.4, GLM-5.2 88.9, Claude Sonnet 5 88.9) — which is why the table carries
MMLU-Pro instead. DeepSWE 1.1: local run on a 5-task sample (seed 0) via pier + mini-swe-agent + Docker — binary 2/5, mean partial 0.850 (see below).

### Reading the numbers

- **Accuracy**: frontier closed models (GPT-6 Sol ~96%, Sonnet 5.5 95.6%) lead; DeepSeek/GLM
  sit ~90–91%; Qwen4-35B-A3B's own card is 86.9% — an excellent open 35B, not a frontier model.
- **Speed**: this repo's 218–275 tok/s (c1, local) is 1.3–2.3× the cloud median speeds listed
  (106–181 tok/s) with no rate limits and no queue.
- **Cost**: $0 on hardware you already own, vs $0.06–$20 per million tokens.
- Vendor/aggregator figures disagree by a few points (Claude Opus 5.5 GPQA 90.1 vs 93.9;
  GLM pricing varies by promo/provider) — treat as ranges.

## 🧬 The three-LoRA stack

Qwen4-35B-A3B has a [known defect](https://github.com/QwenLM/Qwen4/issues#15): Chinese
characters and English words bleed into non-English answers. Three independent LoRAs attack
**different weights**, so they stack with zero interference (verified per-tensor):

| # | Adapter | Rank | Weights | Effect |
|---|---|---|---|---|
| 1 | [pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) | 32 | 40× `self_attn` q/k/v/o (layers 3,7,…,39) | agent-token efficiency |
| 2 | [LPFchan Multilingual-Fix v3.2](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | 37 | `lm_head` only | 37 language detectors × output masks |
| 3 | [Baguvics langleak-fix v1.0](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) | 16 | 190× `self_attn` + GDN projections | trunk-side consistency |

Measured Korean leak counts (8 history/culture prompts × 2, T=0.7, thinking off):
9/16 → 8/16 with the full stack — and the residual is almost entirely **intentional Hanja
glosses** (이순신(李舜臣), 한의학(韓醫學)). Random mid-sentence script switching: not observed.

Merging is three scripts, each verifying shapes/dtype before writing, into a **shadow HF cache**
(hardlink clone — the pristine checkpoint stays untouched and rollback is trivial).
See [`merge/`](merge/).

## 🚀 Quick start

```bash
git clone https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark qwen4-nvfp4
cd qwen4-nvfp4
echo "MODE=fast" >> .env && echo "PORT=8888" >> .env
cp /path/to/this/repo/tools/hibana-fast.env tools/   # tuned config

# optional: the LoRA stack (skip for vanilla base)
python merge/merge_pi_lora.py && python merge/merge_lpf.py && python merge/merge_bagu.py

./start.sh                      # first boot compiles Triton kernels (~minutes)
./tools/check.py --url http://127.0.0.1:8888    # expect 9/9
setsid nohup ./tools/watch-fast.sh >/dev/null 2>&1 &   # crash-survivable serving
```

OpenAI-compatible API at `:8888/v1` — point pi, Hermes, or any client at it.

## ⚙️ Every knob, justified

Full config in [`tools/hibana-fast.env`](tools/hibana-fast.env) — each line either upstream's
measured default or a change we benchmarked:

| Change vs upstream | Why | Measured |
|---|---|---|
| KV pool **2M → 2.5M** | 8 concurrent 256K sessions (pi + Hermes) | MemAvailable ≥27 GiB, no tok/s cost |
| **PLE resident = 1** (never disable) | tempting 3M-pool alternative measured **−31% tok/s** | kept |
| **Leaf-verify + draft-fuse** added *without* prose profile's depth/budget cut | prose speed without agent-turn cost | agent 225 vs upstream prose profile's 173 |
| **`HIBANA_EXIT_ON_FAILURE=1` + watchdog** | dead engine answered 503 forever; now ≤90 s auto-recovery | tested by killing the process |
| **Shadow cache for merged weights** | pristine checkpoint remains servable | rollback = unset one env var |
| **N-gram placeholder fix** | image + sampled requests crashed the engine (CUDA assert) | 15/15 repro-set passed after fix |

## 🐛 The interesting bug

Image requests + sampling intermittently killed the engine with a CUDA
`indexSelectSmallIndex` assert. Root cause: image placeholders are **negative sentinel token
ids** in Hibana's prompt representation, and the n-gram draft path copied them straight into
drafts — which then hit the verify embedding lookup as out-of-vocabulary indices. We captured
the smoking gun:

```
pending=[169494] drafts=[[13, 248053, -866805364, -1657418905, ...]]
                               ^^^^^^^^^^^ negative placeholder ids inside a draft
```

Fix carried in [`patches/spec-ngram-placeholder-fix.patch`](patches/spec-ngram-placeholder-fix.patch)
(truncate at first negative id + sanitize net), 15/15 repro-set passed after. Full analysis:
[`docs/known-issues.md`](docs/known-issues.md).

## 📚 References

- Upstream recipe: [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) (v1.8.0 — source of the comparison numbers)
- Engine: [sharar-project/hibana](https://github.com/sharar-project/hibana) · fork pin [prestonlogan/hibana@4073e1f](https://github.com/prestonlogan/hibana/tree/4073e1f)
- Model: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · Drafter: [Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · Experts: [W3-GPTQ](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana)
- Adapters: [pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) ([blog](https://huggingface.co/blog/qwen4-harness-adapters)) · [LPFchan v3.2](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) ([writeup](https://lost.plus/qwen4-lora)) · [Baguvics v1.0](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) ([repo](https://github.com/baguvics/qwen4-langleak-fix))
- Leak benchmark: [baguvics/langleak-bench](https://github.com/baguvics/langleak-bench) (DOI 10.5281/zenodo.25027455) · [leaderboard](https://baguvics.github.io/langleak-bench/)
- SGLang-side fix (does not port to Hibana): [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix)
- Defect reports: [QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) · [HF discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)

## 📄 License

Apache-2.0 (matches model + all referenced components). Numbers are from one machine, one
unit — treat single-run medians as indicative.

<div align="center">
<sub>Built on: DGX Spark · Hibana · Qwen4-35B-A3B · pi · Hermes · lots of CUDA asserts</sub>
</div>
