# Known issues

## 1. CUDA device-side assert on image prompts (fixed in this repo)

### Symptom

Occasionally (1-in-several requests, probabilistic) an image-containing request killed the
engine: PyTorch `indexSelectSmallIndex: Assertion srcIndex < srcSelectDimSize failed` surfaced
in `engine/rejection.py verify_batch`, the HTTP server stayed up answering
`503 {"message":"engine unavailable"}` on every inference request while `/v1/models` kept
returning 200. Greedy (temperature 0) requests never triggered it; sampled requests with images
did, roughly once per handful of requests.

### Root cause

Image placeholder token ids in Hibana's prompt representation are **negative** sentinels
(`engine/media.py text_ids` maps `t < 0` → the image token at model entry). The n-gram draft
path (`SpecDecoder._ngram_copy`, enabled by `HIBANA_NGRAM_DRAFT=6:15`) copies a run of recent
tokens from `prompt_ids + output_ids` as the next drafts. When that run spans an image
placeholder, the draft tokens themselves are negative — they then reach the verify embedding
lookup (`aten.index.Tensor` / embedding gather) as out-of-vocabulary indices, and the first
CUDA index kernel asserts.

We captured the failing request's drafts directly:

```
pending=[169494] drafts=[[13, 248053, -866805364, -1657418905, ...]]
                   ^^^^^^^^^ negative placeholder ids inside a draft
```

Isolation runs confirmed the trigger set: image + sampled + n-gram-drafting on reproduces in
1–5 requests; greedy, or `HIBANA_SPEC=0`, or thinking-0 sampling never did. The DFlash2
sampling lattice itself was ruled out (crashes persisted with `HIBANA_DRAFT_FAST=0`,
`HIBANA_DRAFT_VOCAB=0`).

### Fix carried in this repo

`hibana/engine/spec.py`, two changes (diff in `patches/spec-ngram-placeholder-fix.patch`):

1. `_ngram_copy` truncates a copied draft run at the first negative token (a placeholder is
   never a model token; the run before it is still a valid n-gram continuation), returning
   `None` if nothing remains — the engine then drafts with DFlash2 for that round.
2. A safety net in `prepare`: any draft token outside `[0, vocab_size)` is replaced with id 0
   (verification rejects it anyway) and logged to `/home/jtjisgod/draft_sanitize.log`.

### Validation

- The exact reproduction set (same screenshot, stream, `temperature 0.1`, spec on):
  **15/15 passed** after the patch (failed within 1–5 requests before).
- `tools/check.py`: 9/9.
- Thinking-length probe and 300-item list probe: no change.

Upstream reporting: worth filing against `prestonlogan/hibana` and/or
`sharar-project/hibana`; the patch here is a workaround (truncate, don't crash) rather than a
root-cause fix inside the n-gram matcher.

## 2. Engine failure leaves HTTP up (mitigated)

On any engine failure the HTTP server keeps answering 503 for inference while `/v1/models`
stays 200, which makes clients hang or mis-retry. Upstream added
`HIBANA_EXIT_ON_FAILURE` (branch `fix/exit-on-engine-failure`) after our pin; we cherry-picked
the setting (already present in the pinned code) and run `watch-fast.sh` so a dead engine
costs ≤ ~90 s of downtime instead of a manual restart. If you serve anything unattended, run
the supervisor.

## 3. PLE residency vs KV pool (measurement note)

`HIBANA_PLE_RESIDENT=0` frees ~19 GiB by streaming the n-gram embedding table from host
memory maps. Verification then reads through host-mapped pages and we measured **−31% tok/s**
(768 → 529 on a structural list workload). The 2M→2.5M KV expansion we ship keeps PLE resident
and costs nothing measurable. Re-run your own benchmark before touching either knob.

## 4. Long-session repetition (thinking loop)

### Symptom

Long agent sessions fall into a repetition loop inside the thinking block (short
lines repeated, e.g. `Let me go.` / `OK.` in English or `근데 사용자가...` /
`근데 지금...` in Korean) and never reach the answer or tool call. Once it
happens, the next turns keep looping because harnesses replay prior
`reasoning_content` in the conversation history and the stock Qwen4 chat
template renders it back into the prompt.

### Root cause

Qwen4's template preserves prior `reasoning_content` (`preserve_thinking=true`,
which pi sends). A thinking block that ended with a repeated tail seeds the next
block, and the replayed tail grows every turn. Decoding settings do not fix it
(temperature, top_p, top_k, min_p; exact speculative acceptance already on here
with `HIBANA_ACCEPT_SOFT=0`).

### Fix carried in this repo

`tools/qwen4-chat-template.loopguard-v2.jinja` — Loopguard v2.1.0 from
[clothespin/qwen4-35b-a3b-looping-fix](https://github.com/clothespin/qwen4-35b-a3b-looping-fix)
(Apache-2.0), the stock Qwen4 compat template plus a guard on replayed
thinking: repeated paragraphs inside a block are dropped, a looped block is cut
back to where its cycle began, short filler lines are not replayed across
blocks, and after a confirmed loop later replayed blocks lose their reasoning
entirely. Content, tool calls and tool results are never touched. Works with
every client (pi, Hermes, OpenCode, ...) with no client config change, and
keeps `preserve_thinking=true` so healthy conversations stay append-only for
the prefix cache.

Install over the shadow HF cache (pristine checkpoint stays untouched):

```bash
SNAP=$(ls -d ~/qwen4-cache-pi/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/*)
cp "$SNAP/tokenizer-compat/chat_template.jinja" ~/qwen4-35b-a3b/chat_template.stock.jinja
cp tools/qwen4-chat-template.loopguard-v2.jinja "$SNAP/tokenizer-compat/chat_template.jinja"
# restart the engine (watch-fast restarts it automatically after stop-fast.sh)
```

### Validation

- Upstream template test suite `repro/test_template_v2.py jinja2`: ALL OK
  (English/Russian/Chinese/Japanese/Korean/Arabic/Hebrew/Thai/Hindi loops cut,
  tool-result content untouched, rollback latch, guard off == stock).
- This box: replayed 88-turn session with 808K reasoning chars rendered
  1.087M -> 382K chars in 0.23 s; `/health` ok and chat completion verified
  after restart.
- Upstream llama.cpp measurements: looped 0/30 with guard on vs 5/30 off;
  carryover after a fresh loop 0/20 vs 20/20.

### Limits

Only replayed thinking is guarded. Repetition that starts fresh in visible
content/tool calls (thinking off) is a separate failure; start a new session
for one already poisoned. Removing repeated filler changes the rendered prompt
for affected histories, so their prefix cache is re-prefilled once.

## 5. Fresh generation-time loops (stream cut)

Loopguard (issue 4) removes the replay feedback, but the model can still enter a
fresh exact repetition inside one generation (e.g. the reproducible `专门专门…` loop
at temperature 1.0, `isbcd/qwen4-35b-a3b-zhuanmen-loop-repro`). Sampling/quant
knobs did not move it: on that repro (12 runs, max_tokens 40, T=1.0) the shipped
config looped 4/12, `HIBANA_MOE_BUDGET=0` 3/12, and
`HIBANA_FLASHNEXT_EXPERTS=nvfp4` + no budget 3/12 (all within noise; reverted).

Fix carried in this repo: `patches/hibana-loop-guard.patch` adds
`hibana/engine/loop_guard.py` and a check in `Request.push`. Every 8 committed
tokens it looks for a token period p <= 256 where the last max(128, 3p) tokens
equal the same span shifted by p (same rule as QwenLM/Qwen4 PR #46). A match
finishes the request with `finish_reason: "length"` and logs
`loop guard: request <id> stopped after <n> tokens (period <p>)`. Enabled by
default; `HIBANA_LOOP_GUARD=0` disables it. Apply with
`git apply patches/hibana-loop-guard.patch` in the Hibana checkout
(`~/.cache/qwen4-hibana/hibana`) and restart.

Validation on this box: replaying the `专门` repro with `max_tokens=512`, 2 of 4
runs looped and were stopped at 144 / 152 tokens instead of burning to the cap
(log lines above); the other 2 finished normally. Client cap: pi's spark model
`maxTokens` lowered 131072 -> 32768 as a backstop.

Limits: catches exact token-periodic repeats only (not paraphrased loops). A cut
mid-thinking returns partial reasoning with no final answer; Loopguard trims the
repeated tail on the next turn. Service restart required; local Hibana tree is
dirty, so reapply the patch after any `git pull` of Hibana.

### Layer 39 repetition-reduced (RR) test

Zeroing input columns 2304-2559 and 3072-3327 (attention heads 9 and 12) of
`model.language_model.layers.39.self_attn.o_proj.weight` in the merged BF16 shadow
checkpoint (per HF discussion #130) gave 6/24 strict loops on the same `专门` repro,
identical to the 6/24 unmodified baseline. Reverted; the backup (`rr_patch.py
restore`) restored the shard and check reported the masked columns nonzero again.
