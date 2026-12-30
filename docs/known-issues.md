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
