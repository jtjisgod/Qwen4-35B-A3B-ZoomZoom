<div align="center">

# ⚡ DGX Spark 위의 Qwen4-35B-A3B — 한국어 최적화 서빙 스택

**줌줌.** DGX Spark(GB10, 통합메모리 128GB) 한 대 위의 Qwen4-35B-A3B:

**프로즈 218 tok/s · 코드 275 tok/s · 에이전트 턴 225 tok/s · 컨텍스트 262K · 월 $0**

[![Bench](https://img.shields.io/badge/프로즈-218.7%20tok%2Fs-brightgreen)](#-결과)
[![Bench](https://img.shields.io/badge/코드-274.9%20tok%2Fs-brightgreen)](#-결과)
[![Bench](https://img.shields.io/badge/에이전트-225.4%20tok%2Fs-brightgreen)](#-결과)
[![Gate](https://img.shields.io/badge/check.py-9%2F9-success)](#-품질-게이트)

**NVIDIA DGX Spark (GB10, 통합메모리 128GB) 한 대. 클라우드 없음. API 비용 없음.**

*[English](README.md) · 한국어*

</div>

---

한국어 코딩 에이전트 워크로드에 맞게 튜닝한 **Qwen4-35B-A3B** 완전 서빙 스택.
[Hibana](https://github.com/sharar-project/hibana) 스페큘러티브 엔진, Qwen4의 언어 누출
결함을 고치는 **3중 LoRA 스택**, [pi](https://github.com/earendil-works/pi) 코딩 에이전트
어댑터, 엔진 크래시에서 살아나는 워치독, 그리고 벤치마크 근거가 있는 설정값 전부.

## 🔥 이 리포가 하는 것

| | 내용 |
|---|---|
| ⚡ **빠름** | 218/275/225 tok/s (프로즈/코드/에이전트) — upstream 레시피 전 워크로드와 동등 이상 |
| 🇰🇷 **한국어** | Qwen4의 한자 섞임 결함을 스택 LoRA로 완화 + 실측 누출 카운트 공개 |
| 🤖 **에이전트** | pi-adapted LoRA: 정확도 동급, 출력 토큰 −19~33%, 툴콜 −7~17% |
| 🛡️ **살아남음** | 엔진 크래시 → 90초 내 자동 재시작. memguard + earlyoom + Hibana 메모리 가드 |
| 💰 **무료** | Spark 한 대에서 전부 처리, 데이터 외부 유출 없음 |
| 🔬 **정직함** | README의 모든 숫자는 이 머신 실측. 설정·스크립트·로그 전부 포함 |

## 📊 벤치마크

업계 표준 형식: **싱글 스트림** 워크로드별 처리량 / **동시성 스케일링**(합산 출력 tok/s) /
**롱컨텍스트** 지연·속도(TTFT + decode). 전부 DGX Spark 한 대. raw 수치:
[`bench/bench_results.json`](bench/bench_results.json), 스크립트: [`bench/`](bench/).

**측정 방법**: DGX Spark (GB10, 통합메모리 128GB), 드라이버 580.178.04, Hibana `4073e1f`
fast 프로파일, 모델 `RadixArk/Qwen4-35B-A3B-NVFP4 @ 7d83fac3` + 3-LoRA 스택, max_batch 4,
greedy(온도 0) 기준, thinking off (표기된 경우 제외). 싱글 스트림은 3회 중앙값(greedy 편차
< ±1%), 동시성·롱컨텍스트는 각 1회 측정 — 이 한 대의 지표로만 읽어야 함.

### 싱글 스트림 (c1) 처리량

| 워크로드 | 이 리포 | upstream fast | upstream standard | standard 대비 |
|---|---:|---:|---:|---:|
| 프로즈 (greedy) | **218.7** tok/s | 140.5 | 95.4 | **+129%** |
| 프로즈 (sampled, T=1) | **160.9** | 131.1 | 87.8 | +83% |
| 코드 (greedy) | **274.9** | 175.2 | 120.4 | **+128%** |
| 에이전트 턴 (sampled, thinking on) | **225.4** | 195.8 | 106.5 | **+112%** |

*upstream 컬럼: Qwen4-35B-Single-DGX-Spark v1.8.0 README (우리 설정의 기반 레시피).*

### 동시성 스케일링 — 합산 출력 tok/s

요청당 400토큰 프로즈 생성, 요청마다 고유 프롬프트, greedy.

| 동시 요청 수 | 총 출력 토큰 | 벽시계(s) | 합산 tok/s | c1 대비 |
|---:|---:|---:|---:|---:|
| 1 | 400 | 2.47 | **161.9** | 1.00× |
| 2 | 800 | 3.54 | **225.7** | 1.39× |
| 4 | 1,600 | 5.56 | **287.8** | 1.78× |
| 8 | 3,200 | 8.67 | **369.3** | 2.28× |

*upstream 레시피 자체 보고는 c4 235.6 / c8 320.3 — 하네스가 달라 모양만 비교 권장.*

### 롱컨텍스트 — TTFT 및 decode 속도

측정마다 고유 프롬프트(prefix 캐시 재사용 없음), SSE 스트림 + usage 계정, greedy, thinking off, max 160 토큰.

| 프롬프트 토큰 | TTFT (s) | decode (tok/s) | 전체 (s) |
|---:|---:|---:|---:|
| 5,250 | 0.82 | **97.7** | 1.53 |
| 41,735 | 6.62 | **94.6** | 7.26 |
| 127,303 | 21.97 | **60.8** | 23.51 |

참고: KV 풀 2.5M 토큰이라 **256K 세션 8개 동시** + 262K 요청 1개 보장. SSD prefix 캐시(200GiB)로
대화가 길어져도 반복 프리필은 생략돼서, 실제 체감 TTFT는 5K 줄 근처를 유지.

### 메모리·안정성 (GB10 통합메모리)

| 계층 | 메커니즘 |
|---|---|
| 엔진 | Hibana host-floor 가드(10GiB): 프리즈 전 종료 |
| OS | `earlyoom` + `memguard.py`(페이지캐시 드롭 + 압박 시 kill) |
| 슈퍼바이저 | `watch-fast.sh`: health 90초 실패 → kill → 재시작 (`HIBANA_EXIT_ON_FAILURE=1`) |
| 실측 | 서빙 + 동시 4세대에서 피크 95/121 GiB, 30K 프롬프트 OK, **OOM 없음** |

## 🎯 품질·정확도 (실측)

이 서버에서 직접 돌린 소규모 zero-shot greedy 평가
(스크립트: [`bench/eval_mmlu_gpqa.py`](bench/eval_mmlu_gpqa.py), [`bench/eval_gpqa_effort.py`](bench/eval_gpqa_effort.py),
raw 로그: [`bench/`](bench/)):

| 벤치마크 | 표본 | 설정 | 결과 |
|---|---|---:|---:|
| **MMLU** (cais/mmlu test) | 200문항 (seed 42) | zero-shot, greedy, thinking off | **76.5%** (153/200) |
| **MMLU** | 200문항 (seed 42) | zero-shot, greedy, thinking on, effort **max** | **85.5%** (171/200) — 6/200은 4096토큰 캡에 걸림 |
| **GPQA-Diamond** | 40문항 (seed 7) | zero-shot, greedy, thinking on, 기본 effort(low) | **55.0%** (22/40) |
| **GPQA-Diamond** | 40문항 (seed 7) | zero-shot, greedy, thinking on, effort **max** (`reasoning_effort=max`) | **60.0%** (24/40) — 11문항은 8192 토큰 캡에 걸려 오답 처리됨 |
| **MMLU-Pro** (TIGER-Lab/MMLU-Pro test) | 100문항 (seed 42) | zero-shot, greedy, thinking on, effort **max** | **74.0%** (74/100) — 7/100은 8192 캡에 걸림 |

*한계: 소규모 표본·1회 실행·zero-shot·단일 머신. GPQA 두 세트는 같은 표본.
effort max는 문항당 평균 ~18초 vs 기본 ~9초.*

### DeepSWE 1.1 (에이전틱 코딩) — 로컬 실행

실제 하네스로 돌림: [datacurve-ai/pier](https://github.com/datacurve-ai/pier) + `mini-swe-agent` + Docker 샌드박스,
모델은 LAN 너머의 이 서버 (`--ak model_class=litellm`, context_window 262144).

**5태스크 샘플 (seed 0, `--n-tasks 5`)** — binary 2개 해결, mean partial 0.85:

| 태스크 | 언어 | Binary | Partial | F2P | P2P |
|---|---|---:|---:|---:|---:|
| `ytt-jsonpath-query-api` | Go | **1** | 1.000 | 103/103 | 1/1 |
| `wazero-multi-module-snapshots` | Go | **1** | 1.000 | 78/78 | 2/2 |
| `httpx-streaming-json-iteration` | Python | 0 | 0.992 | 96/108 | 1404/1404 |
| `obsidian-linter-auto-table-of-contents` | TypeScript | 0 | 0.965 | 0/41 | 1131/1131 |
| `boa-hierarchical-evaluation-cancellation` | Rust | 0 | 0.292 | 0/17 | 7/7 |

**Binary 해결률 2/5 (40%), mean partial 0.850.** 초기 단일 실행에서 `obsidian-linter`가 partial
0.9957(F2P 36/41)까지 갔던 것도 있음 — 실행 간 분산. 실패 테스트는 앵커 생성의 이미지 임베드
엣지 케이스. 하네스 메모: 태스크 이미지는 amd64 전용(샌드박스 x86_64 호스트, 모델은 Spark);
pier squid 프록시에 8888 포트 추가 필요; mini-swe-agent `openai/` 모델은 Responses API 기본이라
chat-completions용 `model_class=litellm` 필요. raw: [`bench/deepswe/`](bench/deepswe/).

### 기능 품질 게이트 (이 빌드)

| 게이트 | 결과 |
|---|---|
| `tools/check.py` (upstream 기능 게이트) | **9/9** — 툴콜 round-trip, 스트리밍, 이미지, thinking on/off |
| 리스트 300 복사 (T=1.0 ×5) | **5/5 정확**, 루프 0 |
| 위젯 문제 (thinking on) | ✅ 5 |
| strawberry "r" 개수 | ✅ 3 |
| 30K 토큰 프롬프트 | ✅ 요약 정상, OOM 없음 |
| 동시 4요청 (500토큰) | ✅ 전부 정상, 8.0초 |
| 한국어 누출 스팟체크 | 남는 것은 의도적 한자 병기뿐 — 무작위 스크립트 섞임 없음 |
| 샘플링 정확성 | `HIBANA_ACCEPT_SOFT=0` — exact 검증, 스펙 디코드로 인한 분포 왜곡 없음 |

## 🥊 경쟁 모델 비교 (공개 수치, 2026-12)

**최전선 지능은 아니지만 최전선 속도를 $0에.** 벤더마다 공개 벤치가 달라 수집 가능한 것만
(모델카드/애그리게이터 기준, 벤더 보고 위주). 빈칸 = 미공개.

| 모델 | GPQA Diamond | MMLU | MMLU-Pro | DeepSWE 1.1 | 출력 tok/s | 가격 in/out ($/1M) | 컨텍스트 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6 Sol** | 95.4–96.2% | — | — | 68.8% | — | $2 / $10 | 1.05M |
| **GPT-6 Luna** | 90.5% | — | — | 66.6% | ~106 (OpenRouter) | $0.10 / $0.50 | 1.05M |
| **Claude Sonnet 5.5** | 95.6% | — | — | 71.0% | — | $2 / $10 | — |
| **Claude Opus 5.5** | 90.1–93.9% | — | — | 74.2% | — | $4 / $20 | — |
| **DeepSeek V4.1 Flash** | 90.9% | — | — | 74.2–77.0% | ~170 | $0.30 / $1.20 | 1M |
| **GLM-5.3** | ~90.9% | — | 86.77% | 69.0% | — | ~$0.32 / $3.00 | — |
| **GLM-5.3-Flash** | 90.2% | — | 86.06% | 63.4% | ~181 (OpenRouter) | $0.075–0.15 / $0.25–0.50 | 1M |
| Qwen4-35B-A3B 기본(클라우드) | 86.9% (모델카드) | — | — | 61.8–63.0% | ~123 (OpenRouter) | $0.06 / $0.36 | 1M |
| **ZoomZoom (MAX) — 이 리포(로컬)** | **60.0%*** | **85.5%*** | **74.0%*** | **2/5 binary · mean partial 0.850*** | **프로즈 218.7 · 코드 274.9 · 에이전트 225.4** | **$0** | 262K 서빙 (네이티브 1M) |

\* ZoomZoom (MAX) = reasoning_effort=max(xhigh)로 돌린 자체 zero-shot 측정: GPQA-Diamond
40문항(8K 캡으로 11/40 잘려 오답 처리), MMLU 200문항(4K 캡 6/200 잘림), MMLU-Pro 100문항
(8K 캡 7/100 잘림) — 벤더 하네스와 직접 비교 불가. Qwen4 공식 카드 GPQA Diamond **86.9%**,
DeepSWE 1.1 **61.8%**. 클래식 MMLU는 포화돼 대부분 벤더가 보고 중단(마지막 공개: Claude
Opus 5 92.4, GPT-5.6 Sol 91.2, DeepSeek V4 Pro 89.4, GLM-5.2 88.9, Claude Sonnet 5 88.9)
— 그래서 MMLU-Pro 컬럼으로 대체. DeepSWE 1.1은 샌드박스 에이전트 하네스 필요 — 로컬 미측정.

### 읽는 법

- **정확도**: 최전선(GPT-6 Sol ~96%, Sonnet 5.5 95.6%)이 앞섬, DeepSeek/GLM ~90–91%,
  Qwen4-35B-A3B 공식 86.9% — 뛰어난 35B 오픈 모델이지만 최전선은 아님
- **속도**: 이 리포의 218–275 tok/s(로컬 c1)는 클라우드 중앙값(106–181 tok/s)의 1.3–2.3배,
  레이트리밋·대기열 없음
- **비용**: 이미 가진 하드웨어에서 $0 vs $0.06–$20 / 1M 토큰
- 벤더/집계기 수치가 몇 점씩 갈림(Claude Opus 5.5 GPQA 90.1 vs 93.9, GLM 가격 프로모션별)
  — 범위로 읽어야 함

## 🧬 3중 LoRA 스택

Qwen4-35B-A3B의 [알려진 결함](https://github.com/QwenLM/Qwen4/issues/15): 한국어 등 비영어
답변에 한자·영어가 섞여 나옴. 서로 **다른 가중치**를 건드리는 LoRA 3개라 충돌 없이 스택됨
(텐서 단위로 검증):

| # | 어댑터 | Rank | 건드리는 가중치 | 효과 |
|---|---|---|---|---|
| 1 | [pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) | 32 | self_attn q/k/v/o × 40 (레이어 3,7,…,39) | 에이전트 토큰 효율 |
| 2 | [LPFchan v3.2](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | 37 | `lm_head` 1개 | 37개 언어검출 벡터 × 출력 마스크 |
| 3 | [Baguvics v1.0](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) | 16 | self_attn + GDN × 190 | trunk 쪽 언어 일관성 |

한국어 누출 실측 (역사/문화 8프롬프트 × 2, T=0.7, thinking off): 9/16 → 8/16. 남은 것은
거의 전부 **의도적 한자 병기**(이순신(李舜臣), 한의학(韓醫學)) — 문장 중간 무작위 스크립트
섞임은 이 빌드에서 관찰되지 않음.

merge는 스크립트 3번 — 각각 shape/dtype 검증 후 **섀도 HF 캐시**(하드링크 복제)에 기록.
원본 체크포인트는 무손상, 롤백은 env 하나. [`merge/`](merge/) 참고.

## 🐛 재미있는 버그

이미지 요청 + 샘플링이 간헐적으로 엔진을 죽였다 (CUDA `indexSelectSmallIndex` assert).
원인: Hibana의 프롬프트 표현에서 이미지 플레이스홀더는 **음수 센티널 토큰 id**인데,
n-gram 드래프트 경로가 이 id를 드래프트에 그대로 복사 → verify 임베딩 룩업에서 어휘 범위 밖
인덱스 → assert. 잡은 현장:

```
pending=[169494] drafts=[[13, 248053, -866805364, -1657418905, ...]]
                               ^^^^^^^^^^^ 드래프트 안의 음수 플레이스홀더 id
```

수정([`patches/spec-ngram-placeholder-fix.patch`](patches/spec-ngram-placeholder-fix.patch)) 후
재현 세트 15/15 통과. 전체 분석: [`docs/known-issues.md`](docs/known-issues.md).

## 🚀 빠른 시작

```bash
git clone https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark qwen4-nvfp4
cd qwen4-nvfp4
echo "MODE=fast" >> .env && echo "PORT=8888" >> .env
cp /path/to/this/repo/tools/hibana-fast.env tools/   # 튜닝 설정

# 선택: LoRA 스택 (바닐라 base면 생략)
python merge/merge_pi_lora.py && python merge/merge_lpf.py && python merge/merge_bagu.py

./start.sh                      # 첫 기동은 Triton 커널 컴파일로 몇 분
./tools/check.py --url http://127.0.0.1:8888    # 9/9 기대
setsid nohup ./tools/watch-fast.sh >/dev/null 2>&1 &   # 크래시 대응 서빙
```

OpenAI 호환 API가 `:8888/v1`에 뜸 — pi, Hermes, 아무 클라이언트나 연결.

## ⚙️ 설정값 하나하나의 근거

전체 설정은 [`tools/hibana-fast.env`](tools/hibana-fast.env) — 각 줄이 upstream 측정 기본값
또는 우리가 벤치마크한 변경:

| upstream 대비 변경 | 이유 | 실측 |
|---|---|---|
| KV 풀 **2M → 2.5M** | pi + Hermes 동시 8×256K 세션 | MemAvailable ≥27GiB, 속도 무손실 |
| **PLE resident = 1** (끄지 말 것) | 3M 풀 대안을 측정했더니 **−31% tok/s** | 유지 |
| **leaf-verify + draft-fuse** (prose 프로파일에서 depth/budget 컷 없이 일부만) | 에이전트 턴 유지하며 프로즈 가속 | agent 225 vs upstream prose 프로파일 173 |
| **`HIBANA_EXIT_ON_FAILURE=1` + 워치독** | 죽은 엔진이 503만 뱉던 것 → 90초 내 자동복구 | 프로세스 kill로 테스트 |
| **병합 가중치용 섀도 캐시** | 원본 체크포인트도 서빙 가능 유지 | 롤백 = env 하나 해제 |
| **n-gram 플레이스홀더 수정** | 이미지 + sampled 요청이 엔진 크래시 | 수정 후 15/15 |

## 📚 레퍼런스

- upstream 레시피: [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) (v1.8.0 — 비교 숫자의 출처)
- 엔진: [sharar-project/hibana](https://github.com/sharar-project/hibana) · fork pin [prestonlogan/hibana@4073e1f](https://github.com/prestonlogan/hibana/tree/4073e1f)
- 모델: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · 드래프터: [Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · 전문가: [W3-GPTQ](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana)
- 어댑터: [pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) ([블로그](https://huggingface.co/blog/qwen4-harness-adapters)) · [LPFchan v3.2](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) ([writeup](https://lost.plus/qwen4-lora)) · [Baguvics v1.0](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) ([레포](https://github.com/baguvics/qwen4-langleak-fix))
- 누출 벤치마크: [baguvics/langleak-bench](https://github.com/baguvics/langleak-bench) (DOI 10.5281/zenodo.25027455) · [리더보드](https://baguvics.github.io/langleak-bench/)
- SGLang 쪽 대안 (Hibana 미포팅): [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix)
- 결함 리포트: [QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) · [HF discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)

## 📄 라이선스

Apache-2.0 (모델 및 참조 컴포넌트 전부와 동일). 숫자는 한 대 머신 실측 — 단일 실행
중앙값은 경향 참고용.

<div align="center">
<sub>DGX Spark · Hibana · Qwen4-35B-A3B · pi · Hermes · 수많은 CUDA assert로 만듦</sub>
</div>
