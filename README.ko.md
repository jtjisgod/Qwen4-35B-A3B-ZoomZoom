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

## 📊 결과

**처리량** (GB10, 드라이버 580.178.04, Hibana `4073e1f`, 모델 `7d83fac3`, 3회 중앙값 — greedy 편차 ±1% 이내. raw: `bench/bench_result.json`):

| 워크로드 | 이 리포 | upstream fast | upstream prose | upstream standard |
|---|---:|---:|---:|---:|
| 프로즈 (greedy) | **218.7** | 140.5 | 158.1 | 95.4 |
| 프로즈 (sampled) | **160.9** | 131.1 | 147.0 | 87.8 |
| 코드 (greedy) | **274.9** | 175.2 | 199.6 | 120.4 |
| 에이전트 턴 (sampled, thinking on) | **225.4** | 195.8 | 172.6 | 106.5 |

**품질 게이트**: `tools/check.py` **9/9** (툴콜 round-trip·스트리밍·이미지·thinking on/off),
리스트 300개 복사 **5/5 정확·루프 0**, 위젯 문제/strawberry 정답, 30K 토큰 프롬프트·동시 4요청
**OOM 없음**.

**GB10 통합메모리 안전장치 3층**: Hibana 자체 메모리 가드(host floor 10GiB, 프리즈 전 종료) →
`memguard.py` + `earlyoom` → `watch-fast.sh` 워치독(health 90초 실패 시 강제 재시작).
실측 피크: 서빙 + 동시 4세대에서 95/121 GiB. KV 풀 2.5M 토큰 = 256K 세션 8개 동시 보장.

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
