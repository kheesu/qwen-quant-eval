# SWE-bench Verified: Q4_K_M shard_01, seeds 42–44

Qwen3.6-27B Q4_K_M GGUF를 vLLM TP4로 실행한 결과150개입니다. 같은50문제를 생성 seed42/43/44로 평가했습니다. 시드별 아카이브에 원본 로그·trajectory·제출물·채점 출력·실행 환경을 보존했습니다. 최종 집계 대상은 `per_task.csv`로 구분합니다.

## 결과 요약

| Seed | 해결 | 미해결 | 미채점 | 처리 | Budget exhausted | 공식 report.json |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 32 | 18 | 0 | 50 | 10 | 40 |
| 43 | 30 | 19 | 1 | 50 | 11 | 38 |
| 44 | 30 | 20 | 0 | 50 | 8 | 42 |
| 합계 | 92 | 57 | 1 | 150 | 29 | 120 |

총150회 중149회에 해결/미해결 결과가 있고1회는 미채점입니다. 예산 초과(`budget_exhausted`)29회는 미해결57회에 포함되며 공식 `report.json` 없이0점 처리됐습니다. 나머지120개 `report.json`의 resolved 값은 원본 결과와 일치합니다. 해결률을 계산할 때150회 전체를 분모로 삼는지, 채점 결과149회만 사용하는지 명시해야 합니다.

### 미채점 원본1회

seed43의 `django__django-11815`는 최종 제출물로 diff 대신 `Need to create patch first` 문장을 반환했습니다. Native submission, 저장된 `model_patch.diff`, 실제 evaluator prediction이 일치합니다. 공식 컨테이너가 시작됐지만 patch syntax를 거부하여 instance 결과가 errored/unevaluated로 기록됐습니다.

원본 outcome의 `state=unscored`, `passed=null`, `validator_score=null`을 그대로 보존했습니다. 이전 도구 출력에 있던 diff로 교체하거나 재생성·재채점하지 않았습니다. 이1회를 미해결57회에 포함하지 않습니다. 원본 제출물과 오류 로그는 seed43 run에 있으며, 검토 기록은 같은 아카이브의 `reviewed-unscored/` 아래에 있습니다.

## 실행 조건과 출처

- Benchmark: SWE-bench Verified test, `shard_01`. 정렬한 전체 instance ID의 `[1::10]`으로 선택한50개입니다. 정확한 ID는 `subset.json`에 있으며 기존 BF16/Q8과 동일한 문제와 저장된 Docker 이미지 digest를 사용했습니다.
- 코드 기준: `final-swebench-verified`, commit `8c9f389559748645137f95d2291483515d1be4e1`. 각 run의 `git.json`, `resolved_config.yaml`과 공유 frozen source 파일에 당시 수정 사항이 보존돼 있습니다.
- Model: `bartowski/Qwen_Qwen3.6-27B-GGUF`, revision `4612927928b49982f8319dc3e2e6f62b9b73b192`, `Qwen_Qwen3.6-27B-Q4_K_M.gguf`.
- Checkpoint SHA256: `8739a0cbb80036e5dbdced2085f142b8ba86e3235db8b8039b3769fe5fc70843`.
- Engine: vLLM `0.25.1`, TP4, RTX3090 4장. 공식 `vllm-gguf-plugin` commit `e2b8ad532b8b5ea175100202c30430c1d2b5e6a8`. Activation/KV cache: BF16. MTP speculative decoding은 사용하지 않았습니다.
- Tokenizer/config/chat template: 고정된 `Qwen/Qwen3.6-27B` BF16 디렉터리의 외부 파일을 사용했습니다. 모델 manifest의 embedded/candidate 표기보다 실제 launch args와 검증 기록을 우선합니다.
- Sampling: temperature `0.6`, top_p `0.95`, top_k `20`; 요청별 seed `42`/`43`/`44`. 공유 서버 기본 seed는42이며 각 평가 전에 prefix cache를 초기화했습니다.
- Context `131072`, max output tokens `126976`, concurrency `1`. 정식 평가의 thinking은 canonical template 기본값을 유지했습니다. 서버 호환성 확인용 호출만 thinking을 껐습니다.
- Harness: mini-SWE-agent `calls75-wall3600s-tools300`, 모델 호출75회·풀이 시간3600초·도구 실행300초 제한. 호출 수와 토큰 수는 보존된 하네스 기록 기준입니다.

[기존 BF16 결과](../bf16-shard01-20261012/) 중 seed42는 llama.cpp BF16 GGUF, seed43/44는 vLLM BF16 safetensors입니다. [Q8 결과](../q8-shard01-20261016/)는 vLLM GGUF이며 Q4와 체크포인트 제공자가 다릅니다. 비교할 때 엔진·포맷·체크포인트 출처의 차이를 함께 확인해야 합니다.

## 파일 구성

| 파일 | 내용 | 저장 |
| --- | --- | --- |
| `seed42-vllm-tp4.tar.zst` | seed42 원본 task/run, 공통 입력·소스·Q4 호환성/서버 기록, 메타데이터 검증 수정 이력 | Git LFS |
| `seed43-vllm-tp4.tar.zst` | seed43 원본 task/run, 미채점1회의 원본과 검토 기록 | Git LFS |
| `seed44-vllm-tp4.tar.zst` | seed44 원본 task/run | Git LFS |
| `summary.csv` | 시드별 결과·시간 합계·호출·토큰 수 | Git |
| `per_task.csv` | 최종150개 결과와 아카이브 내부 outcome/run/trajectory 경로 | Git |
| `terminal_outcomes.json` | 원본150개 outcome 내용, null 값 포함 | Git |
| `subset.json` | 동일하게 평가한50개 문제 ID | Git |
| `provenance.json` | 모델·코드·플러그인 출처, 압축 크기, 원본 보존 내역 | Git |
| `seed*-source-files.sha256` | 각 아카이브 원본 파일 SHA256 | Git |
| `verification.json` | 다운로드 후 내부 파일·최종 결과·공식 보고서를 확인한 기록 | Git |
| `SHA256SUMS` | 이 디렉터리 파일별 SHA256, 자기 자신 제외 | Git |

공유 입력은 seed42 아카이브에 한 번만 포함합니다. 모델 가중치, Docker 이미지, 실행 중인 Q2 결과와 변경되는 전체 캠페인 요약은 포함하지 않습니다. 각 아카이브는 기존 `gguf-vllm-remaining450-20261014T083500Z/` 아래 해당 시드의 task/run을 복원합니다. 원본 JSON의 서버 절대 경로 대신 `per_task.csv`의 상대 경로로 로컬 결과를 찾을 수 있습니다.

## 다운로드와 복원

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch results \
  https://github.com/kheesu/qwen-quant-eval.git qwen-quant-results
cd qwen-quant-results
git lfs install --local
git lfs pull --include="campaigns/q4-shard01-20261022/*.tar.zst" --exclude=""
cd campaigns/q4-shard01-20261022
sha256sum -c SHA256SUMS
mkdir -p extracted
zstd -dc seed42-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed43-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed44-vllm-tp4.tar.zst | tar -xf - -C extracted
```

macOS에서는 `sha256sum` 대신 `shasum -a 256 -c SHA256SUMS`를 사용할 수 있습니다. 현재 `scripts/sync_results.sh`의 최상위 runs 형식과 별개인 캠페인 보존 묶음입니다.

## 보존과 검증

압축파일3개 합계는 **17,755,836 bytes**입니다. 원본 일반 파일 **5,495개**, **284,158,814 bytes**를 보존했습니다.

완료된 Q4 원본을 읽어 NAS의 새 export에 압축했습니다. 모든 포함 파일은 압축 전후 SHA256·크기·수정 시간이 동일하며, 공유 소스는 Q4 실행 당시의 frozen hashes와 일치합니다. 이 컴퓨터에서 압축파일과 모든 내부 파일 해시, 최종150개 결과와120개 공식 보고서를 다시 대조했습니다. 서버 원본을 수정하지 않았고 진행 중인 Q2 실험은 계속 실행됩니다.
