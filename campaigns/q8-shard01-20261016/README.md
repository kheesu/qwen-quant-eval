# SWE-bench Verified: Q8_0 shard_01, seeds 42–44

Qwen3.6-27B Q8_0 GGUF를 vLLM TP4로 실행한 완료 결과 150개입니다. 같은 50문제를 생성 seed42/43/44로 평가했습니다. 시드별 아카이브에 원본 로그·trajectory·패치·채점 출력·실행 환경을 보존했으며, 최종 집계 대상은 `per_task.csv`로 구분합니다.

## 결과 요약

| Seed | 해결 | 미해결 | 완료 | 해결률 | Budget exhausted | 공식 report.json |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 31 | 19 | 50 | 62% | 8 | 42 |
| 43 | 33 | 17 | 50 | 66% | 8 | 42 |
| 44 | 32 | 18 | 50 | 64% | 12 | 38 |
| 합계 | 96 | 54 | 150 | 64% | 28 | 122 |

미채점(`unscored`)은 0입니다. 다만 완료 150개 중 28개는 예산 초과(`budget_exhausted`)로 종료돼 0점 처리됐으며 공식 채점 보고서가 없습니다. 나머지 122개 `report.json`의 resolved 값이 최종 결과와 일치함을 확인했습니다. `per_task.csv`의 `termination_reason`, `official_report_count`로 구분할 수 있습니다. 예산 초과 28개는 미해결 54개에 포함됩니다.

## 실행 조건과 출처

- Benchmark: SWE-bench Verified test, `shard_01`. 정렬한 전체 instance ID의 `[1::10]`으로 선택한 50개이며 정확한 ID는 `subset.json`에 있습니다. 기존 BF16과 동일한 문제와 저장된 Docker 이미지 digest를 사용했습니다.
- 코드 기준: `final-swebench-verified`, commit `8c9f389559748645137f95d2291483515d1be4e1`. 각 run의 `git.json`, `resolved_config.yaml`과 공유된 frozen source 파일이 당시 수정 사항을 함께 보존합니다.
- Model: `unsloth/Qwen3.6-27B-GGUF`, revision `82d411acf4a06cfb8d9b073a5211bf410bfc29bf`, `Qwen3.6-27B-Q8_0.gguf`.
- Checkpoint SHA256: `f93f517f38e696d35a1a7df2c0e3155a64f4c4dcd662107a146ae263f7fb14ce`.
- Engine: vLLM `0.25.1`, TP4, RTX3090 4장. 공식 `vllm-gguf-plugin` commit `e2b8ad532b8b5ea175100202c30430c1d2b5e6a8`. Activation/KV cache: BF16. MTP는 사용하지 않았습니다.
- Tokenizer/config/chat template: 고정한 `Qwen/Qwen3.6-27B` BF16 디렉터리의 외부 파일을 사용했습니다. 모델 manifest의 embedded 표기보다 실제 launch args와 resolved config를 우선합니다.
- Sampling: temperature `0.6`, top_p `0.95`, top_k `20`; 요청별 seed `42`/`43`/`44`. 공유 서버 기본 seed는 `42`이며 각 평가 전 prefix cache를 초기화했습니다.
- Context `131072`, max output tokens `126976`, concurrency `1`. 정식 평가의 thinking은 canonical template 기본값을 유지했습니다. 서버 호환성 확인용 호출만 thinking을 껐습니다.
- Harness: mini-SWE-agent `calls75-wall3600s-tools300`, 모델 호출75회·풀이 시간3600초·도구 실행300초 제한. 호출 수와 토큰 수는 보존된 하네스 기록 기준입니다.

[기존 BF16 결과](../bf16-shard01-20261012/) 중 seed42는 llama.cpp BF16 GGUF이고 seed43/44는 vLLM BF16 safetensors입니다. Q8 전체는 vLLM GGUF이므로 BF16 seed42와 비교할 때 엔진 차이가 함께 포함됩니다. 파일 형식·체크포인트 출처도 기록을 확인해 해석해야 합니다.

## 파일 구성

| 파일 | 내용 | 저장 |
| --- | --- | --- |
| `seed42-vllm-tp4.tar.zst` | seed42 원본 task/run + 공통 입력·소스·Q8 호환성/서버 기록 | Git LFS |
| `seed43-vllm-tp4.tar.zst` | seed43 원본 task/run | Git LFS |
| `seed44-vllm-tp4.tar.zst` | seed44 원본 task/run + 이전 사용자 중단 시도의 보존 기록 | Git LFS |
| `summary.csv` | 시드별 결과·시간 합계·호출·토큰 수 | Git |
| `per_task.csv` | 최종150개 결과와 아카이브 내부 outcome/run/trajectory 경로 | Git |
| `terminal_outcomes.json` | 완료150개 원본 outcome 내용 | Git |
| `subset.json` | 동일하게 평가한50개 문제 ID | Git |
| `provenance.json` | 모델·코드·플러그인 출처, 압축 크기, 원본 보존 내역 | Git |
| `seed*-source-files.sha256` | 각 아카이브의 원본 일반 파일 SHA256 | Git |
| `verification.json` | 로컬에서 내부 파일·최종 결과·공식 보고서를 확인한 기록 | Git |
| `SHA256SUMS` | 이 디렉터리의 파일별 SHA256(자기 자신 제외) | Git |

압축파일3개 합계는 **18,197,320 bytes**입니다. 원본 일반 파일 **5,514개**, **281,329,951 bytes**를 보존했습니다. 공유 입력은 seed42 아카이브에 한 번만 포함하므로 이 파일이 가장 큽니다. 모델 가중치와 Docker 이미지는 포함하지 않습니다.

각 아카이브는 기존 `gguf-vllm-remaining450-20261014T083500Z/` 경로 아래 해당 시드의 task/run을 복원합니다. seed44의 이전 중단 시도는 `attempt-history/` 아래에 있습니다. 중단 시도와 기타 이전 run은 최종150개 집계에 중복 포함하지 않습니다.

## 다운로드와 복원

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch results \
  https://github.com/kheesu/qwen-quant-eval.git qwen-quant-results
cd qwen-quant-results
git lfs install --local
git lfs pull --include="campaigns/q8-shard01-20261016/*.tar.zst" --exclude=""
cd campaigns/q8-shard01-20261016
sha256sum -c SHA256SUMS
mkdir -p extracted
zstd -dc seed42-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed43-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed44-vllm-tp4.tar.zst | tar -xf - -C extracted
```

macOS에서는 `sha256sum` 대신 `shasum -a 256 -c SHA256SUMS`를 사용할 수 있습니다. 원본 JSON에 남은 서버 절대 경로 대신 `per_task.csv`의 아카이브 상대 경로를 사용하면 로컬 결과를 찾을 수 있습니다. 현재 `scripts/sync_results.sh`의 최상위 runs 형식과 다른 캠페인 단위 보존 묶음입니다.

## 보존 범위와 검증

2026-10-16에 완료된 Q8 경로만 읽어 NAS의 별도 export에 압축했습니다. 압축 전후 모든 포함 파일의 SHA256·크기·수정 시간이 동일했습니다. 이 컴퓨터로 받은 뒤 압축파일 해시와 내부5,514개 파일 해시, 최종150개 결과 경로, 공식 보고서122개를 다시 대조했습니다.

공유 소스는 Q8 실행 당시의 `frozen_source_hashes.json`과 일치합니다. Q4 재개를 위해 나중에 수정된 `metadata_check.py`는 Q8 당시의 백업 사본으로 export에만 포함했습니다. Q4/Q2의 진행 중 결과와 변경된 현재 캠페인 요약은 이 집계에 포함하지 않았습니다. 서버 원본과 실행 중인 후속 실험은 수정하지 않았습니다.
