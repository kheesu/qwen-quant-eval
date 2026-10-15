# SWE-bench Verified: BF16 shard_01, seeds 42–44

같은 50문제에 대한 Qwen3.6-27B BF16 실험 3개의 완료 결과를 보존한 묶음입니다. 원본 캠페인 폴더 5개를 seed별 아카이브 3개로 압축했으며, 준비 과정과 실패한 시도도 함께 보존했습니다. 최종 분석에 사용할 150개 결과는 `per_task.csv`의 run 경로로 구분합니다.

## 결과 요약

| Seed | 엔진 | 모델 형식 | 해결 | 미해결 | 완료 | 해결률 | Budget exhausted |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | llama.cpp | BF16 GGUF | 30 | 20 | 50 | 60% | 15 |
| 43 | vLLM TP4 | BF16 safetensors | 32 | 18 | 50 | 64% | 11 |
| 44 | vLLM TP4 | BF16 safetensors | 29 | 21 | 50 | 58% | 10 |

각 캠페인의 최종 `campaign_summary.json`에서 `unscored`는 0입니다. 이 값에는 예산 초과로 종료되어 0점 처리된 결과 36개가 포함됩니다. 공식 SWE-bench `report.json`이 있는 결과는 seed42 35개, seed43 39개, seed44 40개로 총 114개입니다. `per_task.csv`의 `termination_reason`과 `official_report_count`로 구분할 수 있습니다.

## 입력과 실행 조건

- Benchmark: SWE-bench Verified, test split.
- 문제 집합: `shard_01`, 정렬한 전체 instance ID의 `[1::10]`, 50개. 정확한 ID는 `subset.json`에 있습니다.
- 코드 기준 커밋: `8c9f389559748645137f95d2291483515d1be4e1`, 브랜치 `final-swebench-verified`.
- 당시 수정 사항과 실행 환경은 각 run의 `git.json`, `resolved_config.yaml`, `environment.json`, 캠페인 내 패치와 실행기에 보존되어 있습니다. 기준 커밋만으로 실행 환경 전체를 나타내지는 않습니다.
- Sampling: temperature `0.6`, top_p `0.95`, top_k `20`, generation seed `42` / `43` / `44`.
- Context length: `131072`; max output tokens: `126976`; concurrency: `1`.
- Harness: mini-SWE-agent, profile `calls75-wall3600s-tools300` — 모델 호출 75회, 풀이 시간 3600초, 도구 실행 제한 300초.
- seed42 모델: `unsloth/Qwen3.6-27B-GGUF`, revision `82d411acf4a06cfb8d9b073a5211bf410bfc29bf`, BF16 GGUF, KV cache `f16_f16`.
- seed43/44 모델: `Qwen/Qwen3.6-27B`, revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, BF16 safetensors, vLLM `0.25.1`, TP `4`, KV cache `bf16_bf16`.

seed42와 seed43/44는 엔진, 모델 파일 형식, KV cache 정밀도, seed 등 실행 조건이 다릅니다. 정확도나 시간 차이를 엔진 하나 또는 양자화 하나의 인과 효과로 해석할 수 없습니다. 입력, 모델 파일 해시, 저장된 Docker 이미지 digest, 실행 설정과 시간 비교 기록은 아카이브 안에 보존했습니다.

## 파일 구성

| 파일 | 내용 | 저장 방식 |
| --- | --- | --- |
| `seed42-llama-cpp.tar.zst` | seed42 첫 1문제와 나머지 49문제의 원본 폴더 | Git LFS |
| `seed43-vllm-tp4.tar.zst` | seed43 첫 1문제와 나머지 49문제의 원본 폴더 | Git LFS |
| `seed44-vllm-tp4.tar.zst` | seed44 전체 50문제의 원본 폴더 | Git LFS |
| `summary.csv` | seed별 결과, 풀이 시간 합계, 호출 수와 생성 토큰 수 | Git |
| `per_task.csv` | 최종 150개 결과와 아카이브 내 run·trajectory 상대 경로 | Git |
| `subset.json` | 문제 ID 50개와 선정 방법 | Git |
| `provenance.json` | 원본 폴더, 모델 출처, 압축 크기와 검증 내역 | Git |
| `seed*-source-files.sha256` | 원본 파일 5,958개의 SHA-256 | Git |
| `SHA256SUMS` | 이 폴더의 아카이브와 메타데이터 파일 SHA-256 | Git |

원본 폴더에는 모델 응답, 도구 호출, trajectory, 생성 패치, 존재하는 공식 채점 보고서와 테스트 출력, 실행 설정, 환경 및 시간 기록이 포함됩니다. 모델 가중치와 Docker 이미지는 이 묶음에 포함하지 않습니다.

압축파일 3개 합계: **15,383,612 bytes**. 압축 전 원본 일반 파일 합계: **270,964,420 bytes**. 디렉터리 메타데이터를 포함하는 `du` 결과와는 크기가 다를 수 있습니다.

## 다운로드 및 확인

Git LFS가 설치된 환경에서 실행합니다.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch results \
  https://github.com/kheesu/qwen-quant-eval.git qwen-quant-results
cd qwen-quant-results
git lfs install --local
git lfs pull --include="campaigns/bf16-shard01-20261012/*.tar.zst" --exclude=""
cd campaigns/bf16-shard01-20261012
```

Linux에서는 `sha256sum -c SHA256SUMS`, macOS에서는 `shasum -a 256 -c SHA256SUMS`로 확인할 수 있습니다.

`zstd`와 `tar`가 있는 환경에서는 다음과 같이 풉니다.

```bash
mkdir -p extracted
zstd -dc seed42-llama-cpp.tar.zst | tar -xf - -C extracted
zstd -dc seed43-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed44-vllm-tp4.tar.zst | tar -xf - -C extracted
```

압축을 풀면 seed42/43의 첫 1문제와 나머지 49문제가 각각 별도 폴더로 복원됩니다. seed44는 폴더 하나입니다. 아카이브 내부의 원본 기록에 남아 있는 서버 절대 경로는 당시 경로이며, 로컬에서 결과를 찾을 때는 `per_task.csv`의 상대 경로를 사용합니다.

seed43 첫 문제의 최종 결과는 `runs_context_cap/` 아래 run입니다. 같은 폴더의 이전 시도는 원본 보존용이며 최종 150개 집계에 중복 포함하지 않습니다.

## 보존 및 검증

2026-10-15에 서버 NAS의 완료된 BF16 결과만 읽어 별도 export 폴더에 압축했습니다. 압축 전후 5,958개 원본 파일의 해시·크기·수정 시간이 동일함을 확인했습니다. 로컬 다운로드 후 아카이브 SHA-256과 내부 파일 5,958개의 SHA-256을 원본 목록과 대조했습니다.

이 폴더는 캠페인 단위 보존 묶음입니다. 기존 `scripts/sync_results.sh`가 처리하는 최상위 `runs/<run_id>.tar.zst` 형식과 경로가 다르므로 위 다운로드·압축 해제 절차를 사용합니다.
