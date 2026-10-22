# SWE-bench Verified: IQ2_M shard_01, seeds 42–44

Qwen3.6-27B IQ2_M GGUF(Q2)를 vLLM TP4로 실행한 결과150개입니다. 같은50문제를 생성 seed42/43/44로 평가했습니다. 원본 로그·trajectory·최종 제출물·채점 출력·실행 환경과 중단·재개 기록을 시드별로 보존했습니다. 최종 집계 대상은 `per_task.csv`에 있는150개 outcome입니다.

## 결과 요약

| Seed | 해결 | 미해결 | 미채점 | 처리 | Budget exhausted | 공식 report.json |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 28 | 22 | 0 | 50 | 15 | 35 |
| 43 | 28 | 22 | 0 | 50 | 15 | 35 |
| 44 | 26 | 23 | 1 | 50 | 16 | 33 |
| 합계 | 82 | 67 | 1 | 150 | 46 | 103 |

150회 중149회에 해결/미해결 결과가 있고1회는 미채점입니다. 예산 초과(`budget_exhausted`)46회는 미해결67회에 포함되며 공식 `report.json` 없이0점 처리됐습니다. 나머지103개 `report.json`의 resolved 값은 원본 결과와 일치합니다. 해결률을 계산할 때 분모가 전체150회인지 채점 결과149회인지 명시해야 합니다.

### 미채점1회

seed44 `django__django-15382`는 diff 대신 소스 코드 일부1906바이트를 최종 제출했습니다. Native submission, 저장된 `model_patch.diff`, 실제 evaluator prediction이 일치하고, 공식 harness는 patch syntax를 거부했습니다. 원본의 `state=unscored`, `passed=null`, `validator_score=null`을 보존했습니다. 이전 도구 출력에 있던 diff로 바꾸거나 재생성·재채점하지 않았습니다. 이1회는 미해결67회에 포함되지 않습니다.

`unscored_diagnosis.json`에 진단과 제출물 해시가 있습니다. 실제 제출물·trace·오류 로그는 seed44 run, 진단 사본은 같은 아카이브의 `reviewed-unscored/`에 있습니다.

## 실행 조건과 출처

- Benchmark: SWE-bench Verified test, `shard_01`. 정렬한 전체 instance ID의 `[1::10]`으로 선택한50개이며 정확한 ID는 `subset.json`에 있습니다. 기존 BF16/Q8/Q4와 동일한 문제와 저장된 Docker 이미지 digest를 사용했습니다.
- 코드 기준: `final-swebench-verified`, commit `8c9f389559748645137f95d2291483515d1be4e1`. 당시 수정 사항은 run의 `git.json`, `resolved_config.yaml`, 공유 frozen source 파일에 보존돼 있습니다.
- Model: `bartowski/Qwen_Qwen3.6-27B-GGUF`, revision `4612927928b49982f8319dc3e2e6f62b9b73b192`, `Qwen_Qwen3.6-27B-IQ2_M.gguf`.
- Checkpoint SHA256: `df70ee8d55f6fa6e3e12ebbd5752657540d187b507883904a351379b217748ee`.
- Engine: vLLM `0.25.1`, TP4, RTX3090 4장. 공식 `vllm-gguf-plugin` commit `e2b8ad532b8b5ea175100202c30430c1d2b5e6a8`. Activation/KV cache는 BF16이며 MTP speculative decoding은 사용하지 않았습니다.
- Tokenizer/config/chat template: 고정된 `Qwen/Qwen3.6-27B` BF16 디렉터리의 외부 파일. 모델 manifest의 embedded/candidate 표기보다 실제 launch args와 검증 기록을 우선합니다.
- Sampling: temperature `0.6`, top_p `0.95`, top_k `20`, 요청별 seed42/43/44. 서버 기본 seed42, 각 평가 전 prefix cache 초기화.
- Context `131072`, max output tokens `126976`, concurrency `1`. 정식 평가의 thinking은 canonical template 기본값을 유지했고 호환성 확인용 호출만 thinking을 껐습니다.
- Harness: mini-SWE-agent `calls75-wall3600s-tools300`. 모델 호출75회·풀이 시간3600초·도구 실행300초 제한. 호출·토큰 수는 보존된 하네스 기록 기준입니다.

[BF16](../bf16-shard01-20261012/) seed42는 llama.cpp BF16 GGUF이고 seed43/44는 vLLM BF16 safetensors입니다. [Q8](../q8-shard01-20261016/)과 [Q4](../q4-shard01-20261022/)를 비교할 때도 엔진·포맷·체크포인트 출처를 함께 확인해야 합니다. Q4와 IQ2_M은 같은 bartowski revision을 사용했습니다.

## 중단·재개와 완료

처음87개 결과를 저장한 뒤 `psf__requests-1724` seed42가 미완료 상태로 남았습니다. 서버 연결 복구 후 실행 프로세스가 없음을 확인했고, 사용자 지시로2026-10-22에 남은63개 조건을 재개했습니다. 기존87개 IQ2 결과는 재실행하지 않았습니다. 미완료 조건은 기록을 보존한 뒤 새 시도로 시작했습니다.

원래 미완료 run의 manifest·상태·이벤트와 task 기록은 seed42 아카이브에 보존돼 있습니다. 이 첫 시도에는 저장된 trajectory나 terminal outcome이 없으며, 최종150개 집계에서 제외됩니다. 과거 `RUNNING` 표시는 당시 원본 상태입니다. 최종 완료 상태는 재개 기록의 `finished.json`과150개 outcome을 확인해야 합니다.

Q2의 마지막 결과는2026-10-22 22:32 KST에 저장됐고 모델 서버도 정상 종료됐습니다. 재개 폴더의 `finished.json`은 Q8/Q4/Q2 전체450회 캠페인 기록이므로 Q2 단독 결과는 이 디렉터리의 CSV와 outcome 인덱스로 확인합니다.

## 파일 구성

| 파일 | 내용 | 저장 |
| --- | --- | --- |
| `seed42-vllm-tp4.tar.zst` | seed42 task/run, 공통 입력·소스, 최초/재개 서버 기록, 중단된 시도와 재개 이력 | Git LFS |
| `seed43-vllm-tp4.tar.zst` | seed43 원본 task/run | Git LFS |
| `seed44-vllm-tp4.tar.zst` | seed44 원본 task/run, 미채점1회와 진단 사본 | Git LFS |
| `summary.csv`, `per_task.csv` | 시드별 집계, 최종150개 결과와 아카이브 내부 경로 | Git |
| `terminal_outcomes.json`, `subset.json` | 원본150개 outcome(null 포함), 동일한50개 문제 ID | Git |
| `provenance.json`, `unscored_diagnosis.json` | 출처·압축 정보, 미채점 진단 | Git |
| `seed*-source-files.sha256`, `SHA256SUMS` | 내부 원본 파일과 배포 파일의 SHA256 | Git |
| `verification.json` | 다운로드 후 내부 파일·결과·공식 보고서 확인 기록 | Git |

공통 입력은 seed42에 한 번 포함했습니다. 모델 가중치·Docker 이미지·다른 모델의 task/run 결과는 포함하지 않습니다. 서버 절대 경로 대신 `per_task.csv`의 아카이브 상대 경로로 로컬 결과를 찾을 수 있습니다.

## 다운로드와 복원

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch results \
  https://github.com/kheesu/qwen-quant-eval.git qwen-quant-results
cd qwen-quant-results
git lfs install --local
git lfs pull --include="campaigns/q2-shard01-20261022/*.tar.zst" --exclude=""
cd campaigns/q2-shard01-20261022
sha256sum -c SHA256SUMS
mkdir -p extracted
zstd -dc seed42-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed43-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed44-vllm-tp4.tar.zst | tar -xf - -C extracted
```

macOS에서는 `sha256sum` 대신 `shasum -a 256 -c SHA256SUMS`를 사용할 수 있습니다. 기존 `scripts/sync_results.sh`의 최상위 runs 형식과 별개인 캠페인 보존 묶음입니다.

## 보존과 검증

압축파일3개 합계는 **17,324,566 bytes**입니다. 원본 및 별도 진단 파일 **5,398개**, **303,724,343 bytes**를 보존했습니다. 모든 포함 파일은 압축 전후 SHA256·크기·수정 시간이 같았고, 공유 소스는 실행 당시 frozen hashes와 일치했습니다. 다운로드 후 전체 내부 파일 해시, 최종150개 결과와103개 공식 보고서를 독립적으로 대조했습니다. 서버 원본은 유지했습니다.
