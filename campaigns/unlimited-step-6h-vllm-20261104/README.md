# SWE-bench Verified: step 제한 해제 재실행 (shard_01, 부분 결과)

원래 `shard_01` 평가에서 mini-SWE-agent의 75회 호출 제한에 도달해 실패한 실행 135건을, **step 제한 없이·풀이 시간 6시간으로** 다시 평가한 결과입니다. 모든 조건을 vLLM TP4로 통일했습니다. 이 묶음에는 지금까지 처리된 **93건**이 들어 있고, IQ2_M 42건은 서버 장애 조사를 위해 보류 중입니다.

## 결과 요약

| 모델 | seed 42 | seed 43 | seed 44 | 처리 | 해결 | 미해결 | 미채점 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 13/13 | 11/11 | 10/10 | 34/34 | 19 | 13 | 2 |
| Q8_0 | 8/8 | 8/8 | 12/12 | 28/28 | 12 | 15 | 1 |
| Q4_K_M | 10/10 | 11/11 | 7/7 | 28/28 | 14 | 11 | 3 |
| IQ2_M | 3/15 | 0/14 | 0/16 | 3/45 | 1 | 1 | 1 |
| 합계 |  |  |  | **93/135** | **46** | **40** | **7** |

표의 seed 칸은 처리/대상 건수입니다. 대상 93건은 원래 실행에서 **모두 75회 제한에 걸려 패치를 제출하지 못해 실패**한 실행입니다(`LimitsExceeded` 80건, BF16 seed 42의 llama.cpp 실행에서 제한 도달 후 입력 대기로 시간 초과된 13건). 재실행에서 46건이 해결됐고, 그중 **24건은 75회를 넘겨 해결**했습니다(BF16 8건, Q8_0 5건, Q4_K_M 11건).

이 묶음은 제한에 걸렸던 실행만 모은 것이므로 모델별 문제 구성이 다릅니다. 표의 수치로 양자화 간 성능을 비교하면 안 됩니다. 원래 `shard_01` 전체 결과와 합쳐 해석할 때는 `per_task.csv`의 `baseline_*` 열로 원래 실행과 1:1 대응시킬 수 있습니다.

### 미채점 7건

| 분류 | 모델 · seed | 문제 | 내용 |
| --- | --- | --- | --- |
| 컨텍스트 초과 | BF16 · 42 | `django__django-15629` | 166회 호출 후 131,072토큰 초과(`ContextWindowExceededError`) |
| 컨텍스트 초과 | Q4_K_M · 42 | `django__django-15957` | 155회 호출 후 초과 |
| 컨텍스트 초과 | Q8_0 · 44 | `django__django-12965` | 166회 호출 후 초과 |
| 컨텍스트 초과 | Q4_K_M · 44 | `django__django-15957` | 204회 호출 후 초과 |
| 실행 오류 | BF16 · 42 | `django__django-15957` | 실행기 재시작 과정에서 시작 기록만 남고 결과가 없음. 재시도하지 않음 |
| 실행 오류 | IQ2_M · 42 | `django__django-12965` | 서버 다운으로 풀이 중단. 재시도하지 않음 |
| 패치 형식 오류 | Q4_K_M · 44 | `django__django-14351` | 132회 호출 후 제출. 공식 harness가 `Patch Apply Failed: Only garbage was found in the patch input`으로 거부 |

컨텍스트 초과는 원본 trajectory의 종료 상태로 판정했고, 원본 `outcome.json`의 `state=unscored`는 그대로 두었습니다. 패치 형식 오류 1건은 모델이 유효하지 않은 diff를 낸 경우라, 분석에서 미해결로 볼지 별도로 정해야 합니다. 해결률의 분모가 처리 93건인지 채점 86건인지 명시해야 합니다.

## 실행 조건

- **대상**: 원래 `shard_01` 실행 중 75회 제한에 도달한 135건. 목록과 원래 실행 경로는 `selection.json`에 있습니다.
- **코드 기준**: `final-swebench-verified`, commit `8c9f389559748645137f95d2291483515d1be4e1`. 별도 worktree의 수정 사항은 seed 42 아카이브의 `workspace-provenance/git-diff.patch`에 있습니다.
- **Harness**: mini-SWE-agent 2.4.5. `step_limit=0`(무제한), 풀이 시간 21,600초, 외부 종료 제한 21,660초, 명령당 60초. 그 외 harness 설정은 원래와 같습니다.
- **Engine**: vLLM 0.25.1, TP4, RTX 3090 4장. GGUF는 `vllm-gguf-plugin` commit `e2b8ad532b8b5ea175100202c30430c1d2b5e6a8`, 토크나이저·chat template은 BF16 디렉터리의 외부 파일입니다.
- **Sampling**: temperature 0.6, top_p 0.95, top_k 20, min_p 0, 요청·서버 seed를 조건 seed와 일치. 각 평가 전 prefix cache 초기화. Context 131,072, max output 126,976, concurrency 1.
- **모델·체크포인트**: `provenance.json`의 `models`에 경로와 SHA256이 있습니다. 원래 실험과 같은 파일을 사용했습니다.

### 원래 실행과 다른 점

- step 제한(75회 → 없음)과 풀이 시간(3,600초 → 21,600초)을 함께 바꿨습니다.
- **BF16 seed 42**는 원래 llama.cpp BF16 GGUF였고 이번에는 vLLM BF16 safetensors입니다. 이 13건의 변화는 step 제한 해제만의 효과로 볼 수 없습니다.
- 34번째 평가부터 작업 컨테이너에 메모리 32GB(스왑 없음)·프로세스 4,096개 제한을, 실행기와 vLLM에 `nice 10`, 컨테이너에 CPU 가중치 10을 적용했습니다(`resource_limits.json`). 이후 59건의 컨테이너 최대 메모리는 2.86GB, 강제 종료 0회였고 서버 CPU 사용률은 8% 미만이었습니다. 이 제한이 결과에 영향을 준 사례는 없습니다.

## IQ2_M 보류와 서버 장애

IQ2_M을 실행하던 중 서버가 세 번 멈췄습니다(2026-10-18 05:13, 11-05 22:15, 11-09 20:01 KST 전후). 세 번째는 30초 간격 서버 기록(`monitor/host.jsonl`)이 남아 있으며, 직전까지 여유 메모리 99.7GB, CPU 4%, 디스크 151GB로 정상이었습니다. GPU 4장은 장당 약 335W로 돌다가 에이전트 종료와 공식 채점 시작 직후 기록이 끊겼습니다. 같은 수준의 GPU 전력이 다른 모델에서도 관측됐고, 원인은 아직 확인되지 않았습니다.

IQ2_M seed 42의 `django__django-14053`은 풀이를 마쳤지만 채점 도중 서버가 멈춰 결과가 없습니다. 이 시도와 중단 기록은 seed 42 아카이브에 있으며 최종 집계에서 제외됩니다. IQ2_M 42건은 서버 관리자의 하드웨어 로그 확인 후 재개할 예정입니다.

## 파일 구성

| 파일 | 내용 | 저장 |
| --- | --- | --- |
| `seed42-vllm-tp4.tar.zst` | seed 42 task/run, 공통 실행 코드·설정·입력, 서버 로그, 감시 기록, 재시작 이력, worktree 변경 사항 | Git LFS |
| `seed43-vllm-tp4.tar.zst` | seed 43 task/run | Git LFS |
| `seed44-vllm-tp4.tar.zst` | seed 44 task/run | Git LFS |
| `summary.csv`, `per_task.csv` | 모델·seed별 집계, 93건의 결과·원래 실행 대응·컨테이너 메모리·아카이브 내부 경로 | Git |
| `terminal_outcomes.json`, `selection.json` | 원본 outcome 93개, 대상 135건과 재실행 상태 | Git |
| `provenance.json`, `verification.json` | 출처·조건·압축 정보, 압축 후 검증 기록 | Git |
| `seed*-source-files.sha256`, `SHA256SUMS` | 아카이브 내부 파일과 배포 파일의 SHA256 | Git |

공통 파일은 seed 42 아카이브에 한 번만 넣었습니다. 모델 가중치, Docker 이미지, worktree의 가상환경은 포함하지 않습니다.

## 다운로드와 복원

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch results \
  https://github.com/kheesu/qwen-quant-eval.git qwen-quant-results
cd qwen-quant-results
git lfs install --local
git lfs pull --include="campaigns/unlimited-step-6h-vllm-20261104/*.tar.zst" --exclude=""
cd campaigns/unlimited-step-6h-vllm-20261104
sha256sum -c SHA256SUMS
mkdir -p extracted
zstd -dc seed42-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed43-vllm-tp4.tar.zst | tar -xf - -C extracted
zstd -dc seed44-vllm-tp4.tar.zst | tar -xf - -C extracted
```

macOS에서는 `sha256sum` 대신 `shasum -a 256 -c SHA256SUMS`를 사용할 수 있습니다.

## 보존과 검증

압축 파일 3개 합계는 **8,561,462 bytes**이고, 원본 **3,824개 파일, 260,677,693 bytes**를 담았습니다. 모든 파일의 SHA256·크기·수정 시간이 압축 전후로 같았고, 압축을 다시 풀어 전 파일의 SHA256과 outcome 93개를 대조했습니다. 서버 원본은 `/mnt/dsc_capstone_shared/team3/results/unlimited-step-6h-vllm-20261104`에 그대로 있습니다.

