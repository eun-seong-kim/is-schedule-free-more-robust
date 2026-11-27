# Batch-size study: CIFAR WRN / IWSLT LSTM

이 프로젝트는 batch, epoch budget, LR을 함께 바꾸는 사전 정의된 비교이다.
Schedule-Free의 robustness 우위는 연구 질문이며 구현이나 synthetic 테스트로 확인되지 않는다.
실행 설정 원본은 experiment.yaml 하나이다. 이 디렉터리는 코드·설정·입력 manifest를 포함하며 데이터·로그·checkpoint·실험 결과·실행 검증 보고서는 포함하지 않는다.

서버 프로젝트: /workspace/eskim/optimization_batchsize
기존 hyperparameter 프로젝트: /workspace/eskim/optimization_hyperparam (읽기 전용 참조)
다른 설치 경로에서는 scripts/activate.sh와 slurm/*.sbatch의 환경·작업 경로를 맞춘다.

## 고정 설계

seed 42, FP32, AMP/TF32 off, accumulation 1, clipping 없음.
CIFAR에는 SF SGD/SGD Linear/SGD Cosine,
IWSLT에는 SF AdamW/AdamW Linear/AdamW Cosine만 사용한다.
모든 trainable parameter에 지정된 WD를 적용한다.
ViT/Transformer, 추가 optimizer 계열, HP 재탐색과 factorial 대조군은 포함하지 않는다.

| k | CIFAR batch | target epochs | IWSLT max_tokens | target epochs | LR multiplier |
|---|---:|---:|---:|---:|---:|
| .25 | 32 | 75 | 1024 | 13.75 | .5 |
| .5 | 64 | 150 | 2048 | 27.5 | sqrt(.5) |
| 1 | 128 | 300 | 4096 | 55 | 1 |
| 2 | 256 | 600 | 8192 | 110 | sqrt(2) |
| 4 | 512 | 1200 | 16384 | 220 | 2 |

기준 LR은 CIFAR SF=10, scheduled=.2; IWSLT SF=.02, scheduled=.01이다.
LR은 config resolution에서 한 번만 sqrt(k)를 곱한다.
기준 WD는 CIFAR=.0001, IWSLT=.05이며 beta1=.9, IWSLT beta2=.98이다.
SGD는 nesterov=false/dampening=0, LSTM dropout=.3/label smoothing=.1이다.
세부 dropout은 YAML에 명시한다.

YAML의 workloads.*.training.epochs와 batch_size/max_tokens는 E0/B0,
methods.*.lr는 LR0이다. 실제 조건은 batch_scaling.multipliers에서 파생한다.
기준을 수정하면 전체 조건이 함께 바뀐다. 직접 derived 값을 중복 편집하지 않는다.
알 수 없는 주요 YAML 필드는 오류로 거부한다.

13.75/27.5 epoch는 정수로 반올림하지 않는다. q=floor(E), f=E-q일 때
q개 전체 epoch 후 다음 epoch의 실제 N batches 중 ceil(f*N)개를 사용한다.
batch 경계 반올림으로 실효 epochs_consumed가 명목 target보다 조금 클 수 있다.
전체 sample/batch plan을 먼저 저장하고 그 길이로 T를 계산한다.
같은 T를 강제하기 위해 E를 변경하지 않는다. max_tokens는 실제 nonpadding
target-token 수가 아닌 Fairseq의 padded-side batching 상한이다.

fraction warmup W=ceil(.05*T), IWSLT scheduled warmup은 4000 updates이다.
LR은 update 전에 설정하며 Linear/Cosine은 마지막 update에서 0이다.
SF는 공식 optimizer 내부 warmup만 사용한다. AdamWScheduleFreePaper의 내부
bias correction을 external schedule과 구분해서 기록한다.
같은 WD 계수는 같은 실효 정규화 강도를 뜻하지 않는다.

## 코드와 파일의 역할

- experiment.yaml: 유일한 실행 설정.
- paper_reference.yaml: 논문 근거와 이번 설계의 차이.
- provenance/source_baseline/: 읽기 전용으로 가져온 기존 중심 설정과 출처 snapshot.
- sources.lock.json, vendor/: Fairseq 등의 고정 revision과 WRN-16-8 구현/라이선스.
- sfh/config.py, manifest.py: 설정 해석, 30개 고유 설정과 identity 검사.
- sfh/data.py: 기존 corpus 검증, 조건별 batch plan, augmentation, loaders.
- sfh/models.py, optim.py: WRN/LSTM과 지정 optimizer/schedule factory.
- sfh/train.py, evaluation.py, checkpoint.py: 실행·x/y 평가·BN·resume·atomic 저장.
- sfh/analysis.py: 검증된 final validation 결과만 수집하고 k=1 대비 성능을 표시.
- sfh/cli.py: 위 기능의 CLI. config/manifest 명령은 torch/Fairseq를 import하지 않는다.
- manifests/runs.jsonl: 한 줄이 학습 설정 하나. 현재 30개.
- manifests/run_index.txt: index/run_id/k/batch/epochs/LR을 사람이 읽는 요약.
- scripts/activate.sh: compute job에서 기존 conda와 읽기 전용 Fairseq clone 사용.
- scripts/verify_environment.py: 설치된 버전·optimizer/source hash inventory.
- scripts/prepare_iwslt14.sh: 명시적인 --allow-download fallback에서만 쓰는 전처리.
- slurm/verify.sbatch: synthetic tests와 read-only cache 무결성 검사.
- slurm/prepare.sbatch: 사용자 실행용, 새 batch plan 준비. 학습하지 않음.
- slurm/smoke.sbatch: 사용자 실행용, production T/W를 유지한 기본 3-update prefix.
- slurm/run.sbatch: 사용자 실행용, manifest 단일 행 학습/재개.
- slurm/collect.sbatch: 사용자 실행용, 결과 요약/plot.
- slurm/test.sbatch: 사용자가 규칙 동결 후 명시적으로 선택하는 official test.
- tests/: 실제 corpus나 network 없이 수행하는 synthetic correctness fixtures.

## 환경과 순수 설정 명령

Python 3.10과 schedulefree==1.4.1을 사용한다. 제공된 activation 스크립트는 soda의 기존 conda sf_hparam_20261124를 사용하며 패키지를 자동 설치하거나 환경을 변경하지 않는다. 다른 설치에서는 activation 경로를 수정한다. Translation 의존성 pins는 requirements-translation.lock을 따른다.

Fairseq clone은 이 저장소에 포함하지 않는다. sources.lock.json의 고정 commit
`4a388e64cd646ed7d7ad8de8fae55df2b8eea91d`를 준비한다. 기본 경로는
`/workspace/eskim/optimization_hyperparam/fairseq`이며, 다른 clone은 activation 전에
`export FAIRSEQ_ROOT=/absolute/path/to/fairseq`로 지정한다.
PYTHONDONTWRITEBYTECODE=1로 공유 clone의 bytecode를 변경하지 않는다.
WRN 구현과 해당 MIT 라이선스는 vendor/에 포함된다.

서버의 Python은 아래 명령도 반드시 compute allocation 안에서 실행한다.
로그인 노드에서 환경 확인 목적으로 Python/pip를 실행하지 않는다.
공통 --config/--manifest 옵션은 하위 명령 앞에 둔다.

    cd /workspace/eskim/optimization_batchsize
    source scripts/activate.sh
    python -m sfh.cli config validate
    python -m sfh.cli manifest generate
    python -m sfh.cli manifest check
    python -m sfh.cli centers

generate는 runs.jsonl과 run_index.txt를 생성하고 검사한다.
동일 입력에서는 byte 단위로 재현 가능하다. index/출력 경로/표시 메타데이터는
config identity에 포함하지 않는다. run은 YAML과 저장된 목록 전체를 대조하며
오래된 목록을 자동 재생성해서 사용하지 않는다.
YAML 변경 뒤에는 generate/check를 다시 수행한다.
기존 완료 run과 다른 설정을 섞거나 기존 provenance를 덮어쓰지 않는다.

로그인 노드에서 허용된 synthetic 검증 제출:

    sbatch slurm/verify.sbatch

이 job은 GPU를 요청하지 않는다. config/manifest, dependency inventory,
기존 cache checksum, synthetic tests만 수행한다.
실제 학습·validation·smoke·official test는 수행하지 않는다.
검증을 실행하면 provenance/ 아래에 환경 inventory, cache 검사와 pytest XML 등의 보고서가 생성된다. 이 실행 산출물은 저장소에서 제외한다. 대기·실패 상태는 logs/와 scheduler 기록에서 확인한다.

## 사용자가 수행하는 prepare → smoke → 학습

prepare 성공을 확인한 뒤 smoke,
smoke 성공과 실제 메모리 적합성을 확인한 뒤 본실험을 실행한다.

    cd /workspace/eskim/optimization_batchsize
    sbatch slurm/prepare.sbatch
    sbatch --array=0-29%4 slurm/smoke.sbatch
    sbatch --array=0-29%4 slurm/run.sbatch

세 줄을 성공 확인 없이 한꺼번에 실행하지 않는다.
각 array task는 manifest의 해당 index를 읽고 GPU 1개를 요청한다.
%4는 동시에 최대 네 작업이며 GPU 하나를 네 작업이 나누라는 설정이 아니다.
Slurm 자원 가용성에 따라 실제 동시 실행 수는 달라진다.

prepare는 workloads×k의 10개 plan을 생성하고 방법 간 공유한다.
원본 split/BPE/vocabulary/raw 자료는 paths.cache에서 읽으며 수정하지 않는다.
누락되거나 손상된 cache를 자동 다운로드로 대체하지 않는다.
서로 다른 batch 조건은 새로운 data/workload/plans/<plan-hash>에 저장한다.
T/W의 실제 값은 준비 전에는 미확정이다.

workload 또는 manifest 행 하나만 준비:

    sbatch slurm/prepare.sbatch --workload iwslt14_lstm
    sbatch slurm/prepare.sbatch --index 0

캐시 다운로드/재전처리가 꼭 필요한 경우에만 사용자가
prepare.sbatch --allow-download를 명시한다. 결과는 새 프로젝트에 저장한다.
기존 corpus가 있으면 이 옵션이 있어도 검증 후 재사용한다.

compute allocation 안에서 read-only cache 또는 준비된 plan 검사:

    python -m sfh.cli data verify --cache-only
    python -m sfh.cli data verify

단일 행 선택:

    sbatch slurm/run.sbatch --index 0
    sbatch slurm/run.sbatch --run-id <runs.jsonl의-run_id>
    sbatch slurm/smoke.sbatch --index 0

기준 k=1 행만 선택한 smoke:

    sbatch slurm/smoke.sbatch --center-index 0

중심 목록 번호는 centers 명령으로 확인한다. 전체 batch 조건의 메모리를
검증하려면 중심만 검사하지 말고 위 30-task smoke를 사용한다.
OOM 시 batch/precision/accumulation을 자동으로 변경하지 않는다.

## 재개와 완료 상태

    sbatch slurm/run.sbatch --index 0 --resume
    sbatch slurm/run.sbatch --run-id <run_id> --resume /absolute/path/resume.pt
    sbatch slurm/smoke.sbatch --index 0 --resume

resume 없는 기존 incomplete run은 덮어쓰지 않는다.
numerical failure는 terminal로 기록하고 자동 재설정하지 않는다.
완료 run은 설정·corpus·batch plan·source provenance·artifact hash와 실제
완료 update 수를 검사한 뒤에만 재사용한다.
기존 hyperparameter 실험의 완료 폴더를 이 연구의 완료 결과로 간주하지 않는다.
smoke checkpoint는 production에 진입할 수 없다.

제공된 run sbatch는 R3090, time limit 2일을 사용한다. 대상 서버의 자원 규칙에 맞춰 설정한다. 시간 초과 시 마지막 안전 checkpoint에서
같은 조건으로 명시적으로 재개한다. 다른 GPU 모델이나 코드 변경은
provenance mismatch를 일으킬 수 있으며 조용히 허용하지 않는다.
대기·종료·재시작은 AGENTS.md의 안전 규칙을 따른다. 자동 requeue/cancel 없음.

## 기록과 결과 해석

run 폴더의 experiment.yaml은 원본 전체 설정 snapshot이므로 동일할 수 있다.
실제 적용값은 resolved_config.json과 run_summary.json에 있다.
run_manifest_row.json에는 k와 기준값, scaling 규칙이 함께 기록된다.
updates.jsonl에는 LR/loss/gradient norm/exposure/시간,
validation.jsonl에는 공통 update grid의 metric을 기록한다.

같은 k의 세 방법은 batch plan과 sample별 augmentation을 공유한다.
k 간에도 canonical epoch sample ID 순서와 sample별 augmentation을 공유한다.
번역 collater의 batch 내부 길이 정렬 순서는 달라질 수 있다.
모델 초기 state는 corpus/모델/seed 기준으로 한 번 저장하여 전체 조건에 공유한다.
RNG는 초기화/sampler/augmentation/dropout/evaluation을 분리한다.
LSTM은 deterministic 연산을 위해 cuDNN을 끄고 native PyTorch 경로를 쓴다.
지원되지 않는 deterministic 연산은 오류로 중단한다.

SF 평가 copy는 x에서 평가하며 원래 학습 y/optimizer/RNG를 변경하지 않는다.
모든 CIFAR 방법은 독립 평가 copy에서 고정 training-only 50×128 BN 보정을 한다.
학습 BN은 physical batch에 의존하며 평가 BN 보정이 이를 없애지는 않는다.

시간:
- training_step_seconds: 동기화한 transfer/forward/backward/optimizer/finite 검사 시간 합.
- runtime_seconds: 학습 loop wall time; data-loader 대기/평가/저장 포함, 준비·초기화 제외.
- execution_total_seconds: loop 시간에 각 재개 segment의 startup 시간을 합한 값. queue 대기 제외.
- data_preparation_seconds: 별도 prepare 단계의 측정값.

    sbatch slurm/collect.sbatch
    sbatch slurm/collect.sbatch --destination analysis/final_validation

절대 성능, 각 방법 k=1 대비 accuracy pp 하락/NLL 상대 증가율,
1pp/1% 이내 유지 비율, 실제 budget/exposure/시간과 실패를 JSON/CSV/PNG/PDF로 저장한다.
실패·미실행·미완료도 후보 분모에 남는다. 기준 k=1이 없으면 저하율은 unknown이다.
numerical/resource(OOM)/infrastructure/integrity failure를 구분한다.
official test와 best-validation 성능은 주결과 수집에 사용하지 않는다.

Official test는 연구 규칙 동결 후 사용자가 명시적으로 실행한다.
compute allocation 안에서 python -m sfh.cli freeze-test 실행 후
sbatch slurm/test.sbatch --index <index>를 사용한다. test로 재튜닝하지 않는다.

원 논문과의 차이: seed42 한 개, FP32, CIFAR validation holdout,
CIFAR Linear 비교군, IWSLT Linear/Cosine provenance 충돌을 유지한다.
Hoffer의 전체 절차를 재현한 것이 아니며 Ghost BN/clipping은 추가하지 않는다.
작은 batch까지 역방향 scaling하는 것도 이번 연구의 사전 정의된 확장이다.
통계적 유의성·seed 분산·보편적인 SF 우위는 주장하지 않는다.

