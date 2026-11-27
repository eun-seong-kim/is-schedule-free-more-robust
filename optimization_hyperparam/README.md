# Schedule-Free hyperparameter sensitivity

이 디렉터리에는 실험 코드, 설정, 입력 manifest 및 테스트가 포함된다. 데이터, 로그, checkpoint, 실험 결과와 실행 검증 보고서는 포함하지 않는다.

서버 실행 예시는 `/workspace/eskim/optimization_hyperparam`을 기준으로 한다. 다른 경로에서 사용하려면 `scripts/activate.sh`의 환경 경로와 `slurm/*.sbatch`의 작업 디렉터리를 맞춘다.

## 연구와 설정

질문: “Does Schedule-Free optimization offer robustness advantages over conventional learning rate schedules?” 단일 seed 42의 OAT sensitivity만 다룬다. CIFAR-10/WRN-16-8에는 SF SGD/SGD Linear/SGD Cosine, IWSLT14 de→en/Fairseq Wiseman LSTM에는 SF Paper AdamW/AdamW Linear/AdamW Cosine을 사용한다. ViT, Transformer, batch-size sweep, perturbation 및 교차 optimizer-family 실험은 없다.

`experiment.yaml`이 유일한 실행 설정이다. `paper_reference.yaml`은 설정의 출처를 기록하며 실행에서 읽지 않는다. LR/WD/beta1 후보를 변경할 때 YAML만 고치고 `generate` 다음 `check`를 실행한다. 알려지지 않은 주요 키, 지원하지 않는 과학 설정, 중복 YAML 키는 오류다. batch/precision/model 등 현재 범위에 맞지 않는 설정은 조용히 무시하지 않는다. 기존 실험을 수정하려면 독립 프로젝트를 복사해 새 결과 디렉터리를 사용한다. 완성된 결과를 덮어쓰지 않는다.

각 방법의 LR×[0.25,.5,1,2,4], WD×[.1,.3,1,3,10], beta1=[.75,.85,.9,.95,.98]는 그 방법의 **원래 기준값**에 대한 OAT다. WD/beta1 축은 LR tuning 결과로 재중심화하지 않는다. 중심은 한 run이 세 축 membership을 가진다. 현재 고유 설정은 **78개=39+39**, 여섯 방법 각각 13개다. 행 개수를 생성 조건으로 하드코딩하지 않는다. 고정 78 검사는 제공된 YAML에 대한 fixture assertion이다.

Run identity는 workload/method/seed 및 적용 설정의 canonical JSON SHA256이다. index·sweep 표시는 hash에서 제외한다. 같은 입력에 같은 순서/ID가 만들어진다. 학습 선택 시 전체 manifest를 현재 YAML로 다시 계산해 비교하므로 stale manifest를 거부한다. 경로는 과학 identity에 포함하지 않는다. SF 내부 warmup 이전에 T를 추측하지 않는다.

[논문 v4](https://arxiv.org/pdf/2405.15682v4), [공식 optimizer](https://github.com/facebookresearch/schedule_free), [Fairseq 전처리](https://github.com/facebookresearch/fairseq/blob/v0.12.2/examples/translation/prepare-iwslt14.sh)를 근거로 한다. CIFAR Linear LR 0.2는 Cosine에서 옮긴 설계값이다. IWSLT 부록 Linear/Figure 2 Cosine 불일치를 보존한다. FP32, CIFAR validation holdout, seed 하나와 공개 WRN 코드 선택도 이번 설계다. 완전한 논문 재현으로 부르지 않는다. 논문은 전반적으로 비슷한 LR 민감도를 보고하며, SF 우위는 전제하지 않는다. 숫자가 같은 WD도 SGD coupled L2, AdamW decoupled decay, SF y-location decay의 같은 실효 강도를 뜻하지 않는다.

## 파일

- `sfh/config.py`, `manifest.py`: 엄격 YAML 검증, resolved config, 중복 제거, stale 검사, index/run_id 선택. torch/Fairseq를 import하지 않는다.
- `sfh/data.py`, `scripts/prepare_iwslt14.sh`: 데이터 준비, checksum 검증, full-epoch sample/batch plan.
- `sfh/models.py`, `vendor/wideresnet.py`: WRN-16-8 및 pinned Fairseq LSTM. `sources.lock.json`이 소스 SHA와 출처를 기록한다.
- `sfh/optim.py`, `evaluation.py`: 실제 optimizer, update 전 LR, 독립 x/BN 평가, unsmoothed NLL(nats), SacreBLEU.
- `sfh/train.py`, `checkpoint.py`: 단일 학습, 원자적 checkpoint, RNG/위치 재개, 실패/완료 상태, 중복 실행 lock.
- `sfh/analysis.py`: 최종 validation 기반 CSV/JSON/PNG/PDF 및 실패 분모 보존.
- `tests/test_contracts.py`: 후속 실행할 정확성 fixture.
- `slurm/{prepare,contracts,smoke,run,collect,test}.sbatch`: 직접 sbatch 제출용.

## 환경

Python 3.10 환경과 `schedulefree==1.4.1`을 사용한다. 제공된 `scripts/activate.sh`는 soda의 `sf_hparam_20261124` conda 환경을 활성화한다. 다른 환경에서는 activation 경로를 수정한다. Translation 의존성 pins는 `requirements-translation.lock`에 있다.

Fairseq 전체 clone은 저장소에 포함하지 않는다. `sources.lock.json`에 고정된 Fairseq v0.12.2 commit `4a388e64cd646ed7d7ad8de8fae55df2b8eea91d`를 프로젝트의 `fairseq/`에 준비한다. `scripts/activate.sh`는 이 경로를 Python 검색 경로에 추가한다. 별도 clone을 공유하려면 해당 경로가 먼저 검색되도록 activation 스크립트의 `PYTHONPATH`를 맞춘다. Batch-size 프로젝트에서는 같은 clone을 `FAIRSEQ_ROOT`로 지정할 수 있다.

```bash
# 프로젝트 디렉터리에서 소스를 준비한다. Python 설치/빌드 명령은 compute allocation에서 실행한다.
git clone https://github.com/facebookresearch/fairseq.git fairseq
git -C fairseq checkout 4a388e64cd646ed7d7ad8de8fae55df2b8eea91d
```

`vendor/wideresnet.py`와 `vendor/WideResNet.LICENSE`는 WRN 구현과 해당 MIT 라이선스다. 나머지 외부 소스의 revision과 checksum은 `sources.lock.json`을 따른다.

## 서버 실행 순서

제출 전에 `logs/` 디렉터리를 생성한다. 모든 서버 Python, 환경 준비/전처리/테스트/수치 분석은 Slurm allocation 안에서 compute node의 srun으로 실행한다. 제공된 sbatch의 partition·CPU·메모리·GPU·시간과 작업 디렉터리를 대상 서버에 맞게 확인한다. 자동 제출·자동 취소·자동 재시작·직접 requeue는 없다. 기존 scheduler requeue 정책은 변경하지 않는다.

```bash
# 로컬 터미널: 각각 직접 제출하고 결과와 scheduler 상태를 확인한다.
# 지정 conda에 필요한 의존성이 준비된 상태에서 시작한다.
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/prepare.sbatch'
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/contracts.sbatch'
# 데이터/테스트 성공 후: 여섯 중심점, 실제 train/validation, test 사용 없음.
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/smoke.sbatch'
```

데이터 준비를 분리하려면 `sbatch slurm/prepare.sbatch cifar10_wrn16_8` 또는 `iwslt14_lstm`을 쓴다. 같은 데이터 준비가 겹치면 workload별 lock이 보호하며, 완료 캐시는 hash를 검증해야 재사용한다. 실패 staging은 삭제하지 않고 조사할 수 있게 남긴다.

기존 allocation에서 **compute node에서만** 사용할 CLI:

```bash
cd /workspace/eskim/optimization_hyperparam
source scripts/activate.sh
python -m sfh.cli generate
python -m sfh.cli check
python -m sfh.cli centers
python -m sfh.cli run --index 0
python -m sfh.cli run --run-id cifar10_wrn16_8--sgd_sf--REPLACE_WITH_MANIFEST_HASH
python -m sfh.cli run --index 0 --resume
python -m sfh.cli run --index 0 --resume runs/production/ACTUAL_RUN_ID/resume.pt
python -m sfh.cli collect --destination analysis
```

CLI와 sbatch는 모두 `scripts/activate.sh`로 지정 conda를 직접 활성화하고 재현성 관련 환경 변수를 설정한다. 이 스크립트는 프로젝트 안에 clone한 Fairseq의 저장소 root도 Python 검색 경로에 추가하여 editable 설치와 바깥 `fairseq/` 폴더의 namespace 충돌을 방지한다.

`centers`는 실제 여섯 중심 run_id를 출력한다. 현재 중심 index는 0,13,26,39,52,65이며 YAML 순서를 바꾸면 재계산한다. 실재 ID는 `manifests/runs.jsonl`을 읽거나 `centers` 출력에서 복사한다. `run.sbatch`는 아래처럼 manifest의 지정 행을 직접 읽는다.

```bash
# 단일 run / 재개
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/run.sbatch --index 0'
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/run.sbatch --run-id ACTUAL_RUN_ID'
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/run.sbatch --index 0 --resume'
# 전체 실험: 실제 manifest 줄 수로 array 범위를 계산한다. 기본 설정은 0-77, 동시 1개.
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && count=$(wc -l < manifests/runs.jsonl) && sbatch --array=0-$((count-1))%1 slurm/run.sbatch'
ssh eskim@soda 'cd /workspace/eskim/optimization_hyperparam && sbatch slurm/collect.sbatch'
```

run이 살아 있으면 output lock이 중복 실행을 막는다. completed 상태는 final checkpoint·평가 snapshot·원본/해석 config·provenance와 데이터/hash/전체 update 완료를 확인한 뒤 재사용한다. 파일이 있다는 이유만으로 성공으로 세지 않는다. 같은 ID의 partial/실패/기존 smoke는 명시적 resume 없이 덮어쓰지 않는다. 수치 실패는 terminal이며 자동 LR 감소나 reset을 하지 않는다.

서로 다른 run이 공유하는 초기 모델 cache lock은 최대 120초 동안 정상 경합을 기다린다. 같은 run의 중복 학습을 막는 `.run.lock`은 계속 즉시 거부한다. 기다림이 끝나도 lock 소유 작업에 signal을 보내거나 lock 파일을 삭제하지 않는다.

재개 전에 기존 job/step/process가 완전히 끝나고 자원이 해제됐는지 확인한다. D-state, I/O/GPU stall, kill failure, stuck COMPLETING이면 취소/재제출을 반복하지 않고 증거를 보존하여 관리자 검토를 요청한다. squeue에서 사라진 것만으로 cleanup을 입증하지 않는다. 이 코드는 스케줄러 recovery 명령을 실행하지 않는다.

## 데이터·업데이트·재현성 계약

CIFAR는 원래 50,000 train을 seed42 PCG64로 클래스별 stratified split한다. 현재 45,000/5,000, 클래스당4,500/500이며 official test10,000은 tuning에서 제외한다. sample IDs/checksum, fixed training-only BN 50×128 IDs, 전체 300 epoch의 batch ID 순서를 먼저 저장한다. stateless sample transform은 seed/epoch/sample ID를 사용하며 reflection padding/crop/flip/normalize가 모든 방법에 같다. DataLoader에는 별도 generator를 주어 worker 생성이 dropout RNG를 소비하지 않는다.

IWSLT는 pinned Moses/Fairseq 공식 규칙에 따라 clean1–175 ratio1.5, lowercase, 매23번째 cleaned line valid, train-only joint BPE10,000 merges를 적용한다. test components는 지정된 다섯 개다. 실제 counts/vocab/BPE code/processed/indexed 데이터 및 checksum을 보존한다. full55 epochs의 Fairseq variable-length batching을 먼저 고정하며 모든 방법이 같은 순서를 읽는다. test는 준비 시 체크섬만 보존하고 train/validation/smoke에서 사용하지 않는다.

`data/WORKLOAD/manifest.json`과 `batches.json.gz`가 별도 데이터/batch manifest다. 실제 T는 여기서 계산하고 fraction W=ceil(.05×T), scheduled translation W=4000을 얻는다. W>=T이면 production 설정을 바꾸지 않고 오류를 낸다. 3-update smoke도 production T/W의 prefix다. baseline LR은 매 update 전에 t/W warmup, 이후 linear/cosine을 적용하며 마지막 update는0이다. SF는 외부 decay 없이 내부 warmup을 사용한다. Paper AdamW의 sqrt(1−beta2^t) 내부 보정은 schedule factor와 따로 로그한다.

모델별 최초 seed42 state를 data/initial_states에 한 번 저장하고 모든 방법/축이 공유한다. 초기화, sampler, stateless augmentation, dropout stream은 seed42에서 분리하며 평가는 전체 RNG를 보존한다. TF32/AMP를 끄고 FP32 및 deterministic algorithms(strict)을 강제한다. translation은 cuDNN LSTM 경로를 끄고 CUBLAS_WORKSPACE_CONFIG=:4096:8을 사용한다. 지원 불가 deterministic 연산이 있으면 오류와 환경을 보존하며 자동 완화하지 않는다.

SF는 train()에서 y로 학습한다. 모델+optimizer를 함께 deepcopy한 평가 copy만 eval()로 x로 바꾸므로 live y round-trip 오차가 없다. CIFAR는 그 copy에서 BN만 train, dropout은 eval, training-only 고정50 batches로 누적 BN 통계를 재계산한다. 평가용 x/BN snapshot과 재개용 y/학습 BN buffers를 분리한다.

## 산출물·검증·분석

`runs/production/RUN_ID/`에는 원본 experiment.yaml, resolved_config.json, manifest row, provenance.json, updates.jsonl(LR/loss/gradient norm), validation.jsonl, resume.pt, final.pt, final_eval.pt, best_validation.pt/best_validation_eval.pt, status.json이 생긴다. 마지막 동일 budget checkpoint가 주평가이고 best는 보조다. checkpoint는 optimizer/scheduler/step, train/eval mode, RNG, epoch/batch 위치, config/data/provenance hash를 원자적으로 저장한다. USR1/TERM 후 안전한 update 경계에서 resume.pt를 저장하고 interrupted로 표시한다. SIGKILL/GPU hang 등에서는 마지막 완료 checkpoint만 남을 수 있다. 자동 재시작하지 않는다.

`runs/smoke/`는 별도 namespace이며 `smoke_complete`로 저장한다. partial prefix 및 제한된 validation metric은 본실험 완료 결과로 사용하지 않는다. `slurm/contracts.sbatch`의 fixture는 manifest/stale 검사, 실제 여섯 optimizer 전달, 전체 OAT kwargs, warmup/endpoint, SF y/x, BN/RNG 불변성, padding 제외 NLL(nats), 여섯 방법 checkpoint 다음 단계의 연속/재개 동등성, stateless augmentation을 검사한다.

Translation의 주 metric은 unsmoothed log_softmax에서 직접 합산한 non-padding target-token 평균 NLL(nats)이다. label-smoothed training objective를 NLL로 쓰지 않는다. Fairseq bits 변환 fixture도 있다. BLEU는 YAML beam/detok/tokenizer 설정으로 계산하고 SacreBLEU version/signature를 저장한다.

`collect`는 final validation만 사용해 absolute/sensitivity curves, 각 축 method-best 대비 하락, accuracy1pp/NLL1% 후보 비율을 출력한다. 공통 목표 기본값은 같은 workload/family의 완료 검증된 모든 OAT final validation 최적값에서 같은 tolerance를 허용한 기술적 목표다. 사전 지정 absolute 목표는 `collect --common-targets targets.json`으로 줄 수 있다(예: workload→accuracy/NLL 숫자 mapping). numerical failure rate, infrastructure/integrity failure 수, missing/incomplete 수, 경계 최적 표시를 따로 출력한다. 모든 5점 후보를 분모에 유지하며 shared center는 고유 학습 수에 한 번만 센다. 실패 제외 평균으로 robustness를 결론내리지 않는다. seed42만으로 seed 분산/유의성을 주장하지 않는다.

Official test는 설정/평가 규칙을 확정한 뒤 compute allocation에서 `python -m sfh.cli freeze-test`로 immutable freeze를 만들고 `sbatch slurm/test.sbatch --index 0`처럼 사용한다. test는 검증된 production final_eval만 읽으며 frozen_test.json에 별도 저장한다. freeze 이후 과학 설정/source 변경은 거부하고 재실행된 test도 일치하는 freeze에서만 재사용한다. test를 tuning/기본 분석에 넣지 않는다.
