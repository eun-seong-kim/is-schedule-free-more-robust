# Batch-size sensitivity

CIFAR-10 / WideResNet-16-8과 IWSLT14 De→En / Fairseq LSTM에서 Schedule-Free와 Linear/Cosine schedule을 비교합니다. Batch size와 함께 epoch budget 및 LR을 변경하는 실험입니다. 환경과 공통 설치 방법은 [상위 README](../README.md), 라이브러리는 [requirements.txt](../requirements.txt)를 참고합니다.

## 기본 설정

기준 LR은 CIFAR SF SGD 10.0, SGD Linear/Cosine 0.2, IWSLT SF Paper AdamW 0.02, AdamW Linear/Cosine 0.01입니다. Weight decay는 CIFAR 0.0001, IWSLT 0.05이며 momentum / beta1은 0.9, IWSLT beta2는 0.98입니다. Seed 42, FP32를 사용합니다.

기준 batch와 epoch에 배수 `k`를 적용하고, LR에는 `sqrt(k)`를 적용합니다.

| k | CIFAR batch | CIFAR epochs | IWSLT max_tokens | IWSLT epochs | LR 배수 |
|---|---:|---:|---:|---:|---:|
| 0.25 | 32 | 75 | 1024 | 13.75 | 0.5 |
| 0.5 | 64 | 150 | 2048 | 27.5 | sqrt(0.5) |
| 1 | 128 | 300 | 4096 | 55 | 1 |
| 2 | 256 | 600 | 8192 | 110 | sqrt(2) |
| 4 | 512 | 1200 | 16384 | 220 | 2 |

두 workload × 세 방법 × 다섯 조건으로 **30개 고유 설정**입니다. Fractional epoch는 정수로 반올림하지 않고 마지막 epoch의 일부 batch를 사용합니다. IWSLT의 `max_tokens`는 Fairseq의 길이 기반 batching 상한입니다. 이 설계는 batch size 하나만 바꾼 효과를 분리하지 않습니다.

## 데이터 경로

먼저 [hyperparameter 프로젝트](../optimization_hyperparam/README.md)의 `prepare`로 데이터를 준비합니다. 이 프로젝트는 해당 corpus를 읽기 전용으로 재사용하고 조건별 batch plan을 자체 `data/`에 만듭니다.

[experiment.yaml](experiment.yaml)의 `paths.cache`를 준비한 데이터 경로로 바꿉니다. 두 프로젝트를 저장소의 기본 구조대로 사용하면 다음과 같습니다.

```yaml
paths:
  data: ./data
  output: ./runs
  cache: ../optimization_hyperparam/data
```

제공된 YAML의 cache 경로는 원래 서버 경로이므로 변경이 필요합니다. 상대 경로는 YAML 위치를 기준으로 해석합니다. 새 `data` / `output`은 원본 cache 내부에 두지 않습니다.

## 실행

이 디렉터리에서, 상위 README의 환경 변수를 설정한 후 실행합니다. Slurm 서버에서는 compute allocation 안에서 실행합니다.

```bash
# YAML을 실제 설정 목록으로 펼치고 검증한다.
python -m sfh.cli manifest generate
python -m sfh.cli manifest check

# 원본 cache를 검사하고 5가지 batch 조건의 plan을 준비한다.
python -m sfh.cli data verify --cache-only
python -m sfh.cli data prepare

# 첫 번째 설정으로 짧은 연결 검사를 한다. 본실험 결과와 별도로 저장된다.
python -m sfh.cli smoke --index 0

# 첫 번째 설정을 전체 학습한다. 다른 설정은 manifest index로 선택한다.
python -m sfh.cli run --index 0

# 완료된 본실험 결과를 수집한다.
python -m sfh.cli collect --destination analysis
```

`python -m sfh.cli centers`로 여섯 `k=1` 기준 설정을 확인할 수 있습니다. 중단된 학습은 기존 프로세스 종료를 확인한 뒤 `run --index 0 --resume`으로 재개합니다.

## 새 실험에 사용하기

`experiment.yaml`의 `batch_scaling.multipliers`에서 배수, `workloads`에서 기준 batch·epochs·LR을 변경합니다. 실제 조건은 코드가 계산하므로 생성된 manifest를 직접 편집하지 않습니다. YAML 변경 후 `manifest generate`와 `manifest check`를 실행합니다. 기존 결과를 보존하려면 프로젝트를 복사하거나 새 output 경로를 사용합니다.

결과는 기본 `runs/production/`, smoke 결과는 `runs/smoke/`, 수집한 표와 그림은 `analysis/`에 저장됩니다. 마지막 checkpoint의 validation 결과를 비교하고 official test는 tuning에서 제외합니다.

설정 근거는 [paper_reference.yaml](paper_reference.yaml)에 있습니다. `provenance/source_baseline/`은 테스트에 사용하는 기준 설정이며 실행 결과가 아닙니다. 단일 seed 실험이므로 seed 간 변동성은 측정하지 않습니다.
