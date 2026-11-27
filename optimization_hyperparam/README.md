# Hyperparameter sensitivity

CIFAR-10 / WideResNet-16-8과 IWSLT14 De→En / Fairseq LSTM에서 Schedule-Free와 Linear/Cosine schedule의 hyperparameter 민감도를 비교합니다. 환경과 공통 설치 방법은 [상위 README](../README.md), 라이브러리는 [requirements.txt](../requirements.txt)를 참고합니다.

## 기본 설정

| Workload | 방법 | 기준 LR | Weight decay | Momentum / beta1 |
|---|---|---:|---:|---:|
| CIFAR-10 | Schedule-Free SGD | 10.0 | 0.0001 | 0.9 |
| CIFAR-10 | SGD + Linear / Cosine | 0.2 | 0.0001 | 0.9 |
| IWSLT14 | Schedule-Free Paper AdamW | 0.02 | 0.05 | 0.9 |
| IWSLT14 | AdamW + Linear / Cosine | 0.01 | 0.05 | 0.9 |

CIFAR는 300 epochs, batch size 128, train/validation 45,000/5,000을 사용합니다. IWSLT는 55 epochs, max_tokens 4096, beta2 0.98을 사용합니다. 공통 seed는 42, precision은 FP32입니다.

각 방법의 기준 설정에서 한 hyperparameter만 변경합니다.

- LR: 기준값 × `[0.25, 0.5, 1, 2, 4]`
- Weight decay: 기준값 × `[0.1, 0.3, 1, 3, 10]`
- Momentum / beta1: `[0.75, 0.85, 0.9, 0.95, 0.98]`

세 축의 중심 설정을 한 번만 학습하므로 방법당 13개, 두 workload × 세 방법으로 총 **78개 고유 설정**입니다. `manifests/runs.jsonl`의 한 줄이 학습 설정 하나이며 파일 하나에 전체 설정을 저장합니다.

## 실행

이 디렉터리에서, 상위 README의 환경 변수를 설정한 후 실행합니다. Slurm 서버에서는 compute allocation 안에서 실행합니다.

```bash
# YAML을 실제 설정 목록으로 펼치고 검증한다.
python -m sfh.cli generate
python -m sfh.cli check

# 데이터 다운로드, 전처리 및 고정 batch 순서를 준비한다.
python -m sfh.cli prepare --workload all

# 첫 번째 설정으로 짧은 연결 검사를 한다. 본실험 결과와 별도로 저장된다.
python -m sfh.cli run --index 0 --smoke-updates 3

# 첫 번째 설정을 전체 학습한다. 다른 설정은 manifest index로 선택한다.
python -m sfh.cli run --index 0

# 완료된 본실험 결과를 수집한다.
python -m sfh.cli collect --destination analysis
```

`python -m sfh.cli centers`로 여섯 기준 설정을 확인할 수 있습니다. 중단된 학습은 기존 프로세스 종료를 확인한 뒤 `run --index 0 --resume`으로 재개합니다.

## 새 실험에 사용하기

[experiment.yaml](experiment.yaml)의 `sweep`에서 후보값, `workloads`에서 기준 LR·optimizer·epoch 등을 변경하고 `generate`와 `check`를 다시 실행합니다. `paths.data`와 `paths.output`은 YAML 위치를 기준으로 해석합니다. 기존 결과를 보존하려면 프로젝트를 복사하거나 새 output 경로를 사용합니다.

현재 코드는 위 두 모델과 optimizer 조합을 지원합니다. 새 모델이나 task를 추가하려면 관련 코드와 설정 검증도 확장해야 합니다. 번역의 SF 구현은 `AdamWScheduleFreePaper`입니다.

결과는 기본 `runs/production/`, smoke 결과는 `runs/smoke/`, 수집한 표와 그림은 `analysis/`에 저장됩니다. 주평가는 마지막 checkpoint의 validation accuracy / token NLL이며 BLEU도 기록합니다. Official test는 tuning에서 제외하며, 필요하면 설정을 확정한 뒤 `freeze-test`와 `test --index N`으로 별도 평가합니다.

설정 근거는 [paper_reference.yaml](paper_reference.yaml), 외부 소스 정보는 `sources.lock.json`에 있습니다. 단일 seed의 민감도 실험이므로 seed 간 변동성은 측정하지 않습니다.
