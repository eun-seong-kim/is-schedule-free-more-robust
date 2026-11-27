# The Road Less Scheduled experiments

Schedule-Free optimization의 hyperparameter 및 batch-size 민감도를 비교하는 실험 코드입니다.

| 프로젝트 | 실험 | 설정 목록 |
|---|---|---|
| `optimization_hyperparam/` | LR, weight decay, momentum을 한 번에 하나씩 변경 | 78개 고유 설정 |
| `optimization_batchsize/` | batch size, epochs, LR을 함께 변경 | 30개 고유 설정 |

두 프로젝트 모두 CIFAR-10/WideResNet-16-8과 IWSLT14 De→En/Fairseq LSTM을 사용합니다. 이미지 분류에서는 SGD 계열, 번역에서는 AdamW 계열의 Schedule-Free, Linear, Cosine을 비교합니다. Seed는 42입니다. 상세 규칙은 각 프로젝트의 `experiment.yaml`과 README를 따릅니다.

이 저장소에는 soda 프로젝트의 소스 코드, 설정, 테스트, Slurm 스크립트, 정적 실행 조건 목록을 포함합니다. 데이터, 학습 결과, 체크포인트, 로그, 환경 검사 출력과 운영 이력은 포함하지 않습니다. `optimization_batchsize/provenance/source_baseline/`은 테스트에 사용하는 원래 기준 설정으로, 실행 결과가 아닙니다.

## 환경과 사용

두 프로젝트의 Python package 이름이 `sfh`로 같으므로 해당 프로젝트 디렉터리로 이동하여 별도로 실행합니다. 서버 스크립트는 기존 soda 경로 `/workspace/eskim/optimization_hyperparam`, `/workspace/eskim/optimization_batchsize` 및 conda 환경 `sf_hparam_20261124`를 기준으로 작성되어 있습니다. 다른 경로에서 사용할 때는 `scripts/activate.sh`, Slurm 스크립트와 YAML의 경로를 먼저 맞춥니다.

Fairseq 전체 checkout은 포함하지 않습니다. 각 `sources.lock.json`에 지정된 commit `4a388e64cd646ed7d7ad8de8fae55df2b8eea91d`의 소스를 준비하고, batch-size 프로젝트에서는 `FAIRSEQ_ROOT`를 해당 checkout으로 지정합니다. 번역 추가 의존성은 `requirements-translation.lock`에 있습니다. WRN 구현과 해당 MIT license는 `vendor/`에 포함했습니다.

각 프로젝트에서 다음 명령으로 조건 목록을 생성·확인할 수 있습니다. soda의 Python 명령은 Slurm compute allocation 안에서 실행합니다.

```bash
source scripts/activate.sh
# optimization_hyperparam/
python -m sfh.cli generate
python -m sfh.cli check
# optimization_batchsize/
python -m sfh.cli manifest generate
python -m sfh.cli manifest check
```

Slurm 제출 전에 프로젝트에 `logs/`와 `provenance/` 디렉터리를 생성합니다. 서버 임시 파일과 도구별 cache는 프로젝트 아래에 두고 `/tmp`를 사용하지 않습니다. 실제 학습과 검증은 각 프로젝트 README의 명령으로 별도로 수행합니다.

## 출처

- [The Road Less Scheduled, arXiv v4](https://arxiv.org/abs/2405.15682v4)
- [공식 Schedule-Free 구현](https://github.com/facebookresearch/schedule_free)
- [Fairseq](https://github.com/facebookresearch/fairseq)

원 논문 기준값과 추가 설계의 구분은 각 `paper_reference.yaml`에 기록했습니다.
