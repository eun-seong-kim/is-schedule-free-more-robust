# The Road Less Scheduled experiments

Schedule-Free와 Linear/Cosine learning-rate schedule을 비교하는 실험 코드입니다. 같은 baseline으로 새 실험을 시작할 수 있도록 모델, 설정, 설치 및 실행 방법을 제공합니다.

| Task | Dataset | Model | 비교 방법 |
|---|---|---|---|
| Image classification | CIFAR-10 | WideResNet-16-8 | Schedule-Free SGD / SGD + Linear / SGD + Cosine |
| Text translation | IWSLT14 De→En | Fairseq `lstm_wiseman_iwslt_de_en` | Schedule-Free Paper AdamW / AdamW + Linear / AdamW + Cosine |

| 프로젝트 | 실험 | 기본 설정 수 |
|---|---|---:|
| [optimization_hyperparam](optimization_hyperparam/) | LR, weight decay, momentum을 한 번에 하나씩 변경 | 78 |
| [optimization_batchsize](optimization_batchsize/) | Batch size, epochs, LR을 함께 변경 | 30 |

공통 설정은 seed 42, FP32입니다. 각 프로젝트의 `experiment.yaml`에서 실행 설정을 변경합니다. 데이터, 학습 결과, checkpoint 및 로그는 포함하지 않습니다.

## 기준 환경

| 항목 | 사용한 환경 |
|---|---|
| OS | Linux |
| GPU | NVIDIA GeForce RTX 3090, 24 GB |
| Python | 3.10.16 |
| PyTorch / torchvision / torchaudio | 2.5.1 / 0.20.1 / 2.5.1, CUDA 12.1 build |
| Schedule-Free / Fairseq | 1.4.1 / 0.12.2 |

라이브러리 목록은 [requirements.txt](requirements.txt)에 있습니다. 다른 NVIDIA GPU에서도 사용할 수 있으나, 조건별 메모리 사용량은 확인해야 합니다. 전처리에 Bash, Git, curl, Perl이 필요하고 Fairseq 설치에는 C/C++ 빌드 도구가 필요합니다.

## 설치

저장소를 내려받고 Python 3.10 환경을 활성화한 다음, 저장소 루트에서 실행합니다. Fairseq의 오래된 의존성과 빌드 호환성을 위해 아래 순서를 사용합니다.

```bash
python -m pip install pip==24.0 setuptools==75.8.0 wheel==0.45.1 Cython==0.29.37 numpy==1.26.4
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-build-isolation -r requirements.txt
```

별도 Fairseq Git checkout은 필요하지 않습니다. 위 명령은 공식 Fairseq 0.12.2 배포본을 설치합니다. 이 배포본의 LSTM 소스가 코드의 소스 검사와 일치함을 확인했으며, 새 환경에서 전체 설치·학습을 다시 검증한 것은 아닙니다.

## 실행

두 프로젝트는 Python 모듈 이름이 `sfh`로 같으므로 실행할 프로젝트 폴더로 이동합니다. 직접 실행할 때는 활성화한 Python 환경에서 다음 환경 변수를 설정합니다.

```bash
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p .agent_tmp
export TMPDIR="$PWD/.agent_tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
```

이후 [hyperparameter 실행 방법](optimization_hyperparam/README.md) 또는 [batch-size 실행 방법](optimization_batchsize/README.md)을 따릅니다. Slurm 서버에서는 Python 설치·전처리·학습·분석을 compute allocation 안에서 실행합니다. 제공된 `scripts/activate.sh`와 `slurm/*.sbatch`는 원래 서버용 예시이므로, 사용하려면 환경 경로·작업 디렉터리·partition·자원을 자신의 서버에 맞춥니다.

## 참고

- [The Road Less Scheduled](https://arxiv.org/abs/2405.15682v4)
- [공식 Schedule-Free 구현](https://github.com/facebookresearch/schedule_free)
- [Fairseq 0.12.2](https://github.com/facebookresearch/fairseq/tree/v0.12.2)

논문 기준값과 추가 설계의 출처는 각 `paper_reference.yaml`에 있습니다. FP32, CIFAR validation holdout 등을 추가한 실험이며, 원 논문의 완전한 재현을 목표로 하지는 않습니다. WRN 구현과 MIT 라이선스는 각 `vendor/`에 포함되어 있습니다.
