# Source from a compute-node job whose working directory is the project root.
source /workspace/eskim/miniconda3/bin/activate sf_hparam_20261124
# Fairseq clone 내부의 실제 package를 찾도록 clone root를 먼저 검색한다.
# 프로젝트 root만 넣으면 바깥 fairseq/가 namespace package로 잡혀 editable
# 설치의 초기화 코드(fairseq/__init__.py, metrics alias 등)가 생략될 수 있다.
# clone이 없는 설치 방식에서는 존재하지 않는 경로가 자동으로 무시된다.
export FAIRSEQ_ROOT="${FAIRSEQ_ROOT:-/workspace/eskim/optimization_hyperparam/fairseq}"
export PYTHONPATH="$FAIRSEQ_ROOT:$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Imports must not write bytecode into the existing project's Fairseq clone.
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
