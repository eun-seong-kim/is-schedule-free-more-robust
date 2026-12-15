# Q1: Hyperparameter robustness & Q2: Weight-perturbation robustness

Numerical reproduction of **Q1**: learning-rate sensitivity, momentum β₁ sensitivity, and batch-size scaling, and **Q2**: performance drop under weight perturbation. The code compares Schedule-Free, Linear, and Cosine on CIFAR-10/WRN-16-8 and IWSLT14 De→En/LSTM.

| Directory | Settings |
|---|---|
| [batch_size/](batch_size/README.md) | 30 batch-size configurations |
| [learning_rate_beta_1/](learning_rate_beta_1/README.md) | 30 LR and 30 β₁ configurations sharing six references: 54 unique configurations |
| [parameter_perturbation/](parameter_perturbation/) | Weight perturbation of the 30 LR configurations |

The complete Q1 selection contains **84 unique configurations**. Report official test accuracy and error (%) for CIFAR-10, official test token NLL (nats/token) for IWSLT14, and relative Hessian trace for both workloads. CIFAR test error is `100 − accuracy`.

## Installation

Use **Linux, Python 3.10.16, and an NVIDIA GPU**. Fairseq compilation and dataset preparation also require a C/C++ compiler, `make`, Git, `curl`, Perl, and `tar`. Package installation and dataset downloads require internet access.

Keep the parent folder and both experiment folders together. The shared Fairseq installation uses `batch_size/third_party/fairseq/`. From the top-level folder:

```bash
bash install.sh
```

The installer expects `python3.10` to be Python 3.10.16. If needed, use `PYTHON_BOOTSTRAP=/path/to/python3.10 bash install.sh`. It creates a shared `.venv`, installs pinned build tools, PyTorch 2.5.1 CUDA 12.1 wheels, and `requirements.txt`, then builds the bundled Fairseq source. Temporary files and caches remain under `.work/`.

Launchers use the shared `.venv` by default. Override it with `PYTHON=/path/to/python bash batch_size/run.sh list` when using a compatible environment. Fairseq is installed in editable mode: reinstall after moving the repository. Place the repository at its final location before preparing data or starting training, because provenance and corpus metadata include resolved paths.

## Run Q1

Datasets, checkpoints, and an installed environment are external to this repository. The preparation commands download and process the datasets according to the supplied protocol.

```bash
bash batch_size/run.sh check
bash batch_size/run.sh prepare --allow-download
bash batch_size/run.sh train --index 0 --smoke-updates 3

bash learning_rate_beta_1/run.sh check
bash learning_rate_beta_1/run.sh prepare
bash learning_rate_beta_1/run.sh train --index 0 --smoke-updates 3
```

Smoke runs are stored separately from production. Run all production settings sequentially within each experiment:

```bash
bash batch_size/run.sh train --all --keep-going
bash learning_rate_beta_1/run.sh train --all --keep-going
```

`--keep-going` continues after a failure and retains a nonzero final exit code if any setting fails. Review the failure summary before proceeding. The reference LR experiments include two numerical failures: IWSLT14 Linear and Cosine at LR 0.04. Keep those configurations in the results. Finishing the command does not establish that 82 or 84 training runs completed; the new run's recorded statuses determine completion.

Freeze the test protocol, then evaluate and measure sharpness for completed training runs:

```bash
bash batch_size/run.sh freeze-test
bash batch_size/run.sh test --all --completed-only
bash batch_size/run.sh sharpness --all --completed-only

bash learning_rate_beta_1/run.sh freeze-test
bash learning_rate_beta_1/run.sh test --all --completed-only
bash learning_rate_beta_1/run.sh sharpness --all --completed-only
```

`--completed-only` reports each skipped run ID and status. Completed artifacts are validated again by the actual evaluation/measurement step. Training artifacts are stored under each branch's `experiments/runs/production/`; sharpness outputs default to that branch's `outputs/sharpness/`.

Collect both branches from the top-level folder:

```bash
.venv/bin/python collect_q1.py
```

The standard-library-only collector writes `outputs/q1_results.csv` and `outputs/q1_results.json` by default. They retain all **84 planned configurations**, including failures and settings without valid completed measurements. A row in the report does not imply a completed run; use its recorded status and available validated metrics.

The collector returns zero only when every setting has valid test/trace results or an explicit terminal numerical-failure record. Missing, incomplete, or invalid results produce a nonzero exit code. It checks the numerical records and their identities; it does not rehash all checkpoint tensors. Full native training/test verification remains part of the execution steps above.

## Measurement protocol

Sharpness is the trace of the relative Hessian **D H D**, where D uses each weight tensor's RMS scale. SF is evaluated at its averaged point x; baselines use their last weights. Defaults are 5,000 CIFAR training images with batch size 200, 40 IWSLT training batches, 100 Hutchinson probes, at most 100 power iterations with tolerance 0.001, and seed 0. Trace standard errors describe Monte Carlo probe uncertainty, not variation across training seeds. IWSLT's first 40 batches can contain different samples at different batch budgets.

## Run Q2

Q2 uses the trained checkpoints of the LR experiments in `learning_rate_beta_1/`. Prepare the data and train the 30 LR settings:

```bash
bash learning_rate_beta_1/run.sh prepare
bash learning_rate_beta_1/run.sh train --scope lr --all --keep-going
```

Measure every completed LR training run:

```bash
bash parameter_perturbation/run.sh
```

The launcher reports each skipped run ID and status, including the two numerical failures at LR 0.04. Outputs default to `outputs/q2/`.

Collect the results from the top-level folder:

```bash
.venv/bin/python collect_q2.py
```

The standard-library-only collector writes `outputs/q2_results.csv` and `outputs/q2_results.json` by default. They retain all **30 LR configurations**, including failures. Missing or invalid results of completed runs produce a nonzero exit code.

## Q2 measurement protocol

Each weight tensor with more than one dimension is perturbed as **W + σ · RMS(W) · ε** with ε ~ N(0, I), and the drop in CIFAR-10 accuracy or the increase in IWSLT14 token NLL is measured on training data (flatness) and on the official test split (robustness). SF is evaluated at its averaged point x; baselines use their last weights. Settings are σ ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5} with 20 noise draws each, BatchNorm statistics kept fixed, and the same training data as sharpness: 5,000 CIFAR training images and 40 IWSLT training batches.

The repository supplies code and data-download protocols for rerunning these experiments. It does not guarantee bit-identical numerical results. Reusing old checkpoints for resume or official test evaluation requires matching configuration, source, runtime, and data provenance. A fresh Linux GPU end-to-end run has not been performed for this distribution.
