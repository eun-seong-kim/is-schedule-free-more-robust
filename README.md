# Is Schedule-Free More Robust?

Numerical reproduction of the project. The code compares Schedule-Free, Linear, and Cosine on CIFAR-10/WRN-16-8 and IWSLT14 De→En/LSTM.

- **Q1: Hyperparameter robustness** (presentation pages 1–14): learning-rate sensitivity, momentum β₁ sensitivity, and batch-size scaling.
- **Q2: Weight-perturbation robustness** (presentation pages 15–20): performance drop under random weight noise on training and test data, measured on the trained Q1 learning-rate sweep. See [Run Q2](#run-q2).

| Directory | Settings |
|---|---|
| [batch_size/](batch_size/README.md) | Q1: 30 batch-size configurations |
| [learning_rate_beta_1/](learning_rate_beta_1/README.md) | Q1: 30 LR and 30 β₁ configurations sharing six references: 54 unique configurations |
| `parameter_perturbation/` | Q2: weight noise on the 30 LR configurations (no new training) |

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

Q2 does not train new models. It uses the trained checkpoints of the Q1 learning-rate sweep in `learning_rate_beta_1/` (30 configurations; in the reference runs IWSLT14 Linear and Cosine diverged at LR 0.04, so 28 models are measured). After installing the environment, prepare the data and train the LR sweep:

```bash
bash learning_rate_beta_1/run.sh prepare
bash learning_rate_beta_1/run.sh train --scope lr --all --keep-going
```

Then, from the top-level folder:

```bash
bash parameter_perturbation/run.sh
.venv/bin/python parameter_perturbation/collect_q2.py
```

`run.sh` measures every LR-sweep run whose training status is `completed`, one after another on one GPU, and lists the skipped runs. Use `--run-id ID` for a single run and `--dry-run` to print the commands. Each run takes about 5–12 minutes on an RTX 4090. Results go to `outputs/q2/RUN_ID/` (`x_` or `last_` + `trainnoise.json` / `noise_test.json`); existing result files are skipped, so delete them to measure again. Override paths with `PYTHON`, `RUNS_ROOT` (default `learning_rate_beta_1/experiments/runs/production`), `DATA_ROOT` (default `learning_rate_beta_1/experiments/data`), and `OUT` (default `outputs/q2`). Measuring requires the complete run folders (`final.pt`, `final_eval.pt`, `status.json`, `resolved_config.json`) and the prepared data.

`collect_q2.py` (standard library only) writes `outputs/q2_results.csv` and `outputs/q2_results.json`. The CSV has one row per run, dataset (`train` / `test`), and σ with the mean and standard deviation of the damage over the noise draws; runs whose training did not complete are kept with their status. The JSON also contains the numbers shown in the presentation:

| Presentation | Field in `q2_results.json` |
|---|---|
| Flatness on train data, robustness on test data (best-LR models) | `best_lr`: highest validation accuracy / lowest validation NLL per method |
| Flat on train ⇒ robust on test | `spearman_train_vs_test`: Spearman ρ between train and test damage at σ = 0.4 over all runs |
| Schedule-Free or learning rate? | `iwslt_test_damage_vs_lr`: IWSLT14 test damage at σ = 0.4 for every learning rate |

The collector exits with a nonzero code if a completed run has missing or invalid results.

## Q2 measurement protocol

Every weight tensor W with more than one dimension (convolution, linear, LSTM, and embedding weights; no biases or BatchNorm parameters) is perturbed as W ← W + σ · RMS(W) · ε with ε ~ N(0, I). The measurement code is `learning_rate_beta_1/sharpness/run.py` (tasks `trainnoise` and `noise`); the settings are fixed in `parameter_perturbation/run.sh` and checked by `collect_q2.py`.

| Setting | Value |
|---|---|
| Noise level σ | 0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5 |
| Noise draws | 20 per σ; the same draws for every model and both datasets |
| Evaluated weights | Schedule-Free: averaged point x; Linear/Cosine: last weights |
| Model state | Evaluation mode; BatchNorm statistics kept fixed |
| Train data (flatness) | CIFAR-10: fixed subset of 5,000 training images (no augmentation). IWSLT14: first 40 training batches |
| Test data (robustness) | Official test split |
| Damage | CIFAR-10: accuracy drop (%p). IWSLT14: token NLL increase (nats/token) |

The repository supplies code and data-download protocols for rerunning these experiments. It does not guarantee bit-identical numerical results. Reusing old checkpoints for resume or official test evaluation requires matching configuration, source, runtime, and data provenance. A fresh Linux GPU end-to-end run has not been performed for this distribution.
