# Q2: Weight-perturbation robustness

Numerical reproduction of **Q2 in the presentation**: does Schedule-Free find flatter, more robust solutions? Random noise is added to the weights of trained models, and the performance drop is measured on training data (flatness of the minimum) and on test data (robustness of performance).

Q2 does not train new models. It reuses the trained checkpoints of the **learning-rate sweep** in [`learning_rate_beta_1/`](../learning_rate_beta_1/README.md): Schedule-Free, Linear, and Cosine on CIFAR-10/WRN-16-8 and IWSLT14 De→En/LSTM, five learning rates each (30 configurations). In the reference runs, IWSLT14 Linear and Cosine diverged at LR 0.04, so 28 trained models are measured.

## Protocol

For each trained model, every weight tensor W with more than one dimension (convolution, linear, LSTM, and embedding weights; no biases or BatchNorm parameters) is perturbed as

```
W ← W + σ · RMS(W) · ε,   ε ~ N(0, I)
```

| Setting | Value |
|---|---|
| Noise level σ | 0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5 |
| Noise draws | 20 per σ; the same draws for every model and both datasets |
| Evaluated weights | Schedule-Free: averaged point x; Linear/Cosine: last weights |
| Model state | Evaluation mode; BatchNorm statistics kept fixed |
| Train data | CIFAR-10: fixed subset of 5,000 training images (no augmentation). IWSLT14: first 40 training batches |
| Test data | Official test split |
| Damage | CIFAR-10: accuracy drop (%p). IWSLT14: token NLL increase (nats/token) |

The settings are fixed in `run.sh` and checked by `collect_q2.py`. The measurement code is the shared `learning_rate_beta_1/sharpness/run.py` (tasks `trainnoise` and `noise`).

## Run

Install the shared environment and train the LR sweep as described in the [top-level README](../README.md) and [`learning_rate_beta_1/`](../learning_rate_beta_1/README.md):

```bash
bash install.sh
bash learning_rate_beta_1/run.sh prepare
bash learning_rate_beta_1/run.sh train --scope lr --all --keep-going
```

Then, from the top-level folder:

```bash
bash parameter_perturbation/run.sh
.venv/bin/python parameter_perturbation/collect_q2.py
```

- `run.sh` measures every LR-sweep model whose training status is `completed`, one after another on one GPU, and lists the skipped ones (e.g. the two diverged runs). Use `--run-id ID` for a single model and `--dry-run` to print the commands. Each model takes a few minutes per dataset.
- Results are written to `outputs/q2/RUN_ID/` (`x_` or `last_` + `trainnoise.json` / `noise_test.json`). Existing result files are skipped; delete them to measure again.
- `collect_q2.py` writes `outputs/q2_results.csv` and `outputs/q2_results.json`.

Environment overrides: `PYTHON`, `RUNS_ROOT` (trained runs, default `learning_rate_beta_1/experiments/runs/production`), `DATA_ROOT` (prepared data, default `learning_rate_beta_1/experiments/data`), and `OUT` (default `outputs/q2`). Measuring requires the complete run folders (`final.pt`, `final_eval.pt`, `status.json`, `resolved_config.json`) and the prepared data of `learning_rate_beta_1`.

## Outputs

`q2_results.csv` has one row per model, dataset (`train` / `test`), and σ: mean and standard deviation of the damage over the noise draws. Models whose training did not complete are kept with their status and no measurements.

`q2_results.json` contains the same rows plus the numbers shown in the presentation:

| Presentation | Field |
|---|---|
| Flatness on train data, robustness on test data (best-LR models) | `best_lr` (highest validation accuracy / lowest validation NLL per method) and the corresponding rows |
| Flat on train ⇒ robust on test | `spearman_train_vs_test`: Spearman ρ between train and test damage at σ = 0.4 over all models |
| Schedule-Free or learning rate? | `iwslt_test_damage_vs_lr`: IWSLT14 test damage at σ = 0.4 for every learning rate |

`collect_q2.py` exits with a nonzero code if a completed model has missing or invalid results.

This is a rerun protocol, not a guarantee of bit-identical results.
