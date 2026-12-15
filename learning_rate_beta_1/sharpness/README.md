# Sharpness and weight perturbations

Measure Hessian sharpness and weight-noise sensitivity of completed training checkpoints. These scripts do not train models. They import the adjacent `experiments/sfh` package for models, data, and evaluation; keep `sharpness/` and `experiments/` together.

Use the shared environment described in the [installation guide](../../README.md). CUDA is required. The preferred entry point is the branch's `run.sh`; see the [experiment instructions](../README.md).

## Run sharpness

Run these commands from `batch_size/` or `learning_rate_beta_1/`, the directory containing `run.sh`, `experiments/`, and `sharpness/`.

```bash
bash run.sh sharpness --all --completed-only
```

The direct CLI measures one run:

```bash
RUN_ID=REPLACE_WITH_RUN_ID_FROM_LIST
../.venv/bin/python sharpness/run.py \
  --run-dir "experiments/runs/production/$RUN_ID" \
  --data-root experiments/data \
  --out outputs/sharpness \
  --task sharpness --kinds x last --relative --tag rel
```

Replace `RUN_ID` with a completed run ID. Its directory must contain `final_eval.pt`, `final.pt`, `status.json`, and `resolved_config.json`. Supply the complete prepared data and any referenced corpus cache, not just the Hessian subset. The loader also constructs evaluation/BatchNorm data and reconstructs the SF states. Existing corpus references must retain their recorded resolved paths and checksums.

`--kinds x last` selects the saved evaluation point x for Schedule-Free runs and the last iterate for baselines. `--relative` measures **D H D**, where each selected parameter tensor is scaled by its own weight RMS. `--tag rel` adds a filename suffix; it does not change the calculation.

Results are written to `outputs/sharpness/RUN_ID/x_sharpness_rel.json` or `last_sharpness_rel.json`. The direct CLI skips an existing target without validating its contents. The `run.sh` wrapper rejects an existing target. Use a different output directory or tag for a new measurement.

## What is measured

| Item | Default behavior |
|---|---|
| Loss | Sample/token-weighted training data loss, including configured label smoothing; optimizer weight decay is not added to the loss |
| Model mode | Evaluation mode: dropout off and saved BatchNorm statistics fixed |
| CIFAR subset | 5,000 training images without augmentation, batch size 200; fixed subset seed 12345 |
| IWSLT subset | First 40 batches of the epoch-0 training plan |
| Relative coordinates | Tensors with `dim > 1`, including convolution, linear, LSTM, and embedding weights; other parameters remain fixed |
| Trace | Hutchinson estimate with 100 Rademacher probes (`--hutchinson`) |
| Eigenvalue | Power iteration limit 100 per pass, relative-change tolerance 0.001 (`--power-iters`, `--power-tol`); a separate shifted pass may also run |
| Random seed | `--seed 0`; power, shifted power, and trace use seeds 0, 7, and 1 respectively |

The relative scale is **per tensor**, not per layer. Biases and one-dimensional BatchNorm/norm parameters are excluded from the relative Hessian. A selected tensor with RMS zero remains in `relative_scales` with scale `0.0`; its D H D contribution is zero. There is no epsilon floor or inverse-RMS scaling. Omitting `--relative` instead measures the unscaled Hessian over all trainable parameters.

For IWSLT, different batch-size conditions can contain different sentences in their first 40 batches. Compare results with the objective, subset, and coordinate convention in view. The code disables cuDNN for translation to support LSTM second derivatives.

## JSON fields and interpretation

Sharpness fields are at the JSON root, alongside `meta`, `env`, `args`, `kind`, `load_info`, and total `seconds`:

| Fields | Meaning |
|---|---|
| `subset`, `loss`, `num_parameters`, `relative` | Actual subset, weighted mean data loss, number of selected scalar parameters, and coordinate mode |
| `relative_rule`, `relative_scales` | Present with `--relative`; tensor-name-to-RMS mapping for the selected tensors |
| `trace`, `trace_stderr`, `trace_samples`, `trace_seconds` | Mean probe estimate, Monte Carlo standard error, individual probe values, and elapsed trace time; present when `--hutchinson > 0` |
| `lambda_max`, `power_history`, `power_iterations`, `power_converged`, `power_seconds` | Native eigenvalue estimate, first-pass history/count, early-stop flag, and elapsed power time |
| `lambda_min_estimate`, `shifted_power_history`, `shifted_power_converged` | Present only when the first pass ends negative and triggers a shifted pass |
| `weight_norms` | Per-parameter `l2`, `rms`, and `numel` for **all** named parameters, including biases; this does not indicate which parameters entered the relative Hessian |

Use **trace as the primary sharpness quantity**. It is signed and is not divided by the parameter count. `trace_stderr` describes Monte Carlo uncertainty from the probes at one trained checkpoint, not variability across training seeds. Do not compare absolute values across different workloads as though they were the same objective.

Treat `lambda_max` as an auxiliary estimate. Ordinary power iteration targets the eigenvalue with the largest magnitude. If the first result is negative, the code shifts the operator, runs power iteration again, then adds back the negative shift. The convergence flags only mean a pass stopped before its iteration limit; they are not residual-based accuracy certificates. In particular, a shifted pass can stop after five iterations, and undoing a large shift can produce a tiny value through cancellation. Inspect both histories before interpreting such results. This code does not correct or certify the returned eigenvalue.

## Other tasks

| `--task` | Purpose |
|---|---|
| `sanity` | Reloaded-model metrics, SF x reconstruction diagnostics from y/z, and HVP timing |
| `noise` | Relative Gaussian weight noise on validation or test data; controlled by `--eval-split`, `--sigmas`, and `--noise-seeds` |
| `trainnoise` | The same perturbation rule on the fixed training subset; controlled by `--train-sigmas` and `--train-noise-seeds` |

The noise rule is `W += sigma * RMS(W) * N(0, I)` for tensors with `dim > 1`. `summarize.py` expects its specific aligned train/validation/test perturbation files and matching grids; it is not a general sharpness-only collector.
