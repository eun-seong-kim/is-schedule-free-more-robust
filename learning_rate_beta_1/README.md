# Q1: Learning rate · Momentum β₁

[Shared installation and complete Q1 workflow](../README.md)

Compare Schedule-Free, Linear, and Cosine on CIFAR-10/WRN-16-8 and IWSLT14 De→En/LSTM. LR and β₁ each have 30 configurations and share six reference settings: the default `hyperparam` scope contains **54 unique settings**. Reference epochs are 300 for CIFAR-10 and 55 for IWSLT14.

Run these commands from this folder after installing the common environment:

```bash
bash run.sh list
bash run.sh list --scope lr
bash run.sh list --scope beta1
bash run.sh check
bash run.sh prepare
bash run.sh train --index 0 --smoke-updates 3
bash run.sh train --all --keep-going
```

Use the default scope to run both axes without repeating the six reference settings. `--index` is a zero-based position within the selected scope; `--run-id` selects a configuration by identifier. `check` validates the full native 78-row manifest, while the launcher selects only the 54 LR/β₁ settings. The smoke run is separate from production.

`--keep-going` retains failures and continues through the remaining settings. The final exit code remains nonzero if any setting fails, and LR is never adjusted automatically. The reference runs had two numerical failures: IWSLT14 Linear and Cosine at LR 0.04. These configurations remain in the selection and final report. Do not infer a completed-run count from the fact that the command finished.

`prepare` downloads and preprocesses CIFAR and IWSLT into `experiments/data/`, including fixed splits and batch plans. Reusing data requires each workload's manifest and every referenced file; checksums are verified before reuse. Prepare data at the repository's final location.

After production training:

```bash
bash run.sh freeze-test
bash run.sh test --all --completed-only
bash run.sh sharpness --all --completed-only
```

Test evaluation records CIFAR-10 official test accuracy (%) and IWSLT14 token NLL (nats/token); sharpness records relative Hessian trace. The collector derives CIFAR test error as `100 − accuracy`. `--completed-only` reports skipped run IDs and statuses, including numerical failures. Completed artifacts are validated again during test/sharpness execution. Sharpness outputs default to `outputs/sharpness/`; use `--out` to choose another location.

Datasets and checkpoints are not included. Training outputs use `experiments/runs/production/RUN_ID/`. Sharpness requires `final_eval.pt`, `final.pt`, `status.json`, `resolved_config.json`, and the matching data. Official test evaluation and training resumption require the full artifacts and compatible provenance.

Sharpness uses SF's averaged point x and baselines' last weights. It measures relative D H D using tensor RMS scales, with 5,000 CIFAR images/batch 200, 40 IWSLT batches, and 100 Hutchinson probes. The shared guide documents the remaining defaults and interpretation.

From this folder, collect numerical results for **both experiment branches**:

```bash
../.venv/bin/python ../collect_q1.py
```

Outputs are written to the top-level `outputs/q1_results.csv` and `.json`, retaining all 84 Q1 configurations and their actual statuses. This is a rerun protocol, not a guarantee of bit-identical results. A fresh Linux GPU end-to-end run has not been performed for this distribution.
