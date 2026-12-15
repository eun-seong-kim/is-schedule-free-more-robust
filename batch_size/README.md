# Q1: Batch-size scaling

[Shared installation and complete Q1 workflow](../README.md)

Compare Schedule-Free, Linear, and Cosine on CIFAR-10/WRN-16-8 and IWSLT14 De→En/LSTM across **30 settings**. For k = 0.25, 0.5, 1, 2, 4, batch size and training epochs are multiplied by k, and LR by √k. Reference epochs are 300 for CIFAR-10 and 55 for IWSLT14.

Run these commands from this folder after installing the common environment:

```bash
bash run.sh list
bash run.sh check
bash run.sh prepare --allow-download
bash run.sh train --index 0 --smoke-updates 3
bash run.sh train --all --keep-going
```

`--index` is a zero-based position in the run list; `--run-id` selects one configuration by identifier. The smoke run is separate from production. `--keep-going` records failures, continues with other settings, and returns a nonzero exit code if any setting fails. It does not alter the configuration automatically.

Preparation reuses a verified corpus under `experiments/cache/` when available. With no cache, `--allow-download` permits a fresh download under `experiments/data/WORKLOAD/corpus_cache/`. Per-setting batch plans are saved under `experiments/data/`. To reuse data, preserve the complete cache, manifests, and referenced files, including matching resolved paths and checksums. Prepare data at the repository's final location.

After production training:

```bash
bash run.sh freeze-test
bash run.sh test --all --completed-only
bash run.sh sharpness --all --completed-only
```

Test evaluation records CIFAR-10 official test accuracy (%) and IWSLT14 token NLL (nats/token); sharpness records relative Hessian trace. The collector derives CIFAR test error as `100 − accuracy`. `--completed-only` reports skipped IDs and statuses; each selected completed run is validated during test/sharpness execution. Sharpness outputs default to `outputs/sharpness/`; use `--out` to choose another location.

Datasets and checkpoints are not included. Training outputs use `experiments/runs/production/RUN_ID/`. Sharpness requires `final_eval.pt`, `final.pt`, `status.json`, `resolved_config.json`, and the matching data/cache. Official test evaluation and training resumption require the full artifacts and compatible provenance.

Sharpness uses x for SF and last for baselines. It measures relative D H D using tensor RMS scales, with 5,000 CIFAR images/batch 200, 40 IWSLT batches, and 100 Hutchinson probes. IWSLT batch composition varies with k; 40 batches do not imply identical sample sets across settings. The shared guide documents the remaining defaults and interpretation.

From this folder, collect numerical results for **both experiment branches**:

```bash
../.venv/bin/python ../collect_q1.py
```

Outputs are written to the top-level `outputs/q1_results.csv` and `.json`, retaining all 84 Q1 configurations and their actual statuses. This is a rerun protocol, not a guarantee of bit-identical results. A fresh Linux GPU end-to-end run has not been performed for this distribution.
