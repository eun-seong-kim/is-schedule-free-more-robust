#!/usr/bin/env python3
"""Collect Q2 (weight-perturbation robustness) results into tables. Standard library only.

Reads the per-run outputs of parameter_perturbation/run.sh and writes
  outputs/q2_results.csv   one row per (run, data split, sigma): mean / std damage over noise draws
  outputs/q2_results.json  the same rows plus the summary numbers used in the presentation:
                           - best-LR model of each method (highest validation accuracy / lowest validation NLL)
                           - Spearman rank correlation of train vs test damage at sigma = 0.4 (all runs)
                           - IWSLT14 test damage at sigma = 0.4 for every learning rate

Damage: CIFAR-10 accuracy drop in %p (clean - perturbed); IWSLT14 token NLL increase (perturbed - clean).
Every LR-scope configuration of the manifest is kept; runs whose training did not complete are recorded
with their status. Missing or invalid outputs of completed runs give a nonzero exit code.

Usage:  python parameter_perturbation/collect_q2.py [--results DIR] [--runs-root DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]   # must match run.sh
NOISE_SEEDS = 20
SUMMARY_SIGMA = 0.4
FILES = {"train": "{kind}_trainnoise.json", "test": "{kind}_noise_test.json"}

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "learning_rate_beta_1/experiments"


def lr_scope(manifest):
    rows = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if any(m["axis"] == "lr" for m in row.get("sweep_memberships", [])):
            cfg = row["resolved_config"]
            rows.append({"run_id": row["run_id"], "workload": cfg["workload"], "method": cfg["method"],
                         "lr": cfg["optimizer"]["lr"]})
    return rows


def damage(workload, clean, perturbed):
    if workload.startswith("cifar"):
        return clean["accuracy"] - perturbed["accuracy"]
    return perturbed["token_nll"] - clean["token_nll"]


def read_split(path, workload):
    """Return ({sigma: (mean, std, n)}, meta) after checking the noise grid and draws."""
    d = json.loads(path.read_text())
    rows = d["results"]["bn_fixed"] if isinstance(d["results"], dict) else d["results"]
    sigmas = d.get("sigmas") or d.get("train_sigmas")
    seeds = d.get("noise_seeds")
    if [float(s) for s in sigmas] != SIGMAS or seeds != NOISE_SEEDS:
        raise ValueError(f"{path.name}: grid {sigmas} / {seeds} draws differ from Q2 settings")
    curve = {}
    for s in SIGMAS:
        vals = [damage(workload, d["clean"], r) for r in rows if float(r["sigma"]) == s]
        expected = 1 if s == 0 else NOISE_SEEDS
        if len(vals) != expected or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"{path.name}: sigma {s} has {len(vals)} valid draws, expected {expected}")
        curve[s] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0, len(vals))
    return curve, d["meta"]


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1   # average rank for ties
            i = j + 1
        return r
    if len(a) < 3:
        return None                      # not defined for fewer than three models
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    var = sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(var) if var > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "outputs/q2"), help="output directory of run.sh")
    ap.add_argument("--runs-root", default=str(PROJECT / "runs/production"), help="Q1 LR training runs")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    results, runs_root, out = Path(args.results), Path(args.runs_root), Path(args.out)

    runs, problems = [], []
    for row in lr_scope(PROJECT / "manifests/runs.jsonl"):
        kind = "x" if "_sf" in row["method"] else "last"
        status_file = runs_root / row["run_id"] / "status.json"
        status = json.loads(status_file.read_text()).get("status") if status_file.exists() else None
        entry = {**row, "kind": kind, "training_status": status, "curves": {}, "val_metrics": None}
        paths = {split: results / row["run_id"] / f.format(kind=kind) for split, f in FILES.items()}
        if status not in (None, "completed") and not any(p.exists() for p in paths.values()):
            runs.append(entry)            # e.g. numerical failure during training: recorded, no metrics
            continue
        try:
            for split, path in paths.items():
                curve, meta = read_split(path, row["workload"])
                entry["curves"][split] = curve
                entry["val_metrics"] = meta.get("teammate_final_metrics")
            entry["training_status"] = status or "completed"
        except (OSError, ValueError, KeyError) as e:
            problems.append(f"{row['run_id']}: {e}")
        runs.append(entry)

    # Table: one row per run / split / sigma.
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for r in runs:
        if not r["curves"]:
            table.append({"run_id": r["run_id"], "workload": r["workload"], "method": r["method"], "lr": r["lr"],
                          "model": r["kind"], "training_status": r["training_status"], "split": "", "sigma": "",
                          "damage_mean": "", "damage_std": "", "draws": ""})
            continue
        for split, curve in r["curves"].items():
            for s, (m, sd, n) in curve.items():
                table.append({"run_id": r["run_id"], "workload": r["workload"], "method": r["method"], "lr": r["lr"],
                              "model": r["kind"], "training_status": r["training_status"], "split": split,
                              "sigma": s, "damage_mean": m, "damage_std": sd, "draws": n})
    with open(out / "q2_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # Summary numbers shown in the presentation.
    valid = [r for r in runs if r["curves"]]
    best = {}
    for r in valid:
        metrics = r["val_metrics"] or {}
        score = metrics.get("accuracy") if r["workload"].startswith("cifar") else -metrics.get("token_nll", math.inf)
        key = (r["workload"], r["method"])
        if score is not None and (key not in best or score > best[key][0]):
            best[key] = (score, r)
    summary = {"damage_definition": {"cifar10": "accuracy drop (%p)", "iwslt14": "token NLL increase (nats/token)"},
               "sigmas": SIGMAS, "noise_draws": NOISE_SEEDS,
               "best_lr": [{"workload": w, "method": m, "lr": r["lr"], "run_id": r["run_id"]}
                           for (w, m), (_, r) in sorted(best.items())],
               "spearman_train_vs_test": {}, "iwslt_test_damage_vs_lr": []}
    for workload in sorted({r["workload"] for r in valid}):
        group = [r for r in valid if r["workload"] == workload]
        a = [r["curves"]["train"][SUMMARY_SIGMA][0] for r in group]
        b = [r["curves"]["test"][SUMMARY_SIGMA][0] for r in group]
        summary["spearman_train_vs_test"][workload] = {"sigma": SUMMARY_SIGMA, "models": len(group),
                                                       "rho": spearman(a, b)}
    for r in sorted(valid, key=lambda r: (r["method"], r["lr"])):
        if r["workload"].startswith("iwslt"):
            summary["iwslt_test_damage_vs_lr"].append({"method": r["method"], "lr": r["lr"], "sigma": SUMMARY_SIGMA,
                                                       "test_damage": r["curves"]["test"][SUMMARY_SIGMA][0]})
    json.dump({"summary": summary, "rows": table, "problems": problems},
              open(out / "q2_results.json", "w"), indent=2)

    print(f"Q2: {len(valid)} runs with results, {len(runs) - len(valid) - len(problems)} not completed "
          f"in training, {len(problems)} problems -> {out / 'q2_results.csv'}")
    for p in problems:
        print("  problem:", p)
    for (w, m), (_, r) in sorted(best.items()):
        print(f"  best LR  {w:16s} {m:14s} {r['lr']}")
    for w, s in summary["spearman_train_vs_test"].items():
        rho = "n/a" if s["rho"] is None else f"{s['rho']:.2f}"
        print(f"  rho(train, test) at sigma {SUMMARY_SIGMA}  {w:16s} {rho} ({s['models']} models)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
