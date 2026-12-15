#!/usr/bin/env python3
"""Collect the 84 Q1 settings using only the Python standard library.

Reads official tests, never substitutes training/validation metrics for them.
Checkpoint and dataset bytes are not read or rehashed. Missing and failed runs
remain in the output; --allow-incomplete never excuses invalid artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys


PROJECTS = {"learning_rate_beta_1": (78, 54), "batch_size": (30, 30)}
SF = {"SGDScheduleFree", "AdamWScheduleFreePaper"}
TRAINING_STATES = {"running", "interrupted", "completed", "numerical_failure",
                   "resource_failure", "infrastructure_failure"}
DEFAULTS = {"hessian_samples": 5000, "hessian_batch": 200,
            "translation_batches": 40, "power_iters": 100,
            "power_tol": 0.001, "hutchinson": 100, "seed": 0}
FIELDS = ["experiment", "run_id", "workload", "method", "seed", "lr", "beta1",
          "weight_decay", "batch_size", "max_tokens", "epochs", "k", "axes",
          "training_status", "test_status", "sharpness_status", "record_status",
          "test_accuracy", "test_error_percent", "test_cross_entropy",
          "test_token_nll", "test_bleu", "trace", "trace_stderr",
          "sharpness_kind", "subset_samples", "subset_batches", "subset_sentences",
          "provenance_json_verified", "issues"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def positive_int(value):
    return type(value) is int and value > 0


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_string(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_object(path):
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"Expected a JSON object: {path.name}")
    return value


def manifest_rows(project, experiment):
    manifest = project / "manifests/runs.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    require(len(rows) == PROJECTS[experiment][0], "Unexpected full native manifest count")
    seen, selected = set(), []
    for row in rows:
        cfg = row["resolved_config"]
        rid = row["run_id"]
        require(isinstance(rid, str) and rid not in {"", ".", ".."}
                and "/" not in rid and "\\" not in rid, "Unsafe run_id")
        require(rid not in seen, f"Duplicate manifest run_id: {rid}")
        seen.add(rid)
        require(digest(cfg) == row["config_hash"], f"Manifest config hash differs: {rid}")
        require(cfg["seed"] == 42, f"Q1 requires training seed 42: {rid}")
        require(row["workload"] == cfg["workload"] and row["method"] == cfg["method"],
                f"Manifest identity differs: {rid}")
        require(rid == f"{cfg['workload']}--{cfg['method']}--{row['config_hash'][:16]}",
                f"Manifest run_id differs: {rid}")
        axes = sorted({m["axis"] for m in row.get("sweep_memberships", [])} & {"lr", "beta1"})
        if experiment == "batch_size" or axes:
            selected.append((row, ["batch_size"] if experiment == "batch_size" else axes))
    require(len(selected) == PROJECTS[experiment][1], "Unexpected Q1 scope count")
    if experiment == "learning_rate_beta_1":
        require(sum(axes == ["beta1", "lr"] for _, axes in selected) == 6,
                "Expected six shared LR/beta1 reference settings")
        require(sum("lr" in axes for _, axes in selected) == 30
                and sum("beta1" in axes for _, axes in selected) == 30,
                "Expected thirty settings per hyperparameter axis")
    return selected


def check_json_artifact(status, folder, name):
    recorded = status.get("artifacts", {}).get(name)
    path = folder / name
    if recorded is not None and path.is_file():
        require(hash_string(recorded), f"Malformed recorded hash for {name}")
        require(file_sha(path) == recorded, f"Recorded artifact hash differs: {name}")


def check_training(status, resolved, native, folder):
    cfg = native["resolved_config"]
    require(status.get("status") in TRAINING_STATES, "Unknown production training status")
    require(status.get("run_id") == native["run_id"], "Training run_id differs")
    require(status.get("config_hash") == native["config_hash"], "Training config hash differs")
    require(status.get("namespace") == "production", "Training namespace is not production")
    require(digest(resolved) == native["config_hash"] and resolved == cfg,
            "Saved resolved configuration differs from the selected setting")
    if "seed" in status:
        require(status["seed"] == cfg["seed"], "Training seed differs")
    check_json_artifact(status, folder, "resolved_config.json")
    if status.get("status") == "completed":
        total = status.get("production_total_updates")
        require(positive_int(total) and status.get("position", {}).get("update") == total,
                "Completed training has not reached its production budget")
        require(isinstance(status.get("final_metrics"), dict), "Missing final validation metadata")
    provenance = folder / "provenance.json"
    if provenance.is_file():
        observed = read_object(provenance)
        require(hash_string(status.get("provenance_hash"))
                and digest(observed) == status["provenance_hash"], "Provenance JSON hash differs")
        check_json_artifact(status, folder, "provenance.json")
        for field in ("dataset_manifest_hash", "batch_manifest_hash"):
            if field in status:
                require(hash_string(status[field]) and observed.get(field) == status[field],
                        f"Provenance {field} differs")
        return observed
    return None


def check_test(test, native, project, provenance):
    require(test.get("run_id") == native["run_id"], "Official test run_id differs")
    require(test.get("checkpoint") == "final_eval.pt", "Official test did not use final_eval.pt")
    require(test.get("used_for_tuning") is False, "Official test tuning flag is not false")
    freeze_path = project / "manifests/test_freeze.json"
    require(freeze_path.is_file(), "Official test freeze file is missing")
    freeze = read_object(freeze_path)
    require(test.get("freeze") == freeze, "Embedded official test freeze differs")
    require(freeze.get("experiment_sha256") == file_sha(project / "experiment.yaml"),
            "Frozen experiment YAML hash differs")
    require(freeze.get("runs_sha256") == file_sha(project / "manifests/runs.jsonl"),
            "Frozen native manifest hash differs")
    require(hash_string(freeze.get("project_source")), "Frozen source fingerprint is malformed")
    require(isinstance(freeze.get("rule"), str) and bool(freeze["rule"]), "Missing test freeze rule")
    if provenance is not None:
        require(provenance.get("project_source", {}).get("sha256") == freeze["project_source"],
                "Recorded training source fingerprint differs from the test freeze")
    metrics = test.get("metrics")
    require(isinstance(metrics, dict), "Missing official test metrics")
    values = {}
    if native["resolved_config"]["task"] == "image_classification":
        accuracy = metrics.get("accuracy")
        require(finite(accuracy) and 0 <= accuracy <= 100, "Invalid official test accuracy")
        require(metrics.get("samples") == 10000, "Official CIFAR test must contain 10000 samples")
        values.update(test_accuracy=accuracy, test_error_percent=100.0 - accuracy)
        if "cross_entropy" in metrics:
            require(finite(metrics["cross_entropy"]) and metrics["cross_entropy"] >= 0,
                    "Invalid official test cross-entropy")
            values["test_cross_entropy"] = metrics["cross_entropy"]
    else:
        nll = metrics.get("token_nll")
        require(finite(nll) and nll >= 0 and metrics.get("nll_unit") == "nats",
                "Invalid official token NLL or units")
        require(metrics.get("target_tokens") == 156928 and metrics.get("bleu_sentences") == 6750,
                "Official IWSLT test must contain 156928 target tokens and 6750 sentences")
        require(finite(metrics.get("nll_sum_nats")) and math.isclose(
            metrics["nll_sum_nats"] / metrics["target_tokens"], nll, rel_tol=1e-10, abs_tol=1e-12),
            "Official token NLL disagrees with sum/count")
        values["test_token_nll"] = nll
        if "bleu" in metrics:
            require(finite(metrics["bleu"]) and 0 <= metrics["bleu"] <= 100, "Invalid official BLEU")
            values["test_bleu"] = metrics["bleu"]
    return values


def check_sharpness(result, native, status):
    cfg, rid = native["resolved_config"], native["run_id"]
    kind = "x" if cfg["optimizer"]["name"] in SF else "last"
    require(result.get("kind") == kind, "Sharpness parameter location differs")
    meta, args = result.get("meta", {}), result.get("args", {})
    expected = {"run_id": rid, "workload": cfg["workload"], "method": cfg["method"],
                "optimizer": cfg["optimizer"]["name"],
                **{key: cfg["optimizer"][key] for key in ("lr", "beta1", "weight_decay")}}
    require(all(meta.get(key) == value for key, value in expected.items()), "Sharpness metadata differs")
    require(meta.get("teammate_final_metrics") == status.get("final_metrics"),
            "Sharpness final-validation metadata differs from training status")
    run_dir = args.get("run_dir")
    require(isinstance(run_dir, str) and Path(run_dir.rstrip("/\\")).name == rid,
            "Sharpness recorded run_dir basename differs")
    require(result.get("relative") is True and args.get("relative") is True,
            "Sharpness is not relative D H D")
    require(all(type(args.get(key)) is type(value) and args[key] == value
                for key, value in DEFAULTS.items()),
            "Sharpness default sampling/iteration arguments differ")
    require(isinstance(args.get("task"), list) and "sharpness" in args["task"]
            and args.get("tag") == "rel" and isinstance(args.get("kinds"), list)
            and sorted(args["kinds"]) == ["last", "x"], "Sharpness task/kinds/tag differs")
    location = result.get("load_info", {}).get("final_eval_parameter_location")
    require(location == ("x" if kind == "x" else "iterate"), "Saved evaluation parameter location differs")
    subset = result.get("subset", {})
    values = {"sharpness_kind": kind}
    if cfg["task"] == "image_classification":
        require(subset.get("samples") == 5000 and subset.get("batch_size") == 200
                and subset.get("subset_seed") == 12345, "CIFAR Hessian subset differs")
        values["subset_samples"] = subset["samples"]
    else:
        require(subset.get("translation_batches") == 40 and positive_int(subset.get("sentences")),
                "IWSLT Hessian subset is not forty nonempty batches")
        values.update(subset_batches=40, subset_sentences=subset["sentences"])
    scales, norms = result.get("relative_scales"), result.get("weight_norms", {})
    require(isinstance(scales, dict) and bool(scales), "Missing per-tensor RMS scales")
    selected_count = 0
    for name, scale in scales.items():
        require(finite(scale) and scale >= 0, "Invalid RMS scale (zero is allowed)")
        norm = norms.get(name, {})
        require(positive_int(norm.get("numel")) and finite(norm.get("rms"))
                and math.isclose(norm["rms"], scale, rel_tol=1e-7, abs_tol=1e-12),
                f"Selected tensor norm differs: {name}")
        selected_count += norm["numel"]
    require(selected_count == result.get("num_parameters"), "Selected parameter count differs")
    samples, trace, se = result.get("trace_samples"), result.get("trace"), result.get("trace_stderr")
    require(isinstance(samples, list) and len(samples) == 100 and all(finite(x) for x in samples),
            "Expected one hundred finite Hutchinson probe values")
    require(finite(trace), "Trace is nonfinite (negative finite trace is allowed)")
    require(finite(se) and se >= 0, "Trace Monte Carlo standard error is invalid")
    require(math.isclose(sum(samples) / len(samples), trace, rel_tol=1e-12, abs_tol=1e-12),
            "Trace disagrees with the probe mean")
    require(math.isclose(statistics.stdev(samples) / math.sqrt(len(samples)), se,
                         rel_tol=1e-6, abs_tol=1e-12), "Trace standard error disagrees with probes")
    values.update(trace=trace, trace_stderr=se)
    return values


def collect_one(root, experiment, native, axes):
    project = root / experiment / "experiments"
    cfg, rid = native["resolved_config"], native["run_id"]
    folder = project / "runs/production" / rid
    kind = "x" if cfg["optimizer"]["name"] in SF else "last"
    sharp = root / experiment / "outputs/sharpness" / rid / f"{kind}_sharpness_rel.json"
    row = dict.fromkeys(FIELDS)
    row.update(experiment=experiment, run_id=rid, workload=cfg["workload"], method=cfg["method"],
               seed=cfg["seed"], **{key: cfg["optimizer"][key] for key in ("lr", "beta1", "weight_decay")},
               batch_size=cfg["training"].get("batch_size"), max_tokens=cfg["training"].get("max_tokens"),
               epochs=cfg["training"].get("target_epochs", cfg["training"].get("epochs")),
               k=native.get("batch_condition", {}).get("k"), axes=axes, training_status="missing",
               test_status="missing", sharpness_status="missing", provenance_json_verified=False, issues=[])
    invalid, incomplete = False, False

    def attempt(label, function):
        nonlocal invalid
        try:
            return function()
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
            invalid = True
            row["issues"].append(f"{label}: {error}")
            return None

    status_path = folder / "status.json"
    status = attempt("training", lambda: read_object(status_path)) if status_path.is_file() else None
    provenance = None
    if status is not None:
        row["training_status"] = status.get("status", "invalid")
        validated = attempt("training", lambda: (check_training(
            status, read_object(folder / "resolved_config.json"), native, folder), True))
        if validated:
            provenance = validated[0]
            row["provenance_json_verified"] = provenance is not None
    elif status_path.exists():
        row["training_status"] = "invalid"

    if row["training_status"] == "numerical_failure" and not invalid:
        row.update(test_status="unavailable_training_failure", sharpness_status="unavailable_training_failure")
        if (folder / "frozen_test.json").exists() or sharp.exists():
            invalid = True
            row["issues"].append("Failed training has stale official-test or sharpness artifacts")
    elif row["training_status"] == "completed" and not invalid:
        test = folder / "frozen_test.json"
        if test.is_file():
            values = attempt("official test", lambda: check_test(read_object(test), native, project, provenance))
            row["test_status"] = "valid" if values is not None else "invalid"
            if values is not None:
                row.update(values)
        else:
            incomplete = True
            row["issues"].append("Official test result is missing")
        if sharp.is_file():
            values = attempt("sharpness", lambda: check_sharpness(read_object(sharp), native, status))
            row["sharpness_status"] = "valid" if values is not None else "invalid"
            if values is not None:
                row.update(values)
        else:
            incomplete = True
            row["issues"].append("Native sharpness result is missing")
    else:
        incomplete = True
        row.update(test_status="unverified_training", sharpness_status="unverified_training")
        row["issues"].append(f"Training is not a validated completed run: {row['training_status']}")
    row["record_status"] = ("invalid" if invalid else "incomplete" if incomplete else
                            "numerical_failure" if row["training_status"] == "numerical_failure" else "valid")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Repository root containing both experiment branches")
    parser.add_argument("--output-prefix", type=Path, default=Path("outputs/q1_results"),
                        help="Output prefix, relative to --root unless absolute")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Permit missing/running results in progress reports; invalid data still fails")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    records, global_issues = [], []
    for experiment in PROJECTS:
        try:
            selected = manifest_rows(root / experiment / "experiments", experiment)
            records.extend(collect_one(root, experiment, row, axes) for row, axes in selected)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            global_issues.append(f"{experiment}: {error}")
    if len(records) != 84 or len({r["run_id"] for r in records}) != 84:
        global_issues.append("Expected 84 unique Q1 settings (54 LR/beta1 plus 30 batch-size)")
    counts = {name: sum(r["record_status"] == name for r in records)
              for name in ("valid", "numerical_failure", "incomplete", "invalid")}
    failed = bool(global_issues or counts["invalid"] or (counts["incomplete"] and not args.allow_incomplete))
    result = {"schema_version": 1, "root": str(root), "expected_settings": 84,
              "settings": len(records), "counts": counts,
              "status": "invalid" if global_issues or counts["invalid"] else
                        "incomplete" if counts["incomplete"] else "complete",
              "allow_incomplete": args.allow_incomplete, "global_issues": global_issues,
              "validation_scope": {
                  "official_performance_source": "frozen_test.json only; never status.final_metrics",
                  "verified": ["manifest/config identity", "completed update budget", "available JSON artifact hashes",
                               "official freeze/config/manifest binding", "native sharpness metadata/defaults/probe statistics"],
                  "checkpoint_bytes_verified": False, "dataset_bytes_verified": False,
                  "runtime_reexecuted": False, "current_source_tree_fingerprint_recomputed": False,
                  "sharpness_checkpoint_byte_hash_recorded_by_native_output": False,
                  "note": "Sharpness is linked by metadata and recorded final-validation metrics, not a checkpoint byte hash. "
                          "Recorded training provenance is checked when supplied; this is not full checkpoint/data/runtime verification."},
              "records": records}
    prefix = args.output_prefix.expanduser()
    if not prefix.is_absolute():
        prefix = root / prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = Path(str(prefix) + ".json"), Path(str(prefix) + ".csv")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    for record in records:
        writer.writerow({**record, "axes": ";".join(record["axes"]),
                         "issues": " | ".join(record["issues"])})
    csv_path.write_text(stream.getvalue())
    print(json.dumps({"status": result["status"], "counts": counts, "settings": len(records),
                      "global_issues": global_issues, "json": str(json_path), "csv": str(csv_path),
                      "exit_code": int(failed)}, indent=2))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
