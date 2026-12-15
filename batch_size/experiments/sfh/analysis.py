"""Final-validation summaries for the joint batch/epoch/LR protocol."""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from .config import config_hash, file_sha256
from .manifest import read_manifest, validate_manifest


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verified_status(folder, row):
    if not (folder / "status.json").is_file():
        return {"status": "not_run", "verification": "no status artifact"}
    try:
        status = _read_json(folder / "status.json")
        if status.get("config_hash") != row["config_hash"] or status.get("run_id") != row["run_id"]:
            raise ValueError("status identity differs from manifest")
        if status.get("namespace") != "production":
            raise ValueError("only production may enter scientific summaries")
        if status.get("status") != "completed":
            return {**status, "verification": "non-completed status retained without a final metric"}
        required = {"final.pt", "final_eval.pt", "provenance.json", "resolved_config.json"}
        artifacts = status.get("artifacts", {})
        if not required.issubset(artifacts):
            raise ValueError("completed run lacks required checksums")
        for name, digest in artifacts.items():
            path = folder / name
            if not path.is_file() or file_sha256(path) != digest:
                raise ValueError(f"artifact checksum mismatch: {name}")
        if config_hash(_read_json(folder / "resolved_config.json")) != row["config_hash"]:
            raise ValueError("resolved configuration differs from manifest")
        provenance = _read_json(folder / "provenance.json")
        if config_hash(provenance) != status.get("provenance_hash"):
            raise ValueError("provenance content hash mismatch")
        for key in ("dataset_manifest_hash", "batch_manifest_hash"):
            if not status.get(key) or provenance.get(key) != status[key]:
                raise ValueError(f"{key} mismatch")
        total = status.get("production_total_updates")
        if type(total) is not int or total <= 0 or status.get("position", {}).get("update") != total:
            raise ValueError("completed run does not reach full budget")
        metric = "accuracy" if row["resolved_config"]["task"] == "image_classification" else "token_nll"
        value = status.get("final_metrics", {}).get(metric)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("invalid final validation metric")
        return {**status, "verification": "artifact and provenance hashes verified"}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "integrity_failure", "verification": str(exc)}


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect_results(manifest_path="manifests/runs.jsonl", output_root="runs", destination="analysis", *,
                    common_targets=None, experiment_path="experiment.yaml", plots=True):
    validation = validate_manifest(experiment_path, manifest_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    absolute = []
    for row in read_manifest(manifest_path):
        cfg = row["resolved_config"]
        state = _verified_status(Path(output_root) / "production" / row["run_id"], row)
        image = cfg["task"] == "image_classification"
        metric = "accuracy" if image else "token_nll"
        stats = state.get("training_statistics", {})
        record = {"index": row["index"], "run_id": row["run_id"], "config_hash": row["config_hash"],
                  "workload": row["workload"], "method": row["method"], "k": row["batch_condition"]["k"],
                  "batch": cfg["training"].get("batch_size", cfg["training"].get("max_tokens")),
                  "batch_unit": "images" if image else "max_tokens", "target_epochs": cfg["training"]["target_epochs"],
                  "lr": cfg["optimizer"]["lr"], "weight_decay": cfg["optimizer"]["weight_decay"],
                  "beta1": cfg["optimizer"]["beta1"], "status": state["status"], "metric": metric,
                  "value": None, "runtime_seconds": state.get("runtime_seconds"),
                  "execution_total_seconds": state.get("execution_total_seconds"),
                  "data_preparation_seconds": state.get("data_preparation_seconds"),
                  "total_updates": state.get("production_total_updates"), "warmup_updates": state.get("warmup_updates"),
                  "verification": state["verification"], **{key: stats.get(key) for key in
                      ("training_step_seconds", "processed_examples", "processed_source_tokens",
                       "processed_target_tokens", "padded_batch_tokens")}}
        if state["status"] == "completed":
            record["value"] = state["final_metrics"][metric]
            record.update({k: state["final_metrics"].get(k) for k in ("accuracy", "cross_entropy", "token_nll", "bleu")})
        absolute.append(record)
    groups = defaultdict(list)
    for record in absolute:
        groups[(record["workload"], record["method"])].append(record)
    summaries, curves = [], []
    for (workload, method), records in groups.items():
        records.sort(key=lambda r: r["k"])
        centers = [r for r in records if r["k"] == 1]
        if len(centers) != 1:
            raise ValueError("Each method requires exactly one k=1 reference")
        center = centers[0]
        reference = center["value"]
        image = center["metric"] == "accuracy"
        counts = Counter(r["status"] for r in records)
        complete = [r for r in records if r["status"] == "completed"]
        best = (max(r["value"] for r in complete) if image else min(r["value"] for r in complete)) if complete else None
        boundary = bool(complete and any(r["value"] == best and r["k"] in
                        (records[0]["k"], records[-1]["k"]) for r in complete))
        within_count = 0
        for record in records:
            drop = None
            if record["value"] is not None and reference is not None:
                drop = reference - record["value"] if image else ((record["value"] / reference - 1) * 100 if reference > 0 else None)
            within = (drop is not None and (record["value"] >= reference - 1.0 if image
                                           else record["value"] <= reference * 1.01))
            within_count += within
            shared = None
            if common_targets and workload in common_targets:
                target = common_targets[workload]
                if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target):
                    raise ValueError("Common validation target must be finite")
                shared = record["value"] is not None and (record["value"] >= target if image else record["value"] <= target)
            curves.append({**record, "reference_k1_value": reference, "reference_status": center["status"],
                           "performance_drop": drop, "drop_unit": "percentage_points" if image else "percent_relative_nll",
                           "within_reference_tolerance": within, "meets_common_target": shared})
        n = len(records)
        summaries.append({"workload": workload, "method": method, "candidate_count": n,
                          "completed_count": counts["completed"], "reference_k1_value": reference,
                          "reference_status": center["status"], "within_reference_tolerance_count": within_count,
                          "within_reference_tolerance_fraction": within_count / n if reference is not None else None,
                          "numerical_failure_count": counts["numerical_failure"],
                          "numerical_failure_rate": counts["numerical_failure"] / n,
                          "resource_failure_count": counts["resource_failure"],
                          "infrastructure_failure_count": counts["infrastructure_failure"],
                          "integrity_failure_count": counts["integrity_failure"], "not_run_count": counts["not_run"],
                          "status_counts": dict(counts), "best_observed_value": best, "best_on_search_boundary": boundary})
    summary = {"manifest": validation, "unique_run_status_counts": dict(Counter(r["status"] for r in absolute)),
               "methods": summaries, "common_targets": common_targets or {},
               "interpretation": ["Batch, epoch budget and LR change jointly under the predeclared protocol.",
                                  "Reference is each method's k=1 final validation result.",
                                  "Failed/missing/incomplete settings remain in planned denominators.",
                                  "Missing k=1 reference gives unknown degradation and tolerance fractions.",
                                  "Numerical, OOM/resource, infrastructure and integrity failures are separate.",
                                  "Epoch scaling does not guarantee equal updates, exposure or runtime.",
                                  "Native training BatchNorm depends on the physical batch.",
                                  "Seed 42 only: no significance or seed-variance claim.",
                                  "No Schedule-Free advantage is assumed; no test metrics are collected."]}
    for name, value in (("summary.json", summary), ("sensitivity.json", curves)):
        (destination / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    fields = ["index", "run_id", "workload", "method", "k", "batch", "batch_unit", "target_epochs", "lr", "weight_decay", "beta1",
              "status", "metric", "value", "accuracy", "cross_entropy", "token_nll", "bleu", "total_updates", "warmup_updates",
              "training_step_seconds", "runtime_seconds", "execution_total_seconds", "data_preparation_seconds", "processed_examples", "processed_source_tokens",
              "processed_target_tokens", "padded_batch_tokens", "verification"]
    _write_csv(destination / "absolute.csv", absolute, fields)
    _write_csv(destination / "sensitivity.csv", curves, fields + ["reference_k1_value", "reference_status",
               "performance_drop", "drop_unit", "within_reference_tolerance", "meets_common_target"])
    if plots:
        _plot(destination, curves)
    return summary


def _plot(destination, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for workload in dict.fromkeys(c["workload"] for c in curves):
        for field, suffix in (("value", "absolute"), ("performance_drop", "degradation"),
                              ("training_step_seconds", "training_time"), ("runtime_seconds", "runtime")):
            fig, ax = plt.subplots(figsize=(7.5, 4.7))
            records = [c for c in curves if c["workload"] == workload]
            image = records[0]["metric"] == "accuracy"
            for method in dict.fromkeys(c["method"] for c in records):
                points = sorted((c for c in records if c["method"] == method), key=lambda c: c["batch"])
                values = [c.get(field) if c["status"] == "completed" and c.get(field) is not None else math.nan for c in points]
                line, = ax.plot([c["batch"] for c in points], values, "o-", label=method)
                for c in points:
                    if c["status"] != "completed":
                        ax.plot(c["batch"], .025, marker="x", color=line.get_color(), transform=ax.get_xaxis_transform())
            ax.set_xscale("log", base=2)
            ticks = sorted({c["batch"] for c in records})
            ax.set_xticks(ticks, [str(x) for x in ticks])
            ax.set_xlabel("Global image batch" if image else "Global max_tokens batching limit")
            if field == "value":
                label = "Accuracy (%)" if image else "Token NLL (nats)"
            elif field == "performance_drop":
                label = "Accuracy drop from k=1 (pp)" if image else "NLL increase from k=1 (%)"
            else:
                label = "Seconds: training steps" if field == "training_step_seconds" else "Seconds: training, validation and checkpoints"
            ax.set_ylabel(label)
            ax.set_title(workload + ": joint batch/epoch/LR protocol, seed 42")
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
            fig.text(.5, .01, "Bottom x: failed, missing or incomplete; no metric imputed.", ha="center", fontsize=8)
            fig.tight_layout(rect=(0, .035, 1, 1))
            fig.savefig(destination / f"{workload}_{suffix}.png", dpi=180)
            fig.savefig(destination / f"{workload}_{suffix}.pdf")
            plt.close(fig)
