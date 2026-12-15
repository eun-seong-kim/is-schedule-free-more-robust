"""Validation-only OAT summaries; incomplete and failed candidates stay in denominators."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from .config import canonical_json, config_hash, file_sha256
from .manifest import read_manifest, validate_manifest


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verified_status(folder: Path, row: dict) -> dict:
    if not (folder / "status.json").is_file():
        return {"status": "not_run", "verification": "no status artifact"}
    try:
        status = _read_json(folder / "status.json")
        if status.get("config_hash") != row["config_hash"] or status.get("run_id") != row["run_id"]:
            raise ValueError("status identity differs from manifest")
        if status.get("namespace") != "production":
            raise ValueError("only production namespace may enter scientific summaries")
        if status.get("status") != "completed":
            return {**status, "verification": "non-completed status retained; no final metric used"}
        required = {"final.pt", "final_eval.pt", "provenance.json", "resolved_config.json"}
        artifacts = status.get("artifacts", {})
        if not required.issubset(artifacts):
            raise ValueError("completed run is missing required artifact checksums")
        for name, digest in artifacts.items():
            file = folder / name
            if not file.is_file() or file_sha256(file) != digest:
                raise ValueError(f"artifact checksum mismatch: {name}")
        if config_hash(_read_json(folder / "resolved_config.json")) != row["config_hash"]:
            raise ValueError("resolved configuration differs from manifest")
        provenance = _read_json(folder / "provenance.json")
        if config_hash(provenance) != status.get("provenance_hash"):
            raise ValueError("provenance content hash mismatch")
        if not status.get("dataset_manifest_hash") or provenance.get("dataset_manifest_hash") != status["dataset_manifest_hash"]:
            raise ValueError("dataset provenance mismatch")
        if status.get("position", {}).get("update") != status.get("production_total_updates"):
            raise ValueError("completed run does not reach the full optimizer-update budget")
        metric_name = "accuracy" if row["resolved_config"]["task"] == "image_classification" else "token_nll"
        value = status.get("final_metrics", {}).get(metric_name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("invalid or absent final validation metric")
        return {**status, "verification": "artifact and provenance hashes verified"}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "integrity_failure", "verification": str(exc)}


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect_results(manifest_path="manifests/runs.jsonl", output_root="runs", destination="analysis", *,
                    common_targets=None, experiment_path="experiment.yaml", plots=True) -> dict:
    """Summarize final-checkpoint validation metrics, never test or best-validation values.

    By default a common target is the best finite final validation result over all
    methods/OAT points in the same workload and family, relaxed by 1 percentage
    point (image) or 1 percent relative NLL (translation). These are descriptive
    validation-derived targets, not external performance claims. A user-supplied
    mapping workload -> absolute target replaces that target; record it before
    inspecting held-out test results. Every axis denominator is its full YAML grid.
    """
    validation = validate_manifest(experiment_path, manifest_path)
    rows = read_manifest(manifest_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    statuses = {r["run_id"]: _verified_status(Path(output_root) / "production" / r["run_id"], r) for r in rows}
    absolute = []
    for row in rows:
        status = statuses[row["run_id"]]
        metric_name = "accuracy" if row["resolved_config"]["task"] == "image_classification" else "token_nll"
        record = {"index": row["index"], "run_id": row["run_id"], "workload": row["workload"],
                  "method": row["method"], "config_hash": row["config_hash"],
                  "status": status["status"], "metric": metric_name, "value": None,
                  "runtime_seconds": status.get("runtime_seconds"), "verification": status.get("verification")}
        if status["status"] == "completed":
            record["value"] = status["final_metrics"][metric_name]
            record.update({k: status["final_metrics"].get(k) for k in ("accuracy", "cross_entropy", "token_nll", "bleu")})
        record.update({k: row["resolved_config"]["optimizer"][k] for k in ("lr", "weight_decay", "beta1")})
        absolute.append(record)
    by_run = {r["run_id"]: r for r in absolute}
    target_map, target_metadata = {}, {}
    for workload in validation["workloads"]:
        group = [r for r in absolute if r["workload"] == workload]
        image = group[0]["metric"] == "accuracy"
        family = "SGD" if image else "AdamW"
        values = [r["value"] for r in group if r["status"] == "completed"]
        if common_targets and workload in common_targets:
            target = common_targets[workload]
            if isinstance(target, bool) or not isinstance(target, (float, int)) or not math.isfinite(target):
                raise ValueError(f"invalid common target for {workload}")
            origin = "user-specified absolute validation target"
        elif values:
            target = max(values) - 1.0 if image else min(values) * 1.01
            origin = "best final validation value pooled across workload/family OAT points, within 1pp accuracy or 1% NLL"
        else:
            target, origin = None, "no completed verified validation result"
        target_map[workload] = target
        target_metadata[workload] = {"family": family, "metric": group[0]["metric"], "target": target,
                                     "direction": ">=" if image else "<=", "origin": origin}
    groups = defaultdict(list)
    for row in rows:
        for member in row["sweep_memberships"]:
            record = {**by_run[row["run_id"]], "axis": member["axis"], "candidate": member["value"],
                      "is_center": member["is_center"]}
            groups[(row["workload"], row["method"], member["axis"])].append(record)
    curves, summaries = [], []
    for (workload, method, axis), records in groups.items():
        records.sort(key=lambda r: r["candidate"])
        image = records[0]["metric"] == "accuracy"
        complete = [r for r in records if r["status"] == "completed"]
        best = (max(r["value"] for r in complete) if image else min(r["value"] for r in complete)) if complete else None
        method_target = (best - 1.0 if image else best * 1.01) if best is not None else None
        common_target = target_map[workload]
        within_count, common_count = 0, 0
        best_candidates = []
        for record in records:
            value = record["value"]
            good = record["status"] == "completed"
            within = bool(good and method_target is not None and (value >= method_target if image else value <= method_target))
            shared = bool(good and common_target is not None and (value >= common_target if image else value <= common_target))
            within_count += within
            common_count += shared
            if good and value == best:
                best_candidates.append(record["candidate"])
            degradation = (best - value if image else (value / best - 1) * 100) if good and best is not None and (image or best != 0) else None
            curves.append({**record, "best_validation_on_axis": best, "performance_drop": degradation,
                           "drop_unit": "percentage_points" if image else "percent_relative_nll",
                           "within_method_tolerance": within, "meets_common_target": shared,
                           "common_target": common_target})
        counts = Counter(r["status"] for r in records)
        boundary = bool(best_candidates and (records[0]["candidate"] in best_candidates or records[-1]["candidate"] in best_candidates))
        count = len(records)
        summaries.append({"workload": workload, "method": method, "axis": axis, "candidate_count": count,
                          "completed_count": len(complete), "within_method_tolerance_count": within_count,
                          "within_method_tolerance_fraction": within_count / count,
                          "common_target_count": common_count, "common_target_fraction": common_count / count,
                          "numerical_failure_count": counts["numerical_failure"],
                          "numerical_failure_rate": counts["numerical_failure"] / count,
                          "infrastructure_failure_count": counts["infrastructure_failure"] + counts["integrity_failure"],
                          "integrity_failure_count": counts["integrity_failure"],
                          "not_run_count": counts["not_run"],
                          "incomplete_count": sum(n for state, n in counts.items() if state not in {"completed", "numerical_failure", "infrastructure_failure", "integrity_failure", "not_run"}),
                          "best_value": best, "best_candidates": best_candidates,
                          "best_on_search_boundary": boundary, "status_counts": dict(counts)})
    unique_counts = Counter(s["status"] for s in statuses.values())
    unique_total = len(statuses)
    summary = {"manifest": validation, "unique_run_status_counts": dict(unique_counts),
               "unique_numerical_failure_rate": unique_counts["numerical_failure"] / unique_total,
               "unique_infrastructure_failure_count": unique_counts["infrastructure_failure"] + unique_counts["integrity_failure"],
               "unique_integrity_failure_count": unique_counts["integrity_failure"],
               "common_targets": target_metadata, "axes": summaries,
               "interpretation": ["Final-budget validation metrics only; best-validation checkpoints are auxiliary.",
                                  "The shared center counts once as a unique training run and once in each axis grid.",
                                  "All grid candidates remain in coverage and failure denominators; absent/incomplete values are not successes.",
                                  "Numerical failures and infrastructure/integrity failures are reported separately.",
                                  "A boundary optimum indicates an unresolved search-range limit.",
                                  "Single seed 42 supports descriptive sensitivity only; no seed variance or statistical significance claim.",
                                  "Schedule-Free robustness advantage is a research question, not an assumed conclusion.",
                                  "Weight decay has different coupled, decoupled, and SF y-location semantics."]}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "sensitivity.json").write_text(json.dumps(curves, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(destination / "absolute.csv", absolute,
               ["index", "run_id", "workload", "method", "config_hash", "lr", "weight_decay", "beta1", "status", "metric", "value",
                "accuracy", "cross_entropy", "token_nll", "bleu", "runtime_seconds", "verification"])
    _write_csv(destination / "sensitivity.csv", curves,
               ["workload", "method", "axis", "candidate", "run_id", "is_center", "status", "metric", "value", "best_validation_on_axis",
                "performance_drop", "drop_unit", "within_method_tolerance", "meets_common_target", "common_target"])
    if plots:
        _plot(destination, curves, summaries)
    return summary


def _plot(destination: Path, curves: list[dict], summaries: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for workload in dict.fromkeys(c["workload"] for c in curves):
        for field, suffix in (("value", "absolute"), ("performance_drop", "degradation")):
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            for ax, axis in zip(axes, ("lr", "weight_decay", "beta1")):
                records = [c for c in curves if c["workload"] == workload and c["axis"] == axis]
                for method in dict.fromkeys(c["method"] for c in records):
                    points = sorted((c for c in records if c["method"] == method), key=lambda c: c["candidate"])
                    line, = ax.plot([c["candidate"] for c in points],
                                    [c[field] if c[field] is not None else math.nan for c in points], marker="o", label=method)
                    for point in points:
                        if point["status"] != "completed":
                            ax.plot(point["candidate"], 0.02, marker="x", color=line.get_color(), transform=ax.get_xaxis_transform())
                    boundary = next(s["best_on_search_boundary"] for s in summaries if s["workload"] == workload and s["method"] == method and s["axis"] == axis)
                    if boundary:
                        line.set_label(method + " [boundary optimum]")
                if axis in {"lr", "weight_decay"} and all(c["candidate"] > 0 for c in records):
                    ax.set_xscale("log")
                ax.set_xlabel(axis)
                image = records[0]["metric"] == "accuracy"
                ax.set_ylabel(("Accuracy (%)" if image else "Token NLL (nats)") if field == "value" else
                              ("Accuracy drop (percentage points)" if image else "NLL increase (% of axis best)"))
                ax.grid(alpha=0.25)
                ax.legend(fontsize=7)
            fig.suptitle(workload + ": final-checkpoint validation sensitivity (seed 42)")
            fig.text(0.5, 0.005, "x at panel bottom: failed, missing or incomplete candidate; these stay in coverage denominators.", ha="center", fontsize=8)
            fig.tight_layout(rect=(0, 0.04, 1, 0.94))
            fig.savefig(destination / f"{workload}_{suffix}.png", dpi=180)
            fig.savefig(destination / f"{workload}_{suffix}.pdf")
            plt.close(fig)
