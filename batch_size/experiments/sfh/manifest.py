"""Pure batch-study manifest generation: no model, dataset, or scheduler imports."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from .config import (ConfigError, batch_condition, canonical_json, config_hash,
                     file_sha256, load_experiment, resolve_config, validate_experiment)


def generate_rows(experiment: dict) -> list[dict]:
    """Expand methods x declared k values in YAML order; no fixed run count."""
    validate_experiment(experiment)
    rows, seen = [], set()
    for workload, w in experiment["workloads"].items():
        for method in w["methods"]:
            for k in experiment["batch_scaling"]["multipliers"]:
                resolved = resolve_config(experiment, workload, method, k=k)
                digest = config_hash(resolved)
                if digest in seen:
                    raise ConfigError("duplicate effective scientific configuration in batch conditions")
                seen.add(digest)
                rows.append({"index": len(rows),
                    "run_id": f"{workload}--{method}--{digest[:16]}",
                    "workload": workload, "method": method, "config_hash": digest,
                    "resolved_config": resolved,
                    "batch_condition": batch_condition(experiment, workload, method, k)})
    if len({r["run_id"] for r in rows}) != len(rows):
        raise ConfigError("run_id hash-prefix collision; refuse ambiguous manifest")
    return rows


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_run_index(rows: list[dict], path: str | Path, *, experiment_sha256: str, manifest_sha256: str) -> None:
    """Human preview only; actual optimizer values always come from resolved_config."""
    seed = rows[0]["resolved_config"]["seed"]
    lines = [f"Batch-size study: joint B=kB0, E=kE0, LR=sqrt(k)LR0; seed={seed}",
             "Generated viewing aid. experiment.yaml is the only configuration source.",
             f"experiment_sha256={experiment_sha256}", f"manifest_sha256={manifest_sha256}",
             "index | workload | method | k | batch field=value | target_epochs | LR (full precision) | WD | beta1 | beta2 | run_id"]
    for row in rows:
        cfg, condition = row["resolved_config"], row["batch_condition"]
        opt, training = cfg["optimizer"], cfg["training"]
        batch_field = condition["batch_field"]
        lines.append(" | ".join(map(str, (row["index"], row["workload"], row["method"], condition["k"],
            f"{batch_field}={training[batch_field]}", training["target_epochs"], repr(opt["lr"]),
            opt["weight_decay"], opt["beta1"], opt.get("beta2", "n/a"), row["run_id"]))))
    _atomic_text(Path(path), "\n".join(lines) + "\n")


def write_manifest(experiment_path: str | Path = "experiment.yaml", manifest_path: str | Path = "manifests/runs.jsonl") -> dict:
    rows = generate_rows(load_experiment(experiment_path))
    manifest_path = Path(manifest_path)
    _atomic_text(manifest_path, "".join(canonical_json(row) + "\n" for row in rows))
    summary = validate_manifest(experiment_path, manifest_path)
    write_run_index(rows, manifest_path.parent / "run_index.txt",
                    experiment_sha256=summary["experiment_sha256"], manifest_sha256=summary["manifest_sha256"])
    return summary


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        rows = []
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ConfigError(f"manifest line {line_number}: blank line is not a run")
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"manifest line {line_number}: {exc}") from exc
    if not rows:
        raise ConfigError("manifest is empty")
    return rows


def validate_manifest(experiment_path: str | Path = "experiment.yaml", manifest_path: str | Path = "manifests/runs.jsonl") -> dict:
    experiment = load_experiment(experiment_path)
    expected = generate_rows(experiment)
    actual = read_manifest(manifest_path)
    if len(actual) != len(expected):
        raise ConfigError(f"stale/incomplete manifest: expected {len(expected)} rows from YAML, found {len(actual)}")
    hashes, ids, indices = set(), set(), set()
    required = {"index", "run_id", "workload", "method", "config_hash", "resolved_config", "batch_condition"}
    for index, (row, target) in enumerate(zip(actual, expected)):
        if not isinstance(row, dict) or set(row) != required:
            raise ConfigError(f"manifest row {index}: unknown or missing fields")
        if type(row["index"]) is not int or row["index"] != index:
            raise ConfigError(f"manifest index sequence mismatch at line {index + 1}")
        if row["config_hash"] != config_hash(row["resolved_config"]):
            raise ConfigError(f"manifest row {index}: hash differs from stored configuration")
        if canonical_json(row) != canonical_json(target):
            raise ConfigError(f"manifest row {index} differs from current experiment.yaml; regenerate explicitly")
        for value, seen, label in ((row["index"], indices, "index"), (row["run_id"], ids, "run_id"),
                                   (row["config_hash"], hashes, "configuration")):
            if value in seen:
                raise ConfigError(f"duplicate {label} at row {index}")
            seen.add(value)
    centers = [r for r in actual if r["batch_condition"]["k"] == 1]
    method_count = sum(len(w["methods"]) for w in experiment["workloads"].values())
    if len(centers) != method_count:
        raise ConfigError("each method must have exactly one k=1 reference")
    ks = experiment["batch_scaling"]["multipliers"]
    for workload, w in experiment["workloads"].items():
        for method in w["methods"]:
            found = [r["batch_condition"]["k"] for r in actual if r["workload"] == workload and r["method"] == method]
            if found != ks:
                raise ConfigError(f"{workload}/{method}: missing or duplicate batch condition")
    return {"status": "valid", "unique_runs": len(actual),
            "workloads": dict(Counter(r["workload"] for r in actual)),
            "methods": dict(Counter(f"{r['workload']}/{r['method']}" for r in actual)),
            "centers": len(centers), "batch_multipliers": ks,
            "experiment_sha256": file_sha256(experiment_path), "manifest_sha256": file_sha256(manifest_path),
            "data_accessed": False, "total_updates": "UNRESOLVED_UNTIL_BATCH_PLAN_PREPARATION"}


def select_run(experiment_path: str | Path = "experiment.yaml", manifest_path: str | Path = "manifests/runs.jsonl", *,
               index: int | None = None, run_id: str | None = None) -> dict:
    if (index is None) == (run_id is None):
        raise ConfigError("select exactly one of index or run_id")
    validate_manifest(experiment_path, manifest_path)
    rows = read_manifest(manifest_path)
    if index is not None:
        if type(index) is not int or index < 0 or index >= len(rows):
            raise ConfigError(f"index outside [0,{len(rows) - 1}]")
        return rows[index]
    matches = [r for r in rows if r["run_id"] == run_id]
    if len(matches) != 1:
        raise ConfigError(f"unknown/ambiguous run_id: {run_id}")
    return matches[0]
