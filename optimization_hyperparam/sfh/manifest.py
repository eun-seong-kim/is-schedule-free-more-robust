"""Create and inspect the training-configuration manifest, without touching data."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile

from .config import ConfigError, canonical_json, config_hash, file_sha256, load_experiment, resolve_config, validate_experiment

AXES = (("lr", "lr_multipliers"), ("weight_decay", "weight_decay_multipliers"), ("beta1", "beta1_values"))


def generate_rows(experiment: dict) -> list[dict]:
    """Preserve YAML insertion order and coalesce equivalent numeric centers."""
    validate_experiment(experiment)
    unique: dict[str, dict] = {}
    for workload, w in experiment["workloads"].items():
        for method in w["methods"]:
            base = resolve_config(experiment, workload, method)
            center_hash = config_hash(base)
            unique[center_hash] = {"workload": workload, "method": method,
                                   "config_hash": center_hash, "resolved_config": base,
                                   "sweep_memberships": []}
            for axis, key in AXES:
                center = base["optimizer"][axis]
                for candidate in experiment["sweep"][key]:
                    value = float(candidate) if axis == "beta1" else float(Decimal(str(center)) * Decimal(str(candidate)))
                    resolved = resolve_config(experiment, workload, method, {axis: value})
                    if value == center:
                        resolved = deepcopy(base)
                    digest = config_hash(resolved)
                    if digest not in unique:
                        unique[digest] = {"workload": workload, "method": method,
                                          "config_hash": digest, "resolved_config": resolved,
                                          "sweep_memberships": []}
                    unique[digest]["sweep_memberships"].append({"axis": axis, "value": value,
                                                               "is_center": value == center})
    rows = []
    for index, row in enumerate(unique.values()):
        rows.append({"index": index,
                     "run_id": f"{row['workload']}--{row['method']}--{row['config_hash'][:16]}",
                     **row})
    if len({r["run_id"] for r in rows}) != len(rows):
        raise ConfigError("run_id hash-prefix collision; refuse ambiguous manifest")
    return rows


def write_manifest(experiment_path: str | Path = "experiment.yaml", manifest_path: str | Path = "manifests/runs.jsonl") -> dict:
    experiment_path, manifest_path = Path(experiment_path), Path(manifest_path)
    rows = generate_rows(load_experiment(experiment_path))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=manifest_path.name + ".", dir=manifest_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(canonical_json(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, manifest_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return validate_manifest(experiment_path, manifest_path)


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
    e = load_experiment(experiment_path)
    expected = generate_rows(e)
    actual = read_manifest(manifest_path)
    if len(actual) != len(expected):
        raise ConfigError(f"stale/incomplete manifest: expected {len(expected)} rows from YAML, found {len(actual)}")
    hashes, ids, indices = set(), set(), set()
    for index, (row, target) in enumerate(zip(actual, expected)):
        for field in ("index", "run_id", "config_hash", "workload", "method", "resolved_config", "sweep_memberships"):
            if field not in row:
                raise ConfigError(f"manifest row {index}: missing {field}")
        if row["index"] != index:
            raise ConfigError(f"manifest index sequence mismatch at line {index + 1}")
        if row["config_hash"] != config_hash(row["resolved_config"]):
            raise ConfigError(f"manifest row {index}: config hash does not match stored configuration")
        if canonical_json(row) != canonical_json(target):
            raise ConfigError(f"manifest row {index} differs from current experiment.yaml; regenerate explicitly")
        for value, seen, label in ((row["index"], indices, "index"), (row["run_id"], ids, "run_id"),
                                   (row["config_hash"], hashes, "configuration")):
            if value in seen:
                raise ConfigError(f"duplicate {label} at row {index}")
            seen.add(value)
    workloads = Counter(r["workload"] for r in actual)
    methods = Counter(f"{r['workload']}/{r['method']}" for r in actual)
    centers = [r for r in actual if len(r["sweep_memberships"]) == len(AXES)
               and all(m["is_center"] for m in r["sweep_memberships"])]
    expected_centers = sum(len(w["methods"]) for w in e["workloads"].values())
    if len(centers) != expected_centers:
        raise ConfigError("every method must have exactly one center shared by all axes")
    for workload, w in e["workloads"].items():
        for method in w["methods"]:
            points = [r for r in actual if r["workload"] == workload and r["method"] == method]
            for axis, key in AXES:
                memberships = [m for r in points for m in r["sweep_memberships"] if m["axis"] == axis]
                if len(memberships) != len(e["sweep"][key]) or sum(m["is_center"] for m in memberships) != 1:
                    raise ConfigError(f"{workload}/{method}/{axis}: missing/duplicate OAT membership")
    return {"status": "valid", "unique_runs": len(actual), "workloads": dict(workloads), "methods": dict(methods),
            "centers": len(centers), "candidates_per_axis": {a: len(e["sweep"][k]) for a, k in AXES},
            "experiment_sha256": file_sha256(experiment_path), "manifest_sha256": file_sha256(manifest_path),
            "data_accessed": False, "total_updates": "UNRESOLVED_UNTIL_DATA_PREPARATION"}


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
