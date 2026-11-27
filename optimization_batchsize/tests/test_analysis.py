"""Synthetic analysis artifacts only: no datasets, torch, or model execution."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from sfh.analysis import collect_results
from sfh.config import config_hash, file_sha256, load_experiment
from sfh.manifest import read_manifest, write_manifest


ROOT = Path(__file__).resolve().parents[1]


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


@pytest.fixture
def study(tmp_path):
    config = load_experiment(ROOT / "experiment.yaml")
    config["paths"] = {"data": str(tmp_path / "data"), "output": str(tmp_path / "runs"),
                       "cache": str(tmp_path / "read-only-cache")}
    config_path, manifest = tmp_path / "experiment.yaml", tmp_path / "manifests" / "runs.jsonl"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    write_manifest(config_path, manifest)
    rows = read_manifest(manifest)
    return {"config": config_path, "manifest": manifest, "rows": rows,
            "output": tmp_path / "runs", "destination": tmp_path / "analysis"}


def _row(study, workload, method, k):
    return next(r for r in study["rows"] if r["workload"] == workload and r["method"] == method
                and r["batch_condition"]["k"] == k)


def _status(study, row, state, *, namespace="production", **extra):
    folder = study["output"] / namespace / row["run_id"]
    value = {"status": state, "namespace": namespace, "run_id": row["run_id"],
             "config_hash": row["config_hash"], **extra}
    _json(folder / "status.json", value)
    return folder, value


def _complete(study, row, primary):
    """Fake checkpoint bytes are never deserialized; the collector verifies hashes."""
    folder = study["output"] / "production" / row["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    dataset_hash = config_hash({"synthetic_dataset": row["workload"]})
    batch_hash = config_hash({"synthetic_batch_plan": row["workload"], "k": row["batch_condition"]["k"]})
    provenance = {"dataset_manifest_hash": dataset_hash, "batch_manifest_hash": batch_hash,
                  "fixture": "synthetic metadata; no model or real data"}
    _json(folder / "provenance.json", provenance)
    _json(folder / "resolved_config.json", row["resolved_config"])
    (folder / "final.pt").write_bytes(b"synthetic train-state placeholder; never load with torch\n")
    (folder / "final_eval.pt").write_bytes(b"synthetic eval-state placeholder; never load with torch\n")
    # Auxiliary best/test values deliberately differ and must never enter analysis.
    _json(folder / "best_validation_metrics.json", {"accuracy": 100.0, "token_nll": 0.001})
    _json(folder / "frozen_test.json", {"metrics": {"accuracy": 100.0, "token_nll": 0.001}})
    image = row["resolved_config"]["task"] == "image_classification"
    metrics = {"accuracy": primary, "cross_entropy": 0.25} if image else {"token_nll": primary, "bleu": 20.0}
    artifacts = {name: file_sha256(folder / name) for name in
                 ("final.pt", "final_eval.pt", "provenance.json", "resolved_config.json")}
    _, status = _status(study, row, "completed", dataset_manifest_hash=dataset_hash,
        batch_manifest_hash=batch_hash, provenance_hash=config_hash(provenance),
        production_total_updates=10000, position={"epoch": 2, "batch": 0, "update": 10000},
        warmup_updates=500, final_metrics=metrics, artifacts=artifacts, runtime_seconds=15.0,
        training_statistics={"training_step_seconds": 12.5, "processed_examples": 1000,
                             "processed_source_tokens": 5000, "processed_target_tokens": 4500,
                             "padded_batch_tokens": 7000})
    return folder, status


def _collect(study, *, plots=False, common_targets=None):
    return collect_results(study["manifest"], study["output"], study["destination"],
                           experiment_path=study["config"], plots=plots, common_targets=common_targets)


def _method(summary, workload, method):
    return next(s for s in summary["methods"] if s["workload"] == workload and s["method"] == method)


def _curves(study, workload, method):
    rows = json.loads((study["destination"] / "sensitivity.json").read_text())
    return {r["k"]: r for r in rows if r["workload"] == workload and r["method"] == method}


def test_k1_reference_drop_units_failure_denominators_and_runtime(study):
    image, text = "cifar10_wrn16_8", "iwslt14_lstm"
    for k, value in ((0.25, 89.5), (1, 90.0)):
        _complete(study, _row(study, image, "sgd_sf", k), value)
    _status(study, _row(study, image, "sgd_sf", 0.5), "numerical_failure", error="synthetic nonfinite")
    _status(study, _row(study, image, "sgd_sf", 2), "resource_failure", error="synthetic OOM")
    for k, value in ((0.25, 2.02), (0.5, 1.98), (1, 2.0), (2, 2.04)):
        _complete(study, _row(study, text, "adamw_sf", k), value)
    _status(study, _row(study, text, "adamw_sf", 4), "infrastructure_failure", error="synthetic IO error")
    summary = _collect(study, common_targets={image: 89.9, text: 2.01})
    assert summary["manifest"]["unique_runs"] == 30
    assert summary["unique_run_status_counts"] == {"completed": 6, "numerical_failure": 1,
        "resource_failure": 1, "infrastructure_failure": 1, "not_run": 21}
    image_summary = _method(summary, image, "sgd_sf")
    assert image_summary["candidate_count"] == 5
    assert image_summary["completed_count"] == 2
    assert image_summary["within_reference_tolerance_fraction"] == 2 / 5
    assert image_summary["numerical_failure_rate"] == 1 / 5
    assert image_summary["resource_failure_count"] == 1
    assert image_summary["not_run_count"] == 1
    image_curve = _curves(study, image, "sgd_sf")
    assert image_curve[0.25]["performance_drop"] == pytest.approx(0.5)
    assert image_curve[0.25]["drop_unit"] == "percentage_points"
    assert image_curve[1]["value"] == 90.0  # Auxiliary best/test=100 must be ignored.
    assert image_curve[1]["performance_drop"] == 0
    assert image_curve[1]["training_step_seconds"] == 12.5
    assert image_curve[1]["runtime_seconds"] == 15.0
    assert image_curve[1]["total_updates"] == 10000
    assert image_curve[0.25]["meets_common_target"] is False
    assert image_curve[1]["meets_common_target"] is True
    for k in (0.5, 2, 4):
        assert image_curve[k]["value"] is None
        assert image_curve[k]["performance_drop"] is None
        assert image_curve[k]["within_reference_tolerance"] is False
    text_summary, text_curve = _method(summary, text, "adamw_sf"), _curves(study, text, "adamw_sf")
    assert text_summary["candidate_count"] == 5
    assert text_summary["completed_count"] == 4
    assert text_summary["infrastructure_failure_count"] == 1
    assert text_summary["within_reference_tolerance_fraction"] == 3 / 5
    assert text_curve[0.25]["performance_drop"] == pytest.approx(1.0)
    assert text_curve[0.25]["within_reference_tolerance"] is True  # Inclusive +1% boundary.
    assert text_curve[0.5]["performance_drop"] == pytest.approx(-1.0)
    assert text_curve[0.5]["within_reference_tolerance"] is True
    assert text_curve[2]["performance_drop"] == pytest.approx(2.0)
    assert text_curve[2]["within_reference_tolerance"] is False
    assert text_curve[0.25]["drop_unit"] == "percent_relative_nll"
    assert text_curve[0.25]["meets_common_target"] is False
    assert text_curve[1]["meets_common_target"] is True
    with (study["destination"] / "absolute.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 30
    assert any(r["status"] == "not_run" and r["value"] == "" for r in table)
    assert any(r["batch_unit"] == "max_tokens" and r["target_epochs"] == "13.75" for r in table)


@pytest.mark.parametrize("reference_state", ["not_run", "infrastructure_failure"])
def test_missing_or_failed_k1_reference_keeps_unknown_degradation(study, reference_state):
    workload, method = "cifar10_wrn16_8", "sgd_cosine"
    if reference_state != "not_run":
        _status(study, _row(study, workload, method, 1), reference_state)
    _complete(study, _row(study, workload, method, 0.25), 90.0)
    _complete(study, _row(study, workload, method, 4), 92.0)
    summary = _collect(study)
    result = _method(summary, workload, method)
    assert result["reference_status"] == reference_state
    assert result["reference_k1_value"] is None
    assert result["within_reference_tolerance_fraction"] is None
    assert result["candidate_count"] == 5
    assert result["completed_count"] == 2
    assert result["best_on_search_boundary"] is True
    assert result["best_observed_value"] == 92.0
    for point in _curves(study, workload, method).values():
        assert point["performance_drop"] is None
        assert point["within_reference_tolerance"] is False


@pytest.mark.parametrize("tamper", ["artifact", "resolved", "provenance", "dataset_hash", "batch_hash", "partial", "nonfinite", "smoke_namespace"])
def test_completed_artifact_tampering_is_integrity_failure(study, tamper):
    workload, method = "cifar10_wrn16_8", "sgd_linear"
    row = _row(study, workload, method, 1)
    folder, status = _complete(study, row, 90.0)
    if tamper == "artifact":
        (folder / "final.pt").write_bytes(b"changed synthetic checkpoint")
    elif tamper == "resolved":
        value = json.loads((folder / "resolved_config.json").read_text())
        value["optimizer"]["lr"] *= 2
        _json(folder / "resolved_config.json", value)
        status["artifacts"]["resolved_config.json"] = file_sha256(folder / "resolved_config.json")
    elif tamper == "provenance":
        value = json.loads((folder / "provenance.json").read_text())
        value["fixture"] = "tampered metadata"
        _json(folder / "provenance.json", value)
        status["artifacts"]["provenance.json"] = file_sha256(folder / "provenance.json")
    elif tamper == "dataset_hash":
        status["dataset_manifest_hash"] = "changed-dataset-reference"
    elif tamper == "batch_hash":
        status["batch_manifest_hash"] = "changed-batch-reference"
    elif tamper == "partial":
        status["position"]["update"] -= 1
    elif tamper == "nonfinite":
        status["final_metrics"]["accuracy"] = float("nan")
    else:
        status["namespace"] = "smoke"
    _json(folder / "status.json", status)
    summary = _collect(study)
    assert summary["unique_run_status_counts"] == {"integrity_failure": 1, "not_run": 29}
    result = _method(summary, workload, method)
    assert result["integrity_failure_count"] == 1
    assert result["reference_status"] == "integrity_failure"
    assert result["within_reference_tolerance_fraction"] is None
    assert _curves(study, workload, method)[1]["value"] is None


def test_smoke_outputs_and_partial_runs_never_become_completed_results(study):
    workload, method = "iwslt14_lstm", "adamw_cosine"
    center = _row(study, workload, method, 1)
    _status(study, center, "smoke_complete", namespace="smoke", smoke_metrics={"token_nll": 0.01})
    for k, state in ((0.25, "running"), (0.5, "interrupted")):
        _status(study, _row(study, workload, method, k), state, final_metrics={"token_nll": 0.001})
    summary = _collect(study)
    result = _method(summary, workload, method)
    assert result["completed_count"] == 0
    assert result["candidate_count"] == 5
    assert result["reference_status"] == "not_run"
    assert result["status_counts"] == {"running": 1, "interrupted": 1, "not_run": 3}
    for point in _curves(study, workload, method).values():
        assert point["value"] is None
    assert "smoke_complete" not in summary["unique_run_status_counts"]


def test_synthetic_plot_artifacts_are_generated_for_both_workloads(study):
    for row in study["rows"]:
        if row["batch_condition"]["k"] == 1:
            image = row["resolved_config"]["task"] == "image_classification"
            _complete(study, row, 90.0 if image else 2.0)
    _collect(study, plots=True)
    for workload in ("cifar10_wrn16_8", "iwslt14_lstm"):
        for name in ("absolute", "degradation", "training_time", "runtime"):
            png = study["destination"] / f"{workload}_{name}.png"
            pdf = study["destination"] / f"{workload}_{name}.pdf"
            assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert pdf.read_bytes().startswith(b"%PDF")
            assert png.stat().st_size > 1000 and pdf.stat().st_size > 1000
