"""Synthetic checkpoint integrity and terminal-state contracts, with no real dataset access."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from sfh import checkpoint
from sfh.config import config_hash, load_experiment, resolve_config
from sfh.manifest import generate_rows
from sfh.optim import build_optimizer
from sfh.evaluation import evaluation_copy
from sfh.provenance import file_sha256
from sfh.train import digest, verify_completion

ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path, method="sgd_sf"):
    workload = "cifar10_wrn16_8" if method.startswith("sgd") else "iwslt14_lstm"
    config = resolve_config(load_experiment(ROOT / "experiment.yaml"), workload, method, k=.25)
    model = torch.nn.Linear(2, 1)
    optimizer, schedule = build_optimizer(model, config, 21)
    hashes = {"config_hash": config_hash(config), "dataset_manifest_hash": "fixture-corpus",
              "batch_manifest_hash": "fixture-selected-plan", "provenance_hash": "fixture-source"}
    context = {"run_id": "fixture", "namespace": "production", "smoke_prefix_updates": None,
               "output_directory": str(tmp_path.resolve())}
    position = {"epoch": 0, "batch": 0, "update": 0,
                "fractional_epoch_state": {"full_epochs": 0, "next_epoch_fraction": .25, "selected_prefix_batches": 3}}
    return config, model, optimizer, schedule, hashes, context, position


def _save(path, fixture, **extra):
    config, model, optimizer, schedule, hashes, context, position = fixture
    checkpoint.save_checkpoint(path, model, optimizer, schedule, position=position,
                               resolved_config=config, execution_context=context, **hashes, **extra)


def _load(path, fixture, **overrides):
    _, model, optimizer, schedule, hashes, context, _ = fixture
    return checkpoint.load_checkpoint(path, model, optimizer, schedule,
                                      execution_context=context, **{**hashes, **overrides})


def test_fractional_cursor_and_training_counters_survive_checkpoint(tmp_path):
    fixture = _fixture(tmp_path)
    statistics = {"training_step_seconds": 1.25, "processed_examples": 7,
                  "processed_source_tokens": 31, "processed_target_tokens": 35,
                  "padded_batch_tokens": 48}
    path = tmp_path / "resume.pt"
    _save(path, fixture, training_statistics=statistics, runtime_seconds=2.75,
          audit_logs={"updates.jsonl": 0, "validation.jsonl": 0})
    restored = _load(path, fixture)
    assert restored["position"] == fixture[-1]
    assert restored["training_statistics"] == statistics
    assert restored["runtime_seconds"] == 2.75
    assert restored["audit_logs"] == {"updates.jsonl": 0, "validation.jsonl": 0}
    assert restored["batch_manifest_hash"] != restored["dataset_manifest_hash"]
    assert restored["parameter_location"] == "y"


@pytest.mark.parametrize("field", ["config_hash", "dataset_manifest_hash", "batch_manifest_hash", "provenance_hash"])
def test_stale_identity_rejected_before_model_mutation(tmp_path, field):
    fixture = _fixture(tmp_path)
    path = tmp_path / "resume.pt"
    _save(path, fixture)
    model = fixture[1]
    for parameter in model.parameters():
        with torch.no_grad():
            parameter.add_(7)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match="mismatch"):
        _load(path, fixture, **{field: "stale"})
    for key in before:
        assert torch.equal(before[key], model.state_dict()[key])


def test_smoke_checkpoint_cannot_enter_production(tmp_path):
    fixture = _fixture(tmp_path)
    path = tmp_path / "smoke.pt"
    smoke_context = {**fixture[5], "namespace": "smoke", "smoke_prefix_updates": 3}
    _save(path, (*fixture[:5], smoke_context, fixture[6]))
    with pytest.raises(RuntimeError, match="namespace"):
        _load(path, fixture)


def test_resolved_configuration_tampering_and_wrong_cursor_are_rejected(tmp_path):
    fixture = _fixture(tmp_path)
    path = tmp_path / "resume.pt"
    _save(path, fixture)
    payload = torch.load(path, weights_only=False)
    payload["resolved_config"]["optimizer"]["lr"] *= 2
    checkpoint.atomic_torch_save(payload, path)
    with pytest.raises(RuntimeError, match="resolved configuration"):
        _load(path, fixture)
    invalid_position = {**fixture[-1], "update": 1}
    with pytest.raises(RuntimeError, match="scheduler update"):
        _save(tmp_path / "bad.pt", (*fixture[:-1], invalid_position))
    assert not (tmp_path / "bad.pt").exists()


def test_x_location_and_other_study_formats_cannot_resume(tmp_path):
    fixture = _fixture(tmp_path)
    path = tmp_path / "resume.pt"
    _save(path, fixture)
    payload = torch.load(path, weights_only=False)
    payload["parameter_location"] = "x"
    checkpoint.atomic_torch_save(payload, path)
    with pytest.raises(RuntimeError, match="parameter location"):
        _load(path, fixture)
    payload["format_version"] = 1
    checkpoint.atomic_torch_save(payload, path)
    with pytest.raises(RuntimeError, match="format"):
        _load(path, fixture)


def test_atomic_checkpoint_failure_retains_old_committed_file(tmp_path, monkeypatch):
    path = tmp_path / "resume.pt"
    checkpoint.atomic_torch_save({"committed": 1}, path)
    original = path.read_bytes()
    def broken_save(value, stream):
        stream.write(b"partial uncommitted bytes")
        raise OSError("synthetic disk write failure")
    monkeypatch.setattr(checkpoint.torch, "save", broken_save)
    with pytest.raises(OSError, match="synthetic"):
        checkpoint.atomic_torch_save({"committed": 2}, path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob("resume.pt.*.tmp")) == []
    assert torch.load(path, weights_only=False) == {"committed": 1}


def _completed_artifacts(folder):
    row = generate_rows(load_experiment(ROOT / "experiment.yaml"))[0]
    config = row["resolved_config"]
    model = torch.nn.Linear(2, 1)
    optimizer, schedule = build_optimizer(model, config, 2)
    for update in (1, 2):
        schedule.before_update(update)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    provenance = {"fixture": "synthetic-source-and-environment"}
    source_hash = digest(provenance)
    dataset_hash, batch_hash = "fixture-corpus", "fixture-plan"
    position = {"epoch": 1, "batch": 0, "update": 2}
    checkpoint.save_checkpoint(folder / "final.pt", model, optimizer, schedule,
        position=position, config_hash=row["config_hash"], resolved_config=config,
        dataset_manifest_hash=dataset_hash, batch_manifest_hash=batch_hash, provenance_hash=source_hash)
    with evaluation_copy(model, optimizer) as (evaluated, _):
        checkpoint.atomic_torch_save({"model": evaluated.state_dict(), "parameter_location": "x"}, folder / "final_eval.pt")
    checkpoint.atomic_json(config, folder / "resolved_config.json")
    checkpoint.atomic_json(provenance, folder / "provenance.json")
    artifacts = {name: file_sha256(folder / name) for name in
                 ("final.pt", "final_eval.pt", "resolved_config.json", "provenance.json")}
    status = {"status": "completed", "namespace": "production", "run_id": row["run_id"],
              "production_total_updates": 2, "position": position,
              "config_hash": row["config_hash"], "dataset_manifest_hash": dataset_hash,
              "batch_manifest_hash": batch_hash, "provenance_hash": source_hash,
              "final_metrics": {"accuracy": 50.0, "cross_entropy": .7}, "artifacts": artifacts}
    checkpoint.atomic_json(status, folder / "status.json")
    return row, dataset_hash, source_hash, batch_hash, status


def test_only_verified_full_production_artifacts_are_reused(tmp_path):
    row, dataset_hash, source_hash, batch_hash, status = _completed_artifacts(tmp_path)
    assert verify_completion(tmp_path, row, dataset_hash, source_hash, 2, batch_hash)
    for terminal in ("running", "interrupted", "smoke_complete", "numerical_failure", "resource_failure", "infrastructure_failure"):
        checkpoint.atomic_json({**status, "status": terminal}, tmp_path / "status.json")
        assert not verify_completion(tmp_path, row, dataset_hash, source_hash, 2, batch_hash)
    checkpoint.atomic_json({**status, "position": {**status["position"], "update": 1}}, tmp_path / "status.json")
    with pytest.raises(RuntimeError, match="budget"):
        verify_completion(tmp_path, row, dataset_hash, source_hash, 2, batch_hash)
    checkpoint.atomic_json(status, tmp_path / "status.json")
    with pytest.raises(RuntimeError, match="provenance"):
        verify_completion(tmp_path, row, dataset_hash, source_hash, 2, "different-batch-plan")
    (tmp_path / "final.pt").write_bytes(b"corrupted final file")
    with pytest.raises(RuntimeError, match="artifact invalid"):
        verify_completion(tmp_path, row, dataset_hash, source_hash, 2, batch_hash)
