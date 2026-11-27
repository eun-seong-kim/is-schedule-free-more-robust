"""Pure configuration fixtures: never construct models or touch real datasets."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from sfh.config import ConfigError, config_hash, load_experiment, resolve_config, validate_experiment
from sfh.manifest import generate_rows, read_manifest, select_run, validate_manifest, write_manifest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def experiment():
    return load_experiment(ROOT / "experiment.yaml")


def test_current_study_has_two_workloads_and_thirty_unique_conditions(experiment):
    rows = generate_rows(experiment)
    assert set(experiment["workloads"]) == {"cifar10_wrn16_8", "iwslt14_lstm"}
    assert len(rows) == 30
    assert Counter(r["workload"] for r in rows) == {"cifar10_wrn16_8": 15, "iwslt14_lstm": 15}
    assert set(Counter((r["workload"], r["method"]) for r in rows).values()) == {5}
    for field in ("index", "run_id", "config_hash"):
        assert len({r[field] for r in rows}) == len(rows)
    assert [r["index"] for r in rows] == list(range(len(rows)))
    centers = [r for r in rows if r["batch_condition"]["k"] == 1]
    assert len(centers) == 6
    assert len({(r["workload"], r["method"]) for r in centers}) == 6
    assert not any("sweep_memberships" in r for r in rows)


def test_generator_count_follows_yaml_not_a_hardcoded_thirty(experiment):
    experiment["batch_scaling"]["multipliers"] = [0.5, 1.0, 2.0]
    assert len(generate_rows(experiment)) == 18


def test_joint_scaling_applies_sqrt_once_and_keeps_other_hyperparameters(experiment):
    before = deepcopy(experiment)
    for row in generate_rows(experiment):
        cfg, condition = row["resolved_config"], row["batch_condition"]
        workload = experiment["workloads"][row["workload"]]
        base = workload["methods"][row["method"]]
        k, batch_field = condition["k"], condition["batch_field"]
        assert cfg["training"][batch_field] == workload["training"][batch_field] * k
        assert cfg["training"]["target_epochs"] == workload["training"]["epochs"] * k
        assert cfg["optimizer"]["lr"] == base["lr"] * math.sqrt(k)
        for key, value in workload["optimizer"].items():
            assert cfg["optimizer"][key] == value
        assert cfg["training"]["gradient_accumulation_steps"] == 1
        assert cfg["training"]["fractional_epoch_rule"] == "full_epochs_then_ceil_fraction_of_next_epoch_batches"
        assert "epochs" not in cfg["training"]
        assert "total_updates" not in cfg["training"]
        assert "warmup_updates" not in cfg["schedule"] or cfg["schedule"]["warmup_updates"] == 4000
        assert "batch_condition" not in cfg
        assert cfg == resolve_config(experiment, row["workload"], row["method"], k=k)
    assert experiment == before


def test_fractional_targets_are_preserved_and_evaluation_reference_is_baseline(experiment):
    rows = generate_rows(experiment)
    for workload, batches, epochs in (("cifar10_wrn16_8", [32, 64, 128, 256, 512], [75, 150, 300, 600, 1200]),
                                     ("iwslt14_lstm", [1024, 2048, 4096, 8192, 16384], [13.75, 27.5, 55, 110, 220])):
        method = next(iter(experiment["workloads"][workload]["methods"]))
        points = [r for r in rows if r["workload"] == workload and r["method"] == method]
        field = "batch_size" if workload.startswith("cifar") else "max_tokens"
        assert [r["resolved_config"]["training"][field] for r in points] == batches
        assert [r["resolved_config"]["training"]["target_epochs"] for r in points] == epochs
        for row in points:
            cfg = row["resolved_config"]
            assert cfg["evaluation"]["batch_plan_reference"][field] == experiment["workloads"][workload]["training"][field]
            assert cfg["evaluation"]["validation_interval"] == {"unit": "baseline_epoch_updates", "every_baseline_epochs": 1}
            assert cfg["evaluation"]["batchnorm"] == {"batches": 50, "batch_size": 128}


def test_paths_and_display_metadata_are_outside_scientific_identity(experiment):
    rows = generate_rows(experiment)
    other = deepcopy(experiment)
    other["paths"]["data"], other["paths"]["output"], other["paths"]["cache"] = "new-data", "new-output", "source-cache"
    assert [r["config_hash"] for r in rows] == [r["config_hash"] for r in generate_rows(other)]
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in generate_rows(other)]
    copied = deepcopy(rows[0])
    copied["index"] = 999
    copied["batch_condition"]["baseline_lr"] = "display-only edited"
    assert config_hash(copied["resolved_config"]) == rows[0]["config_hash"]
    copied["resolved_config"]["optimizer"]["lr"] *= 2
    assert config_hash(copied["resolved_config"]) != rows[0]["config_hash"]


def test_manifest_roundtrip_selection_and_readable_index(tmp_path, experiment):
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(experiment, sort_keys=False))
    manifest = tmp_path / "manifests" / "runs.jsonl"
    summary = write_manifest(config, manifest)
    original = manifest.read_bytes()
    assert summary["unique_runs"] == 30
    assert summary["centers"] == 6
    assert summary["data_accessed"] is False
    assert "UNRESOLVED" in summary["total_updates"]
    assert validate_manifest(config, manifest) == summary
    assert write_manifest(config, manifest) == summary
    assert manifest.read_bytes() == original
    rows = read_manifest(manifest)
    for row in rows:
        assert select_run(config, manifest, index=row["index"]) == row
        assert select_run(config, manifest, run_id=row["run_id"]) == row
    index_text = (manifest.parent / "run_index.txt").read_text()
    assert "13.75" in index_text and "27.5" in index_text
    assert all(row["run_id"] in index_text for row in rows)
    with pytest.raises(ConfigError):
        select_run(config, manifest, index=-1)
    with pytest.raises(ConfigError):
        select_run(config, manifest, index=0, run_id=rows[0]["run_id"])


def test_stale_yaml_and_tampered_config_are_rejected(tmp_path, experiment):
    config, manifest = tmp_path / "experiment.yaml", tmp_path / "runs.jsonl"
    config.write_text(yaml.safe_dump(experiment, sort_keys=False))
    write_manifest(config, manifest)
    stale = deepcopy(experiment)
    stale["workloads"]["cifar10_wrn16_8"]["methods"]["sgd_sf"]["lr"] *= 2
    config.write_text(yaml.safe_dump(stale, sort_keys=False))
    with pytest.raises(ConfigError, match="differs"):
        validate_manifest(config, manifest)
    config.write_text(yaml.safe_dump(experiment, sort_keys=False))
    rows = read_manifest(manifest)
    rows[0]["resolved_config"]["optimizer"]["lr"] *= 2
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ConfigError, match="hash"):
        validate_manifest(config, manifest)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), True])
def test_invalid_batch_multipliers_rejected(experiment, bad):
    experiment["batch_scaling"]["multipliers"] = [bad, 1.0]
    with pytest.raises(ConfigError):
        validate_experiment(experiment)


def test_unknown_fields_duplicate_yaml_keys_and_nonintegral_batch_rejected(experiment, tmp_path):
    extra = deepcopy(experiment)
    extra["sweep"] = {"strategy": "one_factor_at_a_time"}
    with pytest.raises(ConfigError, match="unknown"):
        validate_experiment(extra)
    extra = deepcopy(experiment)
    extra["runtime"]["amp"] = True
    with pytest.raises(ConfigError, match="unknown"):
        validate_experiment(extra)
    extra = deepcopy(experiment)
    extra["batch_scaling"]["multipliers"] = [0.3, 1.0]
    with pytest.raises(ConfigError, match="integer"):
        validate_experiment(extra)
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("seed: 42\nseed: 17\n")
    with pytest.raises(ConfigError, match="duplicate YAML"):
        load_experiment(duplicate)


def test_config_and_manifest_cli_are_isolated_from_heavy_modules(tmp_path):
    # Fresh subprocess makes this check independent of other synthetic tests that
    # intentionally import torch. Forbidden imports fail before any side effects.
    manifest = tmp_path / "runs.jsonl"
    script = """
import importlib.abc
import sys
class ForbidHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = ('torch', 'fairseq', 'schedulefree', 'numpy', 'sfh.data', 'sfh.train', 'sfh.models', 'sfh.optim', 'sfh.evaluation', 'sfh.checkpoint')
        if any(fullname == name or fullname.startswith(name + '.') for name in forbidden):
            raise AssertionError('configuration command imported ' + fullname)
        return None
sys.meta_path.insert(0, ForbidHeavy())
from sfh.cli import main
common = ['--config', sys.argv[1], '--manifest', sys.argv[2]]
main(common + ['config', 'validate'])
main(common + ['manifest', 'generate'])
main(common + ['manifest', 'check'])
main(common + ['centers'])
"""
    result = subprocess.run([sys.executable, "-c", script, str(ROOT / "experiment.yaml"), str(manifest)],
                            cwd=ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"unique_runs": 30' in result.stdout
    assert manifest.is_file()
