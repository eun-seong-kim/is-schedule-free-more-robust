"""Portable configuration/data-math checks; torch/numpy/pytest not required.

This is a subset of verification, not a substitute for the allocation CPU suite.
"""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
import yaml
from sfh.config import ConfigError, canonical_json, config_hash, load_experiment
from sfh.data import (_corpus_spec, _hash, file_hash, select_epoch_prefix,
                      total_updates_from_plan, translation_batch_metadata,
                      validation_interval_from_reference, verify_cache)
from sfh.manifest import generate_rows, select_run, validate_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[1]


class PortableContracts(unittest.TestCase):
    def setUp(self):
        self.experiment = load_experiment(ROOT / "experiment.yaml")

    def test_center_retains_all_original_scientific_baselines(self):
        original = yaml.safe_load((ROOT / "provenance/source_baseline/experiment.yaml").read_text())
        rows = generate_rows(self.experiment)
        centers = [r for r in rows if r["batch_condition"]["k"] == 1]
        self.assertEqual(len(centers), 6)
        for row in centers:
            cfg = row["resolved_config"]
            baseline = original["workloads"][row["workload"]]
            for field in ("dataset", "model", "loss"):
                self.assertEqual(cfg[field], baseline[field])
            for field in ("augmentation", "normalization"):
                self.assertEqual(cfg.get(field), baseline.get(field))
            self.assertEqual(cfg["training"]["target_epochs"], baseline["training"]["epochs"])
            for field, value in baseline["training"].items():
                if field != "epochs":
                    self.assertEqual(cfg["training"][field], value)
            self.assertEqual(cfg["runtime"], original["runtime"])
            self.assertEqual(cfg["optimizer"]["lr"], baseline["methods"][row["method"]]["lr"])
            for field, value in baseline["optimizer"].items():
                self.assertEqual(cfg["optimizer"][field], value)
            for field in ("warmup_fraction", "warmup_updates"):
                self.assertEqual(cfg["schedule"].get(field), baseline["methods"][row["method"]].get(field))

    def test_all_thirty_joint_conditions_and_identity(self):
        rows = generate_rows(self.experiment)
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({r["config_hash"] for r in rows}), 30)
        self.assertEqual(len({r["run_id"] for r in rows}), 30)
        self.assertEqual([r["index"] for r in rows], list(range(30)))
        for row in rows:
            cfg, condition = row["resolved_config"], row["batch_condition"]
            self.assertEqual(config_hash(cfg), row["config_hash"])
            self.assertEqual(cfg["optimizer"]["lr"], condition["baseline_lr"] * math.sqrt(condition["k"]))
            self.assertEqual(cfg["training"]["target_epochs"], condition["baseline_epochs"] * condition["k"])
            self.assertEqual(cfg["training"][condition["batch_field"]], condition["baseline_batch"] * condition["k"])
        changed = copy.deepcopy(self.experiment)
        changed["batch_scaling"]["multipliers"] = [.5, 1, 2]
        self.assertEqual(len(generate_rows(changed)), 18)

    def test_atomic_manifest_roundtrip_and_stale_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, manifest = Path(tmp) / "experiment.yaml", Path(tmp) / "runs.jsonl"
            config.write_text(yaml.safe_dump(self.experiment, sort_keys=False))
            write_manifest(config, manifest)
            initial = manifest.read_bytes()
            write_manifest(config, manifest)
            self.assertEqual(manifest.read_bytes(), initial)
            self.assertEqual(validate_manifest(config, manifest)["unique_runs"], 30)
            for row in generate_rows(self.experiment):
                self.assertEqual(select_run(config, manifest, index=row["index"]),
                                 select_run(config, manifest, run_id=row["run_id"]))
            changed = copy.deepcopy(self.experiment)
            changed["workloads"]["iwslt14_lstm"]["methods"]["adamw_sf"]["lr"] *= 2
            config.write_text(yaml.safe_dump(changed, sort_keys=False))
            with self.assertRaises(ConfigError):
                select_run(config, manifest, index=0)

    def test_fractional_epoch_uses_actual_next_epoch_and_decimal_ceil(self):
        plan = [[0] * 7, [0] * 13, [0] * 3]
        chosen = select_epoch_prefix(plan, 2.5)
        self.assertEqual([len(epoch) for epoch in chosen], [7, 13, 2])
        self.assertEqual(total_updates_from_plan(chosen), 22)
        self.assertEqual([len(x) for x in select_epoch_prefix([[0] * 10] * 2, 1.1)], [10, 1])
        self.assertEqual(select_epoch_prefix(plan, 2), plan[:2])
        with self.assertRaises(ValueError):
            select_epoch_prefix(plan[:1], 1.25)

    def test_cifar_fixture_does_not_assume_equal_update_counts(self):
        expected = [105525, 105600, 105600, 105600, 105600]
        for k, total in zip([.25, .5, 1, 2, 4], expected):
            # Count-only fixture: no real IDs, images, model, or data preparation.
            batches_per_epoch = math.ceil(45000 / (128 * k))
            plan = [[None] * batches_per_epoch] * int(300 * k)
            self.assertEqual(total_updates_from_plan(plan), total)

    def test_validation_interval_counts_reference_epochs(self):
        self.assertEqual(validation_interval_from_reference([[0] * 3, [0] * 7], 2), 10)
        with self.assertRaises(ValueError):
            validation_interval_from_reference([[]], 1)

    def test_translation_token_units_distinguish_padding(self):
        value = translation_batch_metadata([0, 1], [5, 2], [3, 4])
        self.assertEqual(value["sentence_pairs"], 2)
        self.assertEqual(value["source_tokens"], 7)
        self.assertEqual(value["nonpadding_target_tokens"], 7)
        self.assertEqual(value["batching_padded_tokens"], 10)
        self.assertEqual(value["combined_padded_tokens"], 18)

    def test_cache_check_is_read_only_and_rejects_corruption(self):
        cfg = generate_rows(self.experiment)[0]["resolved_config"]
        cfg["dataset"] = {"name": "synthetic_image"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / cfg["workload"]
            root.mkdir()
            (root / "payload").write_bytes(b"synthetic cache fixture")
            spec = _corpus_spec(cfg)
            manifest = {"data_spec": spec, "counts": {"train": 2, "valid": 1, "test": 0},
                        "artifacts": {"payload": file_hash(root / "payload")}}
            manifest["manifest_hash"] = _hash(manifest)
            (root / "manifest.json").write_text(canonical_json(manifest))
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            first = verify_cache(cfg, tmp)
            self.assertEqual(first, verify_cache(cfg, tmp))
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
            (root / "payload").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                verify_cache(cfg, tmp)


if __name__ == "__main__":
    unittest.main()
