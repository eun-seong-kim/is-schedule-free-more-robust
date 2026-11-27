"""Synthetic IDs/lengths/byte-cache fixtures only; no real dataset/model access."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sfh import data


def config(batch=4, epochs=2.25):
    return {"workload": "cifar10_wrn16_8", "task": "image_classification", "seed": 42,
            "dataset": {"name": "synthetic_image", "validation_size": 2, "validation_split": "stratified"},
            "augmentation": {"crop_size": 32, "padding": 4, "padding_mode": "reflect", "horizontal_flip": 0.5},
            "normalization": {"mean": [0.5] * 3, "std": [0.5] * 3},
            "training": {"batch_size": batch, "target_epochs": epochs, "drop_last": False,
                "gradient_accumulation_steps": 1,
                "fractional_epoch_rule": "full_epochs_then_ceil_fraction_of_next_epoch_batches"},
            "evaluation": {"batchnorm": {"batches": 50, "batch_size": 128},
                "batch_plan_reference": {"batch_size": 6},
                "validation_interval": {"unit": "baseline_epoch_updates", "every_baseline_epochs": 1}},
            "runtime": {"num_workers": 0}}


@pytest.mark.parametrize("target,counts", [(2.0, [3, 5]), (2.25, [3, 5, 2]),
                                          (0.25, [1]), (1.5, [3, 3]), (1.0, [3])])
def test_fractional_epoch_uses_actual_next_epoch_count(target, counts):
    full = [[[i] for i in range(n)] for n in (3, 5, 7)]
    selected = data.select_epoch_prefix(full, target)
    assert list(map(len, selected)) == counts
    assert data.total_updates_from_plan(selected) == sum(counts)
    assert full == [[[i] for i in range(n)] for n in (3, 5, 7)]


def test_fractional_ceil_does_not_round_epochs_or_assume_constant_batches():
    full = [[[0]], [[1], [2], [3]], [[4], [5], [6], [7], [8]]]
    assert data.select_epoch_prefix(full, 1.01) == [[[0]], [[1]]]
    assert data.select_epoch_prefix(full, 2.5) == [[[0]], [[1], [2], [3]], [[4], [5], [6]]]
    with pytest.raises(ValueError):
        data.select_epoch_prefix(full[:1], 1.5)
    for value in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            data.select_epoch_prefix(full, value)


def test_validation_interval_counts_actual_baseline_batches():
    reference = [[[0]] * 3, [[1]] * 5, [[2]] * 2]
    assert data.validation_interval_from_reference(reference) == 3
    assert data.validation_interval_from_reference(reference, 2) == 8
    with pytest.raises(ValueError):
        data.validation_interval_from_reference(reference, 4)


def test_image_cross_batch_conditions_share_epoch_order():
    ids = list(range(21))
    small, hs = data._image_epoch_batches(config(4), ids, 3, 4)
    large, hl = data._image_epoch_batches(config(8), ids, 3, 8)
    assert [i for b in small for i in b] == [i for b in large for i in b]
    assert hs == hl
    assert len(small[-1]) == 1 and len(large[-1]) == 5
    other, ho = data._image_epoch_batches(config(4), ids, 4, 4)
    assert ho != hs and other != small


class FakeTranslationDataset:
    """Fairseq-equivalent token-bound packing for synthetic lengths."""
    src_sizes = np.asarray([3, 8, 4, 6, 2, 5, 7, 3], dtype=np.int64)
    tgt_sizes = np.asarray([4, 7, 6, 5, 3, 7, 5, 2], dtype=np.int64)

    def __len__(self):
        return len(self.src_sizes)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def ordered_indices(self):
        ids = np.random.permutation(len(self))
        return ids[np.argsort(np.maximum(self.src_sizes[ids], self.tgt_sizes[ids]), kind="stable")]

    def batch_by_size(self, indices, *, max_tokens, max_sentences, required_batch_size_multiple):
        assert max_sentences is None and required_batch_size_multiple == 1
        batches, current = [], []
        for i in list(map(int, indices)):
            proposed = current + [i]
            cost = data.translation_batch_metadata(proposed, self.src_sizes, self.tgt_sizes)["batching_padded_tokens"]
            if cost > max_tokens:
                assert current
                batches.append(current)
                current = [i]
            else:
                current = proposed
        if current:
            batches.append(current)
        return batches


def translation_config(bound):
    c = config()
    c["training"] = {"target_epochs": 2.25, "max_tokens": bound,
                      "gradient_accumulation_steps": 1,
                      "fractional_epoch_rule": "full_epochs_then_ceil_fraction_of_next_epoch_batches"}
    c["evaluation"]["batch_plan_reference"] = {"max_tokens": 16}
    return c


def test_translation_regroups_without_changing_cross_k_order_or_rng():
    state = np.random.get_state()
    outputs = [data._translation_epoch_batches(translation_config(n), FakeTranslationDataset(), 2)
               for n in (8, 16, 32)]
    assert len({h for _, _, h in outputs}) == 1
    assert len({tuple(i for b in batches for i in b) for batches, _, _ in outputs}) == 1
    assert outputs[1][0] == outputs[1][1]
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    for bound, (batches, _, _) in zip((8, 16, 32), outputs):
        for ids in batches:
            m = data.translation_batch_metadata(ids, FakeTranslationDataset.src_sizes, FakeTranslationDataset.tgt_sizes)
            assert m["batching_padded_tokens"] <= bound


def test_translation_metadata_distinguishes_actual_and_padded_tokens():
    m = data.translation_batch_metadata([0, 1], [3, 7], [5, 4])
    assert m == {"sentence_pairs": 2, "source_tokens": 10, "target_tokens": 9,
        "nonpadding_target_tokens": 9, "source_padded_tokens": 14, "target_padded_tokens": 10,
        "batching_padded_tokens": 14, "combined_padded_tokens": 24}


def synthetic_cache(tmp_path, c):
    cache = tmp_path / "old_cache"
    root = cache / c["workload"]
    root.mkdir(parents=True)
    data._write(root / "split_ids.json", {"train_ids": list(range(12)), "valid_ids": [12, 13],
                                          "official_test_ids": [0, 1, 2]})
    data._write(root / "batchnorm_ids.json", [[0] * 128] * 50)
    (root / "immutable.bin").write_bytes(b"SYNTHETIC BYTE CACHE - NOT CIFAR")
    data._write_gzip(root / "batches.json.gz", [[[0, 1, 2]]])
    spec = data._corpus_spec(c)
    spec["training"] = {"epochs": 300, "batch_size": 128}
    manifest = {"schema_version": 1, "data_spec": spec,
                "counts": {"train": 12, "valid": 2, "test": 3}, "artifacts": data._artifact_map(root)}
    manifest["manifest_hash"] = data._hash(manifest)
    data._write(root / "manifest.json", manifest)
    return cache


def snapshot_tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_prepare_reuses_synthetic_cache_readonly_and_separates_corpus_from_batch(tmp_path, monkeypatch):
    c = config()
    cache = synthetic_cache(tmp_path, c)
    before = snapshot_tree(cache)
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected download/model/dataset construction")
    monkeypatch.setattr(data, "_prepare_fallback_corpus", forbidden)
    monkeypatch.setattr(data, "_translation_task", forbidden)
    new = tmp_path / "new_data"
    a = data.prepare(c, new, cache_root=cache)
    b = data.prepare(config(8), new, cache_root=cache)
    assert a["corpus_manifest_hash"] == b["corpus_manifest_hash"]
    assert a["manifest_hash"] != b["manifest_hash"]
    assert a["selected_epoch_batch_counts"] == [3, 3, 1]
    assert b["selected_epoch_batch_counts"] == [2, 2, 1]
    assert a["total_updates"] == 7 and b["total_updates"] == 5
    assert a["epoch_sample_order_hashes"] == b["epoch_sample_order_hashes"]
    assert a["validation_interval_updates"] == b["validation_interval_updates"] == 2
    assert a["evaluation_batch_hashes"] == b["evaluation_batch_hashes"]
    assert before == snapshot_tree(cache)
    # A second method with the same actual data settings reuses the same plan.
    another = copy.deepcopy(c)
    another.update(method="sgd_sf", optimizer={"lr": 5.0})
    assert data.prepare(another, new, cache_root=cache)["manifest_hash"] == a["manifest_hash"]


def test_cache_checksum_failure_never_falls_back(tmp_path, monkeypatch):
    c = config()
    cache = synthetic_cache(tmp_path, c)
    (cache / c["workload"] / "immutable.bin").write_bytes(b"changed")
    def forbidden(*args, **kwargs):
        raise AssertionError("Corruption must not trigger download fallback")
    monkeypatch.setattr(data, "_prepare_fallback_corpus", forbidden)
    with pytest.raises(ValueError, match="artifact mismatch"):
        data.prepare(c, tmp_path / "new_data", cache_root=cache, allow_download=True)


def test_missing_cache_requires_explicit_opt_in(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Implicit download")
    monkeypatch.setattr(data, "_prepare_fallback_corpus", forbidden)
    with pytest.raises(FileNotFoundError, match="allow-download"):
        data.prepare(config(), tmp_path / "new_data", cache_root=tmp_path / "absent")


def test_cache_only_verify_makes_no_new_project_data(tmp_path):
    c = config()
    cache = synthetic_cache(tmp_path, c)
    new = tmp_path / "not_created"
    assert data.verify(c, new, cache_root=cache, require_plan=False)["plan_status"] == "not_prepared"
    assert not new.exists()


def test_prepared_batch_artifact_tampering_is_detected(tmp_path):
    c = config()
    cache = synthetic_cache(tmp_path, c)
    new = tmp_path / "new_data"
    manifest = data.prepare(c, new, cache_root=cache)
    root = data._plan_location(c, new, manifest["corpus_manifest_hash"])
    (root / "batches.json.gz").write_bytes(b"invalid plan")
    with pytest.raises(ValueError, match="Batch plan artifact mismatch"):
        data.verify(c, new)


def test_prepare_api_refuses_output_inside_source_cache(tmp_path):
    c = config()
    cache = synthetic_cache(tmp_path, c)
    before = snapshot_tree(cache)
    for output in (cache, cache / "new_plans"):
        with pytest.raises(ValueError, match="outside the read-only"):
            data.prepare(c, output, cache_root=cache)
    assert snapshot_tree(cache) == before
