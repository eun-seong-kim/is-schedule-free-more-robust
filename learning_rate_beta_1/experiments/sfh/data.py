"""Explicit preparation and immutable sample/batch plans, separate from run lists.

No data access occurs at import. Call prepare only within a compute allocation.
Sample transforms own their RNG and do not consume dropout/model RNG.
"""
from __future__ import annotations

import contextlib
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(_json(parts).encode()).digest()[:8], "little")


def _spec(c):
    # OAT/method/schedule do not enter the data identity. Changing the budget or
    # batching does; T is a count of this complete fixed plan, never a guess.
    training = c["training"]
    keys = ("epochs", "batch_size", "max_tokens", "drop_last", "gradient_accumulation_steps")
    return {"version": 1, "workload": c["workload"], "seed": c["seed"],
            "dataset": c["dataset"], "augmentation": c.get("augmentation"),
            "normalization": c.get("normalization"),
            "training": {k: training[k] for k in keys if k in training},
            "batchnorm": c["evaluation"]["batchnorm"] if c["task"] == "image_classification" else None}


def _write(path, value):
    path = Path(path)
    path.write_text(_json(value) + "\n")


def _write_gzip(path, value):
    # mtime=0 ensures deterministic compressed bytes across preparation times.
    with open(path, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write((_json(value) + "\n").encode())


def _read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


@contextlib.contextmanager
def _numpy_seed(seed):
    import numpy as np
    state = np.random.get_state()
    try:
        np.random.seed(seed % (2 ** 32))
        yield
    finally:
        np.random.set_state(state)


def _artifact_map(root):
    # Include source files, BPE codes, exact sample IDs, processed corpora,
    # vocabulary, indexed datasets and batch plan. Exclude git internals only.
    return {str(p.relative_to(root)): file_hash(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.parts and p.name != "manifest.json"}


def verify(config, data_root):
    root = Path(data_root) / config["workload"]
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    saved_hash = manifest.pop("manifest_hash")
    if _hash(manifest) != saved_hash:
        raise ValueError("Dataset manifest was modified")
    manifest["manifest_hash"] = saved_hash
    if manifest["data_spec"] != _spec(config):
        raise ValueError("Prepared dataset/batching settings differ from current YAML")
    for relative, expected in manifest["artifacts"].items():
        p = root / relative
        if not p.is_file() or file_hash(p) != expected:
            raise ValueError(f"Dataset artifact checksum mismatch: {relative}")
    return manifest


def prepare(config, data_root):
    """Download/prepare once; atomic publish with verified immutable reuse.

    A failed preparation keeps its staging directory for inspection and is
    never advertised as complete. This function does not train or evaluate.
    """
    base = Path(data_root).resolve()
    base.mkdir(parents=True, exist_ok=True)
    destination = base / config["workload"]
    with open(base / (config["workload"] + ".prepare.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            return verify(config, base)
        stage = Path(tempfile.mkdtemp(prefix=config["workload"] + ".preparing-", dir=base))
        if config["task"] == "image_classification":
            details = _prepare_cifar(config, stage)
        elif config["task"] == "text_translation":
            details = _prepare_iwslt(config, stage)
        else:
            raise ValueError(config["task"])
        manifest = {"schema_version": 1, "data_spec": _spec(config), **details,
                    "artifacts": _artifact_map(stage)}
        manifest["manifest_hash"] = _hash(manifest)
        _write(stage / "manifest.json", manifest)
        os.rename(stage, destination)
        return verify(config, base)


def _prepare_cifar(c, root):
    import numpy as np
    from torchvision.datasets import CIFAR10
    train = CIFAR10(root=str(root / "raw"), train=True, download=True)
    test = CIFAR10(root=str(root / "raw"), train=False, download=True)
    targets = np.asarray(train.targets)
    labels = np.unique(targets)
    size = c["dataset"]["validation_size"]
    if size % len(labels):
        raise ValueError("Validation size must be class-balanced")
    rng = np.random.default_rng(c["seed"])
    train_ids, valid_ids = [], []
    for label in labels:
        ids = rng.permutation(np.flatnonzero(targets == label))
        valid_ids.extend(ids[:size // len(labels)].tolist())
        train_ids.extend(ids[size // len(labels):].tolist())
    train_ids, valid_ids = sorted(train_ids), sorted(valid_ids)
    if set(train_ids) & set(valid_ids) or len(train_ids) + len(valid_ids) != len(train):
        raise ValueError("Invalid CIFAR split")
    split = {"seed": c["seed"], "algorithm": "class-stratified numpy PCG64 initialized directly with seed; independent RNG",
             "train_ids": train_ids, "valid_ids": valid_ids,
             "official_test_ids": list(range(len(test))),
             "train_class_counts": {str(y): int((targets[train_ids] == y).sum()) for y in labels},
             "valid_class_counts": {str(y): int((targets[valid_ids] == y).sum()) for y in labels}}
    _write(root / "split_ids.json", split)
    epochs = []
    batch_size = c["training"]["batch_size"]
    for epoch in range(c["training"]["epochs"]):
        order = np.random.default_rng(_seed(c["seed"], "sampler", epoch)).permutation(train_ids).tolist()
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        if c["training"]["drop_last"] and len(batches[-1]) < batch_size:
            batches.pop()
        epochs.append(batches)
    bn = c["evaluation"]["batchnorm"]
    bn_count = bn["batches"] * bn["batch_size"]
    if bn_count > len(train_ids):
        raise ValueError("BN calibration requires distinct training sample IDs")
    bn_ids = np.random.default_rng(_seed(c["seed"], "batchnorm")).permutation(train_ids)[:bn_count].tolist()
    _write(root / "batchnorm_ids.json", [bn_ids[i:i + bn["batch_size"]]
                                         for i in range(0, bn_count, bn["batch_size"])])
    _write_gzip(root / "batches.json.gz", epochs)
    return {"counts": {"train": len(train_ids), "valid": len(valid_ids), "test": len(test)},
            "total_updates": sum(map(len, epochs)),
            "updates_per_epoch": list(map(len, epochs)), "batch_plan": "batches.json.gz",
            "split_checksum": file_hash(root / "split_ids.json"),
            "test_usage": "Downloaded and checksummed only; excluded from tuning and smoke"}


def _translation_task(c, root):
    from fairseq.tasks.translation import TranslationConfig, TranslationTask
    d = c["dataset"]
    cfg = TranslationConfig(data=str(root / "bin"), source_lang=d["source_lang"],
                            target_lang=d["target_lang"], dataset_impl="mmap",
                            left_pad_source=True, left_pad_target=False,
                            train_subset="train", required_seq_len_multiple=1,
                            max_source_positions=100000, max_target_positions=100000)
    return TranslationTask.setup_task(cfg)


def _translation_batches(c, dataset, epoch, shuffle):
    import numpy as np
    dataset.set_epoch(epoch + 1)
    with _numpy_seed(_seed(c["seed"], "iwslt-order", epoch)):
        indices = dataset.ordered_indices()
    batches = dataset.batch_by_size(indices, max_tokens=c["training"]["max_tokens"],
                                    max_sentences=None, required_batch_size_multiple=1)
    result = [np.asarray(ids).astype(int).tolist() for ids in batches]
    if shuffle:
        order = np.random.default_rng(_seed(c["seed"], "iwslt-batch-order", epoch)).permutation(len(result))
        result = [result[int(i)] for i in order]
    if sum(map(len, result)) != len(dataset) or len({i for b in result for i in b}) != len(dataset):
        raise ValueError("Translation plan lost or duplicated a sentence")
    return result


def _prepare_iwslt(c, root):
    import inspect
    from fairseq.models import lstm
    project = Path(__file__).resolve().parents[1]
    d = c["dataset"]
    subprocess.run(["bash", str(project / "scripts/prepare_iwslt14.sh"), str(root),
                    str(d["bpe_merges"]), d["source_lang"], d["target_lang"]], check=True)
    task = _translation_task(c, root)
    counts = {}
    for split in ("train", "valid", "test"):
        task.load_dataset(split)
        counts[split] = len(task.dataset(split))
        for lang in (d["source_lang"], d["target_lang"]):
            with open(root / "text" / f"{split}.{lang}") as stream:
                if sum(1 for _ in stream) != counts[split]:
                    raise ValueError("Binarization count mismatch")
    train = task.dataset("train")
    epochs = [_translation_batches(c, train, e, True) for e in range(c["training"]["epochs"])]
    _write_gzip(root / "batches.json.gz", epochs)
    for split in ("valid", "test"):
        _write_gzip(root / f"{split}_batches.json.gz", _translation_batches(c, task.dataset(split), 0, False))
    # IDs are line numbers in the cleaned pre-BPE corpus; every 23rd is held out.
    n = counts["train"] + counts["valid"]
    _write(root / "split_ids.json", {"index_base": 1, "cleaned_training_lines": n,
                                    "valid_ids": list(range(23, n + 1, 23)),
                                    "training_rule": "all other cleaned line IDs; never BPE-learn on valid/test"})
    locks = json.loads((project / "sources.lock.json").read_text())
    actual_lstm = file_hash(inspect.getsourcefile(lstm))
    if actual_lstm != locks["fairseq"]["lstm_source_sha256"]:
        raise ValueError("Installed Fairseq LSTM source differs from frozen source lock")
    return {"counts": counts,
            "vocabulary_sizes": {d["source_lang"]: len(task.source_dictionary),
                                 d["target_lang"]: len(task.target_dictionary)},
            "bpe_merges_requested": d["bpe_merges"],
            "bpe_merges_written": sum(1 for line in (root / "text/bpe.codes").read_text().splitlines()
                                      if line and not line.startswith("#")),
            "bpe_code_checksum": file_hash(root / "text/bpe.codes"),
            "total_updates": sum(map(len, epochs)), "updates_per_epoch": list(map(len, epochs)),
            "batch_plan": "batches.json.gz", "sources": locks,
            "actual_fairseq_lstm_sha256": actual_lstm,
            "test_usage": "Prepared and checksummed only; excluded from tuning and smoke"}


class _ImageSamples:
    def __init__(self, bundle, split, epoch=0, augment=False):
        self.bundle, self.split, self.epoch, self.augment = bundle, split, epoch, augment

    def __len__(self):
        return len(self.bundle.raw_test if self.split == "test" else self.bundle.raw_train)

    def __getitem__(self, sample_id):
        import numpy as np
        import torch
        import torch.nn.functional as F
        data = self.bundle.raw_test if self.split == "test" else self.bundle.raw_train
        image = torch.from_numpy(np.array(data.data[sample_id], copy=True)).permute(2, 0, 1).float() / 255.0
        c = self.bundle.config
        if self.augment:
            a = c["augmentation"]
            rng = np.random.default_rng(_seed(c["seed"], "augmentation", self.epoch, int(sample_id)))
            pad = a["padding"]
            image = F.pad(image.unsqueeze(0), [pad] * 4, mode=a["padding_mode"]).squeeze(0)
            crop = a["crop_size"]
            top = int(rng.integers(0, image.shape[-2] - crop + 1))
            left = int(rng.integers(0, image.shape[-1] - crop + 1))
            image = image[:, top:top + crop, left:left + crop]
            if rng.random() < a["horizontal_flip"]:
                image = image.flip(-1)
        norm = c["normalization"]
        image = (image - torch.tensor(norm["mean"])[:, None, None]) / torch.tensor(norm["std"])[:, None, None]
        return {"input": image, "target": int(data.targets[sample_id]), "ids": int(sample_id)}


def _image_collate(samples):
    from torch.utils.data._utils.collate import default_collate
    return default_collate(samples)


class DataBundle:
    """Immutable CPU data; fixed order loaders use a separate worker generator."""
    def __init__(self, config, data_root):
        self.config = config
        self.root = Path(data_root) / config["workload"]
        self.manifest = verify(config, data_root)
        self.dataset_manifest_hash = self.manifest["manifest_hash"]
        self.train_batches = _read_gzip(self.root / self.manifest["batch_plan"])
        self.total_updates = self.manifest["total_updates"]
        if sum(map(len, self.train_batches)) != self.total_updates:
            raise ValueError("T differs from complete epoch batch manifest")
        self.task = None
        if config["task"] == "image_classification":
            from torchvision.datasets import CIFAR10
            self.raw_train = CIFAR10(str(self.root / "raw"), train=True, download=False)
            self.raw_test = None  # official test is loaded only on explicit test evaluation
            self.splits = json.loads((self.root / "split_ids.json").read_text())
        else:
            self.task = _translation_task(config, self.root)
            self.task.load_dataset("train")
            self.task.load_dataset("valid")
            self.source_dictionary = self.task.source_dictionary
            self.target_dictionary = self.task.target_dictionary

    def _loader(self, dataset, batches, collate, purpose):
        import torch
        from torch.utils.data import DataLoader
        generator = torch.Generator().manual_seed(_seed(self.config["seed"], purpose) % (2 ** 63))
        return DataLoader(dataset, batch_sampler=batches, collate_fn=collate,
                          num_workers=self.config["runtime"]["num_workers"],
                          generator=generator, persistent_workers=False)

    def train_loader(self, epoch, start_batch=0):
        batches = self.train_batches[epoch][start_batch:]
        if self.config["task"] == "image_classification":
            return self._loader(_ImageSamples(self, "train", epoch, True), batches,
                                _image_collate, f"train-loader-{epoch}")
        data = self.task.dataset("train")
        return self._loader(data, batches, data.collater, f"train-loader-{epoch}")

    def train_batch(self, epoch, index):
        ids = self.train_batches[epoch][index]
        if self.config["task"] == "image_classification":
            data = _ImageSamples(self, "train", epoch, True)
            return _image_collate([data[i] for i in ids])
        data = self.task.dataset("train")
        return data.collater([data[i] for i in ids])

    def eval_batches(self, split="valid"):
        if split not in ("valid", "test"):
            raise ValueError(split)
        if self.config["task"] == "image_classification":
            if split == "test" and self.raw_test is None:
                from torchvision.datasets import CIFAR10
                self.raw_test = CIFAR10(str(self.root / "raw"), train=False, download=False)
            ids = self.splits["valid_ids" if split == "valid" else "official_test_ids"]
            size = self.config["training"]["batch_size"]
            batches = [ids[i:i + size] for i in range(0, len(ids), size)]
            return self._loader(_ImageSamples(self, split), batches, _image_collate, f"eval-{split}")
        if split not in self.task.datasets:
            self.task.load_dataset(split)
        data = self.task.dataset(split)
        return self._loader(data, _read_gzip(self.root / f"{split}_batches.json.gz"),
                            data.collater, f"eval-{split}")

    def bn_batches(self):
        if self.config["task"] != "image_classification":
            return iter(())
        batches = json.loads((self.root / "batchnorm_ids.json").read_text())
        return self._loader(_ImageSamples(self, "train", -1, True), batches,
                            _image_collate, "bn-calibration")


def load_bundle(config, data_root):
    return DataBundle(config, data_root)
