"""Read-only corpus reuse and independently identified batch-size plans.

Import/config commands do not import torch/Fairseq or touch data. Real-data
preparation is explicit. Existing corpora, split IDs, BPE and vocabularies are
read-only inputs; all newly generated plans live in the new project namespace.
"""
from __future__ import annotations
import contextlib
from decimal import Decimal, ROUND_CEILING
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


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


def _write(path, value):
    Path(path).write_text(_json(value) + "\n")


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(_json(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_gzip(path, value):
    with open(path, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write((_json(value) + "\n").encode())


def _read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def select_epoch_prefix(epoch_batches, target_epochs):
    """Select q full epochs plus ceil(f*N) batches of the next actual epoch.

    This pure helper consumes already fixed complete epoch plans. It never
    infers an epoch's size from another epoch, or changes the requested budget.
    """
    value = float(target_epochs)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("target_epochs must be finite and positive")
    q = math.floor(value)
    fraction = Decimal(str(target_epochs)) - q
    needed = q + int(fraction > 0)
    if len(epoch_batches) < needed:
        raise ValueError("Insufficient complete epoch plans for fractional budget")
    selected = [list(epoch) for epoch in epoch_batches[:q]]
    if fraction:
        actual_next = epoch_batches[q]
        if not actual_next:
            raise ValueError("Fractional epoch has no batches")
        count = int((fraction * len(actual_next)).to_integral_value(rounding=ROUND_CEILING))
        selected.append(list(actual_next[:count]))
    return selected


def total_updates_from_plan(epoch_batches):
    return sum(len(epoch) for epoch in epoch_batches)


def validation_interval_from_reference(reference_epoch_batches, every_baseline_epochs=1):
    n = int(every_baseline_epochs)
    if n < 1 or n != every_baseline_epochs or len(reference_epoch_batches) < n:
        raise ValueError("Invalid reference interval or insufficient baseline plans")
    value = total_updates_from_plan(reference_epoch_batches[:n])
    if value < 1:
        raise ValueError("Empty baseline update interval")
    return value


def translation_batch_metadata(ids, source_sizes, target_sizes):
    """Exact BPE/EOS lengths; Fairseq max_tokens is a padded-side bound."""
    source = [int(source_sizes[i]) for i in ids]
    target = [int(target_sizes[i]) for i in ids]
    pairs = len(ids)
    if not pairs:
        raise ValueError("Empty batch")
    src_padded, tgt_padded = pairs * max(source), pairs * max(target)
    return {"sentence_pairs": pairs, "source_tokens": sum(source),
            "target_tokens": sum(target), "nonpadding_target_tokens": sum(target),
            "source_padded_tokens": src_padded, "target_padded_tokens": tgt_padded,
            "batching_padded_tokens": pairs * max(max(source), max(target)),
            "combined_padded_tokens": src_padded + tgt_padded}


@contextlib.contextmanager
def _numpy_seed(seed):
    import numpy as np
    state = np.random.get_state()
    try:
        np.random.seed(seed % (2 ** 32))
        yield
    finally:
        np.random.set_state(state)


def _corpus_spec(c):
    result = {"version": 2, "workload": c["workload"], "seed": c["seed"],
              "dataset": c["dataset"], "augmentation": c.get("augmentation"),
              "normalization": c.get("normalization")}
    if c["task"] == "image_classification":
        result["batchnorm"] = c["evaluation"]["batchnorm"]
    return result


def _validate_source_corpus_metadata(config, source, manifest):
    """Validate split/BN/BPE invariants without decoding or evaluating samples."""
    if config["dataset"]["name"] == "cifar10":
        split = json.loads((source / "split_ids.json").read_text())
        tr, va, test = split["train_ids"], split["valid_ids"], split["official_test_ids"]
        counts = manifest["counts"]
        if len(tr) != counts["train"] or len(va) != counts["valid"] or len(test) != counts["test"]:
            raise ValueError("Source CIFAR split counts differ from metadata")
        if len(va) != config["dataset"]["validation_size"] or sorted(tr + va) != list(range(50000)):
            raise ValueError("Source CIFAR IDs are not a complete disjoint training holdout")
        if sorted(test) != list(range(10000)):
            raise ValueError("Source official CIFAR test IDs changed")
        for key, total in (("train_class_counts", len(tr)), ("valid_class_counts", len(va))):
            classes = split[key]
            if set(classes) != set(map(str, range(10))) or any(n != total // 10 for n in classes.values()):
                raise ValueError("Source CIFAR holdout is not class balanced")
        bn = json.loads((source / "batchnorm_ids.json").read_text())
        policy = config["evaluation"]["batchnorm"]
        ids = [i for batch in bn for i in batch]
        if (len(bn) != policy["batches"] or any(len(batch) != policy["batch_size"] for batch in bn)
                or len(ids) != len(set(ids)) or not set(ids).issubset(set(tr))):
            raise ValueError("Source BN list must contain distinct training-only samples at fixed batch size")
    elif config["dataset"]["name"] == "iwslt14":
        split = json.loads((source / "split_ids.json").read_text())
        counts = manifest["counts"]
        n = counts["train"] + counts["valid"]
        expected = list(range(23, n + 1, 23))
        if split["valid_ids"] != expected or len(expected) != counts["valid"]:
            raise ValueError("Source IWSLT validation IDs differ from every-23rd cleaned-line policy")
        if file_hash(source / "text/bpe.codes") != manifest["bpe_code_checksum"]:
            raise ValueError("Source BPE code checksum differs from metadata")
        for lang in (config["dataset"]["source_lang"], config["dataset"]["target_lang"]):
            if not (source / "bin" / f"dict.{lang}.txt").is_file():
                raise ValueError("Source IWSLT vocabulary missing")


def _verify_source_manifest(config, source):
    source = Path(source).resolve()
    path = source / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared source cache missing: {path}; automatic download is disabled")
    manifest = json.loads(path.read_text())
    recorded = manifest.get("manifest_hash")
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if recorded != _hash(unsigned):
        raise ValueError("Source cache manifest hash mismatch")
    spec = manifest["data_spec"]
    expected = _corpus_spec(config)
    for key in ("workload", "seed", "dataset", "augmentation", "normalization"):
        if spec.get(key) != expected.get(key):
            raise ValueError(f"Source corpus {key} differs from requested study")
    if config["task"] == "image_classification" and spec.get("batchnorm") != expected["batchnorm"]:
        raise ValueError("Source BN calibration sample policy differs")
    for relative, checksum in manifest["artifacts"].items():
        p = source / relative
        if not p.is_file() or file_hash(p) != checksum:
            raise ValueError(f"Source cache artifact mismatch: {p}")
    _validate_source_corpus_metadata(config, source, manifest)
    # Corpus identity excludes every legacy batch plan and every training
    # budget. Source-manifest integrity is recorded separately for auditing.
    artifacts = {name: checksum for name, checksum in manifest["artifacts"].items()
                 if not name.endswith("batches.json.gz") and not name.startswith("tools/")}
    metadata = {key: manifest[key] for key in ("counts", "vocabulary_sizes", "bpe_merges_requested",
                 "bpe_merges_written", "bpe_code_checksum", "split_checksum", "sources",
                 "actual_fairseq_lstm_sha256") if key in manifest}
    identity = {"data_spec": expected, "artifacts": artifacts, "metadata": metadata}
    return {"schema_version": 2, "source_root": str(source),
            "source_manifest_hash": recorded, "source_manifest_sha256": file_hash(path),
            "corpus_hash": _hash(identity), "corpus_identity": identity}


def verify_cache(config, cache_root):
    """Read-only byte checksum validation, with no dataset/model construction."""
    return _verify_source_manifest(config, Path(cache_root) / config["workload"])


def _verify_corpus_reference(config, path):
    saved = json.loads(Path(path).read_text())
    actual = _verify_source_manifest(config, saved["source_root"])
    if actual != saved:
        raise ValueError("Read-only corpus reference/provenance has changed")
    return saved


def _plan_spec(c, corpus_hash):
    training = c["training"]
    return {"version": 2, "workload": c["workload"], "seed": c["seed"],
            "corpus_manifest_hash": corpus_hash,
            "training": {key: training[key] for key in ("target_epochs", "fractional_epoch_rule",
                        "batch_size", "max_tokens", "drop_last", "gradient_accumulation_steps") if key in training},
            "evaluation_batch_reference": c["evaluation"]["batch_plan_reference"],
            "validation_interval": c["evaluation"]["validation_interval"],
            "sample_order_rule": "epoch-seeded canonical plan IDs shared across k; IWSLT baseline batches shuffled first then regrouped, while Fairseq collater sorts by source length inside each batch"}


def _plan_location(config, data_root, corpus_hash):
    key = _hash(_plan_spec(config, corpus_hash))
    return Path(data_root) / config["workload"] / "plans" / key


def _artifact_map(root):
    return {str(p.relative_to(root)): file_hash(p) for p in sorted(Path(root).rglob("*"))
            if p.is_file() and ".git" not in p.parts and p.name not in ("manifest.json", "preparation.json")}


def verify(config, data_root, *, cache_root=None, require_plan=True):
    """Verify prepared plan, or explicitly only the read-only source corpus."""
    corpus_path = Path(data_root) / config["workload"] / "corpus.json"
    if not corpus_path.exists():
        if not require_plan and cache_root is not None:
            return {"corpus": verify_cache(config, cache_root), "plan_status": "not_prepared"}
        raise FileNotFoundError(f"Run explicit data prepare first: {corpus_path}")
    corpus = _verify_corpus_reference(config, corpus_path)
    root = _plan_location(config, data_root, corpus["corpus_hash"])
    if not (root / "manifest.json").is_file() and not require_plan:
        return {"corpus": corpus, "plan_status": "not_prepared"}
    manifest = json.loads((root / "manifest.json").read_text())
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if manifest["manifest_hash"] != _hash(unsigned) or manifest["plan_spec"] != _plan_spec(config, corpus["corpus_hash"]):
        raise ValueError("Batch manifest/config hash mismatch")
    for name, checksum in manifest["artifacts"].items():
        if not (root / name).is_file() or file_hash(root / name) != checksum:
            raise ValueError(f"Batch plan artifact mismatch: {root / name}")
    plan = _read_gzip(root / "batches.json.gz")
    if total_updates_from_plan(plan) != manifest["total_updates"]:
        raise ValueError("T differs from actual selected batch list")
    if list(map(len, plan)) != manifest["selected_epoch_batch_counts"]:
        raise ValueError("Selected epoch counts differ from manifest")
    return manifest


def _translation_task(c, root):
    from fairseq.tasks.translation import TranslationConfig, TranslationTask
    d = c["dataset"]
    cfg = TranslationConfig(data=str(Path(root) / "bin"), source_lang=d["source_lang"],
                            target_lang=d["target_lang"], dataset_impl="mmap",
                            left_pad_source=True, left_pad_target=False,
                            train_subset="train", required_seq_len_multiple=1,
                            max_source_positions=100000, max_target_positions=100000)
    return TranslationTask.setup_task(cfg)


def _translation_reference_batches(c, dataset, epoch, *, shuffle):
    import numpy as np
    dataset.set_epoch(epoch + 1)
    with _numpy_seed(_seed(c["seed"], "iwslt-order", epoch)):
        indices = dataset.ordered_indices()
    bound = c["evaluation"]["batch_plan_reference"]["max_tokens"]
    batches = [np.asarray(ids).astype(int).tolist() for ids in dataset.batch_by_size(
        indices, max_tokens=bound, max_sentences=None, required_batch_size_multiple=1)]
    if shuffle:
        order = np.random.default_rng(_seed(c["seed"], "iwslt-batch-order", epoch)).permutation(len(batches))
        batches = [batches[int(i)] for i in order]
    return batches


def _translation_epoch_batches(c, dataset, epoch):
    import numpy as np
    baseline = _translation_reference_batches(c, dataset, epoch, shuffle=True)
    order = [sample for batch in baseline for sample in batch]
    bound = c["training"]["max_tokens"]
    if bound == c["evaluation"]["batch_plan_reference"]["max_tokens"]:
        batches = baseline
    else:
        batches = [np.asarray(ids).astype(int).tolist() for ids in dataset.batch_by_size(
            np.asarray(order, dtype=np.int64), max_tokens=bound, max_sentences=None,
            required_batch_size_multiple=1)]
    if [i for batch in batches for i in batch] != order:
        raise ValueError("Regrouping changed the common cross-k sentence order")
    if len(order) != len(dataset) or len(set(order)) != len(dataset):
        raise ValueError("Translation epoch lost or duplicated a sentence")
    return batches, baseline, _hash(order)


def _image_epoch_batches(c, ids, epoch, batch_size):
    import numpy as np
    order = np.random.default_rng(_seed(c["seed"], "sampler", epoch)).permutation(ids).tolist()
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if c["training"].get("drop_last", False) and len(batches[-1]) != batch_size:
        batches.pop()
    return batches, _hash(order)


def _build_plans(c, source, stage):
    target = float(c["training"]["target_epochs"])
    n_epochs = math.ceil(target)
    reference_n = c["evaluation"]["validation_interval"]["every_baseline_epochs"]
    full, reference, order_hashes = [], [], []
    sizes = None
    if c["task"] == "image_classification":
        split = json.loads((source / "split_ids.json").read_text())
        train_ids = split["train_ids"]
        actual_bound = c["training"]["batch_size"]
        baseline_bound = c["evaluation"]["batch_plan_reference"]["batch_size"]
        for epoch in range(max(n_epochs, reference_n)):
            batches, order_hash = _image_epoch_batches(c, train_ids, epoch, actual_bound)
            baseline, _ = _image_epoch_batches(c, train_ids, epoch, baseline_bound)
            if epoch < n_epochs:
                full.append(batches)
                order_hashes.append(order_hash)
            if epoch < reference_n:
                reference.append(baseline)
        eval_plans = {name: [ids[i:i + baseline_bound] for i in range(0, len(ids), baseline_bound)]
                      for name, ids in (("valid", split["valid_ids"]), ("test", split["official_test_ids"]))}
    else:
        task = _translation_task(c, source)
        task.load_dataset("train")
        train = task.dataset("train")
        sizes = (train.src_sizes, train.tgt_sizes)
        for epoch in range(max(n_epochs, reference_n)):
            batches, baseline, order_hash = _translation_epoch_batches(c, train, epoch)
            if epoch < n_epochs:
                full.append(batches)
                order_hashes.append(order_hash)
            if epoch < reference_n:
                reference.append(baseline)
        eval_plans = {}
        for name in ("valid", "test"):
            task.load_dataset(name)
            eval_plans[name] = _translation_reference_batches(c, task.dataset(name), 0, shuffle=False)
    selected = select_epoch_prefix(full, target)
    metadata = []
    for epoch in selected:
        entries = []
        for ids in epoch:
            value = ({"samples": len(ids)} if sizes is None else translation_batch_metadata(ids, *sizes))
            if sizes is not None and value["batching_padded_tokens"] > c["training"]["max_tokens"]:
                raise ValueError("Fairseq batch exceeds requested max_tokens")
            entries.append(value)
        metadata.append(entries)
    _write_gzip(stage / "batches.json.gz", selected)
    _write_gzip(stage / "batch_tokens.json.gz", metadata)
    # Every k uses the baseline evaluation batch size/token bound. These are
    # plans only: neither validation nor official test is evaluated here.
    for name, batches in eval_plans.items():
        _write_gzip(stage / f"{name}_batches.json.gz", batches)
    return {"target_epochs": target, "full_epoch_batch_counts": list(map(len, full)),
            "selected_epoch_batch_counts": list(map(len, selected)),
            "total_updates": total_updates_from_plan(selected),
            "fractional_epoch": {"full_epochs": math.floor(target), "fraction": float(Decimal(str(target)) % 1),
                "next_epoch_full_batch_count": len(full[-1]) if target % 1 else None,
                "selected_next_epoch_batches": len(selected[-1]) if target % 1 else 0},
            "epoch_sample_order_hashes": order_hashes,
            "validation_interval_updates": validation_interval_from_reference(reference, reference_n),
            "reference_interval_epoch_batch_counts": list(map(len, reference)),
            "evaluation_batch_reference": c["evaluation"]["batch_plan_reference"],
            "evaluation_batch_hashes": {name: file_hash(stage / f"{name}_batches.json.gz") for name in eval_plans},
            "batch_plan": "batches.json.gz", "batch_token_metadata": "batch_tokens.json.gz",
            "token_length_unit": "BPE tokens including EOS; padding excluded from actual token counts" if sizes is not None else None,
            "cross_k_note": "Canonical epoch plan IDs and sample augmentation are shared; grouping changes. Fairseq collater sorts by source length within each batch, so within-batch tensor order can differ with k. Native training BN remains batch-dependent."}


def prepare(config, data_root, *, cache_root=None, allow_download=False):
    """Explicit corpus reuse + plan generation. Downloads require opt-in.

    Default cache_root comes from the CLI paths.cache setting. No file in that
    cache is opened for writing. Missing/corrupt caches are never replaced by
    implicit downloads, BPE training, re-splitting, or mutable symlinks.
    """
    started = time.monotonic()
    base = Path(data_root).resolve()
    if cache_root is not None:
        readonly = Path(cache_root).resolve()
        if base == readonly or readonly in base.parents:
            raise ValueError("New batch-plan output must stay outside the read-only source cache")
    base.mkdir(parents=True, exist_ok=True)
    root = base / config["workload"]
    with open(base / (config["workload"] + ".prepare.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root.mkdir(exist_ok=True)
        corpus_path = root / "corpus.json"
        if corpus_path.exists():
            corpus = _verify_corpus_reference(config, corpus_path)
        else:
            source = Path(cache_root) / config["workload"] if cache_root is not None else None
            if source is not None and source.exists():
                corpus = _verify_source_manifest(config, source)
            elif allow_download:
                source = root / "corpus_cache"
                if not source.exists():
                    stage = Path(tempfile.mkdtemp(prefix="corpus.preparing-", dir=root))
                    _prepare_fallback_corpus(config, stage)
                    os.rename(stage, source)
                corpus = _verify_source_manifest(config, source)
            else:
                raise FileNotFoundError("Verified source cache unavailable; provide paths.cache or explicitly opt in with --allow-download")
            _atomic_json(corpus_path, corpus)
        source = Path(corpus["source_root"])
        destination = _plan_location(config, base, corpus["corpus_hash"])
        if destination.exists():
            return verify(config, base)
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="plan.preparing-", dir=destination.parent))
        details = _build_plans(config, source, stage)
        manifest = {"schema_version": 2, "plan_spec": _plan_spec(config, corpus["corpus_hash"]),
                    "corpus_manifest_hash": corpus["corpus_hash"], **details, "artifacts": _artifact_map(stage)}
        manifest["manifest_hash"] = _hash(manifest)
        _write(stage / "manifest.json", manifest)
        _write(stage / "preparation.json", {"preparation_seconds": time.monotonic() - started,
                    "source_cache": corpus["source_root"], "corpus_reused_read_only": source is not None and str(source) != str(root / "corpus_cache")})
        os.rename(stage, destination)
        return verify(config, base)


def _prepare_fallback_corpus(c, root):
    """Explicit --allow-download only; called once per corpus, never per k."""
    if c["task"] == "image_classification":
        import numpy as np
        from torchvision.datasets import CIFAR10
        train = CIFAR10(str(root / "raw"), train=True, download=True)
        test = CIFAR10(str(root / "raw"), train=False, download=True)
        targets = np.asarray(train.targets)
        labels = np.unique(targets)
        valid_per_class = c["dataset"]["validation_size"] // len(labels)
        rng = np.random.default_rng(c["seed"])
        tr, va = [], []
        for label in labels:
            ids = rng.permutation(np.flatnonzero(targets == label))
            va.extend(ids[:valid_per_class].tolist())
            tr.extend(ids[valid_per_class:].tolist())
        tr, va = sorted(tr), sorted(va)
        _write(root / "split_ids.json", {"seed": c["seed"], "train_ids": tr, "valid_ids": va,
            "algorithm": "class-stratified numpy PCG64 initialized directly with seed; independent RNG",
            "official_test_ids": list(range(len(test))),
            "train_class_counts": {str(y): int((targets[tr] == y).sum()) for y in labels},
            "valid_class_counts": {str(y): int((targets[va] == y).sum()) for y in labels}})
        bn = c["evaluation"]["batchnorm"]
        count = bn["batches"] * bn["batch_size"]
        if count > len(tr):
            raise ValueError("Insufficient distinct training samples for fixed BN plan")
        ids = np.random.default_rng(_seed(c["seed"], "batchnorm")).permutation(tr)[:count].tolist()
        _write(root / "batchnorm_ids.json", [ids[i:i + bn["batch_size"]] for i in range(0, count, bn["batch_size"])])
        details = {"counts": {"train": len(tr), "valid": len(va), "test": len(test)},
                   "split_checksum": file_hash(root / "split_ids.json")}
    else:
        import inspect
        from fairseq.models import lstm
        project = Path(__file__).resolve().parents[1]
        d = c["dataset"]
        locks = json.loads((project / "sources.lock.json").read_text())
        actual_lstm = file_hash(inspect.getsourcefile(lstm))
        if actual_lstm != locks["fairseq"]["lstm_source_sha256"]:
            raise ValueError("Fairseq LSTM source differs from frozen lock; corpus download not started")
        subprocess.run(["bash", str(project / "scripts/prepare_iwslt14.sh"), str(root),
                        str(d["bpe_merges"]), d["source_lang"], d["target_lang"]], check=True)
        task = _translation_task(c, root)
        counts = {}
        for split in ("train", "valid", "test"):
            task.load_dataset(split)
            counts[split] = len(task.dataset(split))
        n = counts["train"] + counts["valid"]
        _write(root / "split_ids.json", {"index_base": 1, "cleaned_training_lines": n,
                    "valid_ids": list(range(23, n + 1, 23)), "training_rule": "all cleaned lines except every 23rd"})
        details = {"counts": counts,
                   "vocabulary_sizes": {d["source_lang"]: len(task.source_dictionary), d["target_lang"]: len(task.target_dictionary)},
                   "bpe_merges_requested": d["bpe_merges"],
                   "bpe_merges_written": sum(1 for line in (root / "text/bpe.codes").read_text().splitlines()
                                              if line and not line.startswith("#")),
                   "bpe_code_checksum": file_hash(root / "text/bpe.codes"),
                   "sources": locks,
                   "actual_fairseq_lstm_sha256": actual_lstm}
    manifest = {"schema_version": 2, "data_spec": _corpus_spec(c), **details, "artifacts": _artifact_map(root)}
    manifest["manifest_hash"] = _hash(manifest)
    _write(root / "manifest.json", manifest)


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
    """Verified read-only corpus and one complete immutable selected batch plan."""
    def __init__(self, config, data_root, *, cache_root=None):
        self.config = config
        self.manifest = verify(config, data_root, cache_root=cache_root)
        corpus = json.loads((Path(data_root) / config["workload"] / "corpus.json").read_text())
        self.corpus_manifest_hash = corpus["corpus_hash"]
        self.dataset_manifest_hash = self.corpus_manifest_hash
        self.batch_manifest_hash = self.manifest["manifest_hash"]
        self.root = Path(corpus["source_root"])
        self.plan_root = _plan_location(config, data_root, self.corpus_manifest_hash)
        self.train_batches = _read_gzip(self.plan_root / self.manifest["batch_plan"])
        self.batch_token_metadata = _read_gzip(self.plan_root / self.manifest["batch_token_metadata"])
        self.total_updates = self.manifest["total_updates"]
        self.validation_interval_updates = self.manifest["validation_interval_updates"]
        self.full_epoch_batch_counts = self.manifest["full_epoch_batch_counts"]
        self.target_epochs = self.manifest["target_epochs"]
        self.fractional_epoch = self.manifest["fractional_epoch"]
        self.preparation_seconds = json.loads((self.plan_root / "preparation.json").read_text())["preparation_seconds"]
        self.task = None
        if config["task"] == "image_classification":
            from torchvision.datasets import CIFAR10
            self.raw_train = CIFAR10(str(self.root / "raw"), train=True, download=False)
            self.raw_test = None
            self.splits = json.loads((self.root / "split_ids.json").read_text())
        else:
            self.task = _translation_task(config, self.root)
            self.task.load_dataset("train")
            self.task.load_dataset("valid")
            self.source_dictionary = self.task.source_dictionary
            self.target_dictionary = self.task.target_dictionary

    def train_batch_metadata(self, epoch, batch):
        return self.batch_token_metadata[epoch][batch]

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
        batches = _read_gzip(self.plan_root / f"{split}_batches.json.gz")
        if self.config["task"] == "image_classification":
            if split == "test" and self.raw_test is None:
                from torchvision.datasets import CIFAR10
                self.raw_test = CIFAR10(str(self.root / "raw"), train=False, download=False)
            return self._loader(_ImageSamples(self, split), batches, _image_collate, f"eval-{split}")
        if split not in self.task.datasets:
            self.task.load_dataset(split)
        data = self.task.dataset(split)
        return self._loader(data, batches, data.collater, f"eval-{split}")

    def bn_batches(self):
        if self.config["task"] != "image_classification":
            return iter(())
        batches = json.loads((self.root / "batchnorm_ids.json").read_text())
        bn = self.config["evaluation"]["batchnorm"]
        if len(batches) != bn["batches"] or any(len(ids) != bn["batch_size"] for ids in batches):
            raise ValueError("Read-only BN sample list differs from fixed 50x128 policy")
        return self._loader(_ImageSamples(self, "train", -1, True), batches,
                            _image_collate, "bn-calibration")


def load_bundle(config, data_root, *, cache_root=None):
    return DataBundle(config, data_root, cache_root=cache_root)
