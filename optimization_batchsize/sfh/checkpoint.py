"""Atomic train-state checkpoints. Evaluation x/BN state lives in a separate file."""
from __future__ import annotations
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import numpy as np
import torch
from .config import config_hash as resolved_config_hash


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG checkpoint requires CUDA")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@contextlib.contextmanager
def isolated_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(value, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dirfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def optimizer_modes(optimizer):
    return [g.get("train_mode", None) for g in optimizer.param_groups]


def _validate_progress(position, schedule_state):
    """The committed batch/update cursor and LR scheduler are one transaction."""
    if not isinstance(position, dict):
        raise RuntimeError("Checkpoint position must be a mapping")
    for key in ("epoch", "batch", "update"):
        if type(position.get(key)) is not int or position[key] < 0:
            raise RuntimeError(f"Invalid checkpoint position: {key}")
    for key in ("update_index", "total_updates"):
        if type(schedule_state.get(key)) is not int or schedule_state[key] < 0:
            raise RuntimeError(f"Invalid checkpoint scheduler field: {key}")
    if position["update"] != schedule_state["update_index"]:
        raise RuntimeError("Checkpoint batch cursor and scheduler update index disagree")
    if position["update"] > schedule_state["total_updates"]:
        raise RuntimeError("Checkpoint exceeds its selected fractional-epoch batch budget")


def _validate_train_mode(optimizer, update):
    modes = optimizer_modes(optimizer)
    sf = optimizer.__class__.__name__ in {"SGDScheduleFree", "AdamWScheduleFreePaper"}
    if sf:
        if any(mode is not True for mode in modes):
            raise RuntimeError("Train checkpoint requires SF y/train mode; evaluation is separate")
        if any(group["k"] != update for group in optimizer.param_groups):
            raise RuntimeError("SF optimizer step count disagrees with checkpoint update")
    elif any(mode is not None for mode in modes):
        raise RuntimeError("Unexpected train/eval state on a scheduled optimizer")
    return modes, "y" if sf else "iterate"


def save_checkpoint(path, model, optimizer, schedule, *, position, config_hash,
                    dataset_manifest_hash, batch_manifest_hash, provenance_hash, resolved_config,
                    best_metric=None, runtime_seconds=0.0, execution_context=None, audit_logs=None,
                    training_statistics=None):
    if resolved_config_hash(resolved_config) != config_hash:
        raise RuntimeError("Checkpoint resolved configuration and config_hash mismatch")
    if not all(isinstance(value, str) and value for value in
               (dataset_manifest_hash, batch_manifest_hash, provenance_hash)):
        raise RuntimeError("Checkpoint requires independent dataset/batch/provenance identities")
    if not math.isfinite(runtime_seconds) or runtime_seconds < 0:
        raise RuntimeError("Checkpoint runtime must be finite and nonnegative")
    scheduler_state = schedule.state_dict()
    _validate_progress(position, scheduler_state)
    modes, parameter_location = _validate_train_mode(optimizer, position["update"])
    if training_statistics is not None and not isinstance(training_statistics, dict):
        raise RuntimeError("Checkpoint training_statistics must be a mapping")
    atomic_torch_save({"format_version": 2, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler_state,
        "optimizer_modes": modes, "position": copy.deepcopy(position), "rng": rng_state(),
        "config_hash": config_hash, "dataset_manifest_hash": dataset_manifest_hash,
        "batch_manifest_hash": batch_manifest_hash,
        "provenance_hash": provenance_hash, "resolved_config": resolved_config,
        "best_metric": best_metric, "runtime_seconds": runtime_seconds,
        "parameter_location": parameter_location,
        "model_training": model.training, "execution_context": execution_context,
        "audit_logs": audit_logs, "training_statistics": copy.deepcopy(training_statistics)}, path)


def load_checkpoint(path, model, optimizer, schedule, *, config_hash,
                    dataset_manifest_hash, batch_manifest_hash, provenance_hash,
                    map_location="cpu", execution_context=None):
    value = torch.load(path, map_location=map_location, weights_only=False)
    if value.get("format_version") != 2:
        raise RuntimeError("Checkpoint format is not this batch-size study's format")
    for name, expected in (("config_hash", config_hash),
            ("dataset_manifest_hash", dataset_manifest_hash), ("batch_manifest_hash", batch_manifest_hash),
            ("provenance_hash", provenance_hash)):
        if value.get(name) != expected:
            raise RuntimeError(f"Checkpoint {name} mismatch")
    if resolved_config_hash(value["resolved_config"]) != config_hash:
        raise RuntimeError("Checkpoint resolved configuration and config_hash mismatch")
    _validate_progress(value["position"], value["scheduler"])
    if value.get("execution_context") != execution_context:
        raise RuntimeError("Checkpoint execution namespace/run/output context mismatch; smoke cannot enter production")
    if any(mode is False for mode in value["optimizer_modes"]):
        raise RuntimeError("Cannot resume from evaluation x checkpoint")
    expected_location = "y" if any(mode is True for mode in value["optimizer_modes"]) else "iterate"
    if value["parameter_location"] != expected_location:
        raise RuntimeError("Checkpoint x/y parameter location is inconsistent")
    model.load_state_dict(value["model"], strict=True)
    optimizer.load_state_dict(value["optimizer"])
    schedule.load_state_dict(value["scheduler"])
    if optimizer_modes(optimizer) != value["optimizer_modes"]:
        raise RuntimeError("Optimizer train/eval mode mismatch")
    _validate_train_mode(optimizer, value["position"]["update"])
    model.train(value["model_training"])
    restore_rng(value["rng"])
    return value
