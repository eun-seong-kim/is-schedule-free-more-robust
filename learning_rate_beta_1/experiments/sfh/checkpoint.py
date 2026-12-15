"""Atomic train-state checkpoints. Evaluation x/BN state lives in a separate file."""
from __future__ import annotations
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import numpy as np
import torch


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


def save_checkpoint(path, model, optimizer, schedule, *, position, config_hash,
                    dataset_manifest_hash, provenance_hash, resolved_config,
                    best_metric=None, runtime_seconds=0.0, execution_context=None, audit_logs=None):
    modes = optimizer_modes(optimizer)
    if any(mode is False for mode in modes):
        raise RuntimeError("Train checkpoint requires SF y/train mode; evaluation is separate")
    atomic_torch_save({"format_version": 1, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
        "optimizer_modes": modes, "position": position, "rng": rng_state(),
        "config_hash": config_hash, "dataset_manifest_hash": dataset_manifest_hash,
        "provenance_hash": provenance_hash, "resolved_config": resolved_config,
        "best_metric": best_metric, "runtime_seconds": runtime_seconds,
        "parameter_location": "y" if any(m is True for m in modes) else "iterate",
        "model_training": model.training, "execution_context": execution_context,
        "audit_logs": audit_logs}, path)


def load_checkpoint(path, model, optimizer, schedule, *, config_hash,
                    dataset_manifest_hash, provenance_hash, map_location="cpu", execution_context=None):
    value = torch.load(path, map_location=map_location, weights_only=False)
    for name, expected in (("config_hash", config_hash),
            ("dataset_manifest_hash", dataset_manifest_hash), ("provenance_hash", provenance_hash)):
        if value.get(name) != expected:
            raise RuntimeError(f"Checkpoint {name} mismatch")
    if value.get("execution_context") != execution_context:
        raise RuntimeError("Checkpoint execution namespace/run/output context mismatch; smoke cannot enter production")
    if any(mode is False for mode in value["optimizer_modes"]):
        raise RuntimeError("Cannot resume from evaluation x checkpoint")
    model.load_state_dict(value["model"], strict=True)
    optimizer.load_state_dict(value["optimizer"])
    schedule.load_state_dict(value["scheduler"])
    if optimizer_modes(optimizer) != value["optimizer_modes"]:
        raise RuntimeError("Optimizer train/eval mode mismatch")
    model.train(value["model_training"])
    restore_rng(value["rng"])
    return value
