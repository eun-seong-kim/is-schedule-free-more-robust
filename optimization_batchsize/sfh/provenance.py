"""Observed dependency/source provenance, captured inside the eventual allocation."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import sys


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


file_sha256 = file_hash


def source_tree_hash(root):
    root = Path(root)
    excluded = {".git", "assets", "__pycache__", ".pytest_cache", "data", "runs", "smoke", "logs", "provenance", "manifests"}
    rows = {}
    # Enumerate code/config inputs only. Newly collected analysis artifacts, data,
    # virtualenvs, test freezes and arbitrary output destinations cannot change this hash.
    candidates = [p for folder in ("sfh", "scripts", "slurm", "tests", "vendor")
                  for p in (root / folder).rglob("*")]
    candidates += [root / name for name in
        ("experiment.yaml", "paper_reference.yaml", "sources.lock.json", "pyproject.toml",
         "requirements-translation.lock", "README.md")]
    for path in sorted(candidates):
        relative = path.relative_to(root)
        if any(part in excluded for part in relative.parts) or not path.is_file():
            continue
        if path.suffix in {".py", ".sh", ".sbatch", ".yaml", ".json", ".toml", ".txt", ".md", ".lock"}:
            rows[relative.as_posix()] = file_hash(path)
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": rows}


def _module_sources(name):
    module = importlib.import_module(name)
    location = Path(inspect.getfile(module))
    if name == "schedulefree":
        root = location.parent
        return {str(path.relative_to(root)): file_hash(path) for path in sorted(root.rglob("*.py"))}
    return {str(location): file_hash(location)}


def capture_provenance(root=None, optimizer=None):
    import torch
    distributions = sorted(importlib.metadata.distributions(), key=lambda d: d.metadata.get("Name", "").lower())
    installed = {dist.metadata["Name"]: importlib.metadata.version(dist.metadata["Name"])
                 for dist in distributions if dist.metadata.get("Name")}
    sources = {name: _module_sources(name) for name in ("schedulefree", "torch.optim.sgd", "torch.optim.adamw")}
    if importlib.metadata.version("schedulefree") != "1.4.1":
        raise RuntimeError("Actual schedulefree version does not match the frozen requirement")
    try:
        sources["fairseq.models.lstm"] = _module_sources("fairseq.models.lstm")
        sources["fairseq.data.language_pair_dataset"] = _module_sources("fairseq.data.language_pair_dataset")
    except ModuleNotFoundError:
        sources["fairseq"] = "UNAVAILABLE: translation must refuse to start without Fairseq"
    result = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "packages": installed, "sources": sources, "torch_cuda": torch.version.cuda,
              "package_source_hashes": {name: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                                        for name, value in sources.items() if isinstance(value, dict)},
              "cudnn": torch.backends.cudnn.version(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "cudnn_benchmark": torch.backends.cudnn.benchmark,
              "cudnn_deterministic": torch.backends.cudnn.deterministic,
              "cudnn_enabled": torch.backends.cudnn.enabled,
              "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
              "cudnn_tf32": torch.backends.cudnn.allow_tf32,
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "default_dtype": str(torch.get_default_dtype()),
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
              "slurm": {key: os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")}}
    if root is not None:
        result["project_source"] = source_tree_hash(root)
    result["cuda_devices"] = [
        {"name": torch.cuda.get_device_properties(i).name,
         "capability": list(torch.cuda.get_device_capability(i)),
         "total_memory": torch.cuda.get_device_properties(i).total_memory}
        for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    if optimizer is not None:
        path = inspect.getfile(optimizer.__class__)
        result["optimizer"] = {"module": optimizer.__class__.__module__, "class": optimizer.__class__.__name__,
                               "source_path": path, "source_sha256": file_hash(path)}
    return result
