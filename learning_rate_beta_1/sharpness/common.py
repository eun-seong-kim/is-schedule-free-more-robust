"""Shared helpers: load trained runs (SF x/z or baseline iterate), cache data, evaluate.

Reuses the hyperparameter project's `sfh` package (model factory, data bundle,
BatchNorm recalibration, translation loss) without modifying it. Checkpoints and
data are only read.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import copy

import numpy as np
import torch
import torch.nn.functional as F

HP_ROOT = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(HP_ROOT))

from sfh.data import load_bundle, _ImageSamples, _image_collate  # noqa: E402
from sfh.models import build_model  # noqa: E402
from sfh.evaluation import recalibrate_batchnorm, translation_loss, to_device  # noqa: E402

SF_OPTIMIZERS = {"SGDScheduleFree", "AdamWScheduleFreePaper"}


def setup_runtime(task: str) -> torch.device:
    """Match the training runner's numerics (FP32, TF32 off, deterministic kernels)."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if task == "text_translation":
        # Same as the runner; the native LSTM path also supports double backward.
        torch.backends.cudnn.enabled = False
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    return torch.device("cuda")


class Run:
    def __init__(self, run_dir, data_root):
        self.dir = Path(run_dir)
        self.cfg = json.loads((self.dir / "resolved_config.json").read_text())
        self.status = json.loads((self.dir / "status.json").read_text())
        if self.status.get("status") != "completed":
            raise RuntimeError(f"Run is not completed: {self.dir.name} ({self.status.get('status')})")
        self.run_id = self.dir.name
        self.task = self.cfg["task"]
        self.is_image = self.task == "image_classification"
        self.is_sf = self.cfg["optimizer"]["name"] in SF_OPTIMIZERS
        self.bundle = load_bundle(self.cfg, Path(data_root))
        self.pad = None if self.is_image else self.bundle.target_dictionary.pad()

    def meta(self):
        o = self.cfg["optimizer"]
        return {"run_id": self.run_id, "workload": self.cfg["workload"], "method": self.cfg["method"],
                "optimizer": o["name"], "lr": o["lr"], "weight_decay": o["weight_decay"],
                "beta1": o["beta1"], "teammate_final_metrics": self.status.get("final_metrics")}


def _build(run: Run) -> torch.nn.Module:
    return build_model(run.cfg, run.bundle).float()


def load_models(run: Run, device, bn_batches=None):
    """Return ({kind: model}, info). kind is 'x', 'y', 'z' for SF runs, 'last' otherwise.

    x / last: the evaluation state saved by the runner (BN already recalibrated).
    z: SF base sequence from the optimizer state in final.pt; BN is recalibrated
       with the runner's own procedure and training-only batches.
    """
    ev = torch.load(run.dir / "final_eval.pt", map_location="cpu", weights_only=False)
    base = _build(run)
    base.load_state_dict(ev["model"], strict=True)
    base.to(device).eval()
    info = {"final_eval_parameter_location": ev.get("parameter_location")}
    if not run.is_sf:
        return {"last": base}, info

    train_state = torch.load(run.dir / "final.pt", map_location="cpu", weights_only=False)
    beta = float(run.cfg["optimizer"]["beta1"])
    named = [(n, p) for n, p in base.named_parameters() if p.requires_grad]
    groups = train_state["optimizer"]["param_groups"]
    ids = [i for g in groups for i in g["params"]]
    if len(ids) != len(named):
        raise RuntimeError("Optimizer parameter count differs from model parameters")
    if any(g.get("train_mode") is not True for g in groups):
        raise RuntimeError("final.pt optimizer is not in train (y) mode")
    state = train_state["optimizer"]["state"]
    y = train_state["model"]

    z_model = copy.deepcopy(base)
    z_params = dict(z_model.named_parameters())
    max_abs, max_rel = 0.0, 0.0
    with torch.no_grad():
        for (name, p_x), pid in zip(named, ids):
            z = state[pid]["z"].float()
            if z.shape != p_x.shape:
                raise RuntimeError(f"z shape mismatch for {name}")
            z_params[name].copy_(z.to(device))
            # schedulefree eval(): p.lerp_(z, 1 - 1/beta)  =>  x = y/beta + (1 - 1/beta) z
            x_rec = y[name].float() / beta + (1.0 - 1.0 / beta) * z
            diff = (x_rec - p_x.detach().cpu()).abs().max().item()
            scale = p_x.detach().abs().max().item() or 1.0
            max_abs, max_rel = max(max_abs, diff), max(max_rel, diff / scale)
    info["x_reconstruction_max_abs_diff"] = max_abs
    info["x_reconstruction_max_rel_diff"] = max_rel

    # y: gradient-evaluation point, stored as the live model parameters of final.pt.
    y_model = copy.deepcopy(base)
    y_params = dict(y_model.named_parameters())
    with torch.no_grad():
        for name, _ in named:
            y_params[name].copy_(y[name].float().to(device))
    if run.is_image:
        bn = run.cfg["evaluation"]["batchnorm"]
        for m in (z_model, y_model):  # same training-only recalibration as the runner applies to x
            recalibrate_batchnorm(m, bn_batches, expected_batches=bn["batches"],
                                  expected_batch_size=bn["batch_size"])
    z_model.eval()
    y_model.eval()
    return {"x": base, "y": y_model, "z": z_model}, info


def cache_bn_batches(run: Run):
    return list(run.bundle.bn_batches()) if run.is_image else None


def cache_eval_batches(run: Run, device, split="valid"):
    return [to_device(b, device) for b in run.bundle.eval_batches(split)]


@torch.no_grad()
def evaluate(run: Run, model, batches):
    model.eval()
    if run.is_image:
        total, correct, ce = 0, 0, 0.0
        for b in batches:
            logits = model(b["input"])
            ce += F.cross_entropy(logits, b["target"], reduction="sum").item()
            correct += logits.argmax(-1).eq(b["target"]).sum().item()
            total += b["target"].numel()
        return {"accuracy": 100.0 * correct / total, "cross_entropy": ce / total, "samples": total}
    nll_sum, count = 0.0, 0
    for b in batches:
        out = model(**b["net_input"])
        logits = out[0] if isinstance(out, (tuple, list)) else out
        _, nll, tokens = translation_loss(logits, b["target"], run.pad)
        nll_sum += nll.double().item()
        count += tokens.item()
    return {"token_nll": nll_sum / count, "target_tokens": count}


def hessian_batches(run: Run, device, n_samples=5000, batch_size=200, n_translation_batches=40, seed=12345):
    """Fixed training subset for the loss whose Hessian is measured (no augmentation)."""
    if run.is_image:
        train_ids = run.bundle.splits["train_ids"]
        ids = np.random.default_rng(seed).permutation(train_ids)[:n_samples].tolist()
        data = _ImageSamples(run.bundle, "train", augment=False)
        batches = [_image_collate([data[i] for i in ids[k:k + batch_size]])
                   for k in range(0, len(ids), batch_size)]
        return [to_device(b, device) for b in batches], {"samples": len(ids), "batch_size": batch_size,
                                                         "subset_seed": seed}
    data = run.bundle.task.dataset("train")
    plan = run.bundle.train_batches[0][:n_translation_batches]
    batches = [to_device(data.collater([data[i] for i in ids]), device) for ids in plan]
    return batches, {"translation_batches": len(plan), "sentences": sum(map(len, plan)),
                     "source": "first batches of epoch-0 training plan"}


def batch_loss(run: Run, model, b):
    """Training objective on one batch; returns (mean loss, weight for averaging)."""
    ls = run.cfg["loss"]["label_smoothing"]
    if run.is_image:
        logits = model(b["input"])
        return F.cross_entropy(logits, b["target"], label_smoothing=ls), b["target"].numel()
    out = model(**b["net_input"])
    loss, _, count = translation_loss(out[0], b["target"], run.pad, ls)
    return loss, int(count.item())


def weight_norms(model):
    return {n: {"l2": p.detach().norm().item(), "rms": p.detach().pow(2).mean().sqrt().item(),
                "numel": p.numel()} for n, p in model.named_parameters()}
