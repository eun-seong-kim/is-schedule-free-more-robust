"""Perturbation experiments on one trained run.

Tasks
  sanity     reload check (sigma=0 metrics vs teammate status, x reconstruction from y,z), HVP timing
  noise      relative Gaussian weight noise (experiment 1)
  sharpness  Hessian top eigenvalue (power iteration) and trace (Hutchinson) (experiment 6)

Results: <out>/<run_id>/<kind>_<task>[_<tag>].json  (existing files are skipped)

Example
  python sharpness/run.py --run-dir <NAS>/runs/production/<run_id> \
      --data-root <NAS>/data --out results --task noise sharpness
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import common  # sets CUBLAS env before torch import
import torch

from common import (Run, setup_runtime, load_models, cache_bn_batches, cache_eval_batches,
                    evaluate, hessian_batches, batch_loss, weight_norms, recalibrate_batchnorm)


# ---------------------------------------------------------------- utilities
def env_info():
    return {"host": platform.node(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")
    tmp.replace(path)


def noise_targets(model):
    """Weight matrices/kernels only (conv, linear, LSTM, embedding); no bias/BN/norm vectors."""
    return [(n, p) for n, p in model.named_parameters() if p.dim() > 1]


@torch.no_grad()
def add_relative_noise(model, sigma, seed):
    g = torch.Generator().manual_seed(seed)
    for _, p in noise_targets(model):
        rms = p.pow(2).mean().sqrt()
        eps = torch.randn(p.shape, generator=g, dtype=torch.float32)  # CPU: device-independent draws
        p.add_(eps.to(p.device) * (sigma * rms))


def flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def hvp(run, model, params, batches, total_weight, v):
    out = [torch.zeros_like(p) for p in params]
    for b in batches:
        loss, w = batch_loss(run, model, b)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        gv = flat_dot(grads, v)
        hv = torch.autograd.grad(gv, params)
        for o, h in zip(out, hv):
            o.add_(h.detach(), alpha=w / total_weight)
        del loss, grads, gv, hv
    return out


# ---------------------------------------------------------------- tasks
def task_sanity(run, models, info, eval_batches, device, args):
    report = {"load_info": info, "models": {}}
    hb, hmeta = hessian_batches(run, device, n_samples=min(1000, args.hessian_samples),
                                batch_size=args.hessian_batch, n_translation_batches=min(8, args.translation_batches))
    for kind, model in models.items():
        metrics = evaluate(run, model, eval_batches)
        entry = {"sigma0_metrics": metrics}
        ref = run.status.get("final_metrics", {})
        key = "accuracy" if run.is_image else "token_nll"
        if kind in ("x", "last") and key in ref:
            entry["teammate_metric"] = ref[key]
            entry["abs_diff_vs_teammate"] = abs(metrics[key] - ref[key])
        params = [p for p in model.parameters() if p.requires_grad]
        tw = sum(batch_loss(run, model, b)[1] for b in hb)
        v = [torch.randn_like(p) for p in params]
        torch.cuda.synchronize(); t0 = time.time()
        hvp(run, model, params, hb, tw, v)
        torch.cuda.synchronize()
        entry["hvp_seconds"] = time.time() - t0
        entry["hvp_subset"] = hmeta
        entry["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        report["models"][kind] = entry
    return report


def task_noise(run, kind, model, eval_batches, bn_batches, args):
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    variants = ["bn_fixed"] + (["bn_recalibrated"] if run.is_image and args.noise_bn_recal else [])
    results = {v: [] for v in variants}
    clean = evaluate(run, model, eval_batches)
    for sigma in args.sigmas:
        seeds = [0] if sigma == 0 else list(range(args.noise_seeds))
        for seed in seeds:
            for variant in variants:
                if sigma == 0 and variant == "bn_recalibrated":
                    continue
                model.load_state_dict(state, strict=True)
                add_relative_noise(model, sigma, 1000 * seed + 17)
                if variant == "bn_recalibrated":
                    bn = run.cfg["evaluation"]["batchnorm"]
                    recalibrate_batchnorm(model, bn_batches, expected_batches=bn["batches"],
                                          expected_batch_size=bn["batch_size"])
                m = evaluate(run, model, eval_batches)
                results[variant].append({"sigma": sigma, "seed": seed, **m})
    model.load_state_dict(state, strict=True)
    return {"clean": clean, "sigmas": args.sigmas, "noise_seeds": args.noise_seeds,
            "noise_rule": "W += sigma * RMS(W) * N(0, I) for every parameter with dim > 1",
            "noised_parameters": [n for n, _ in noise_targets(model)], "results": results}


@torch.no_grad()
def evaluate_train_subset(run, model, batches):
    """Training-objective loss (with label smoothing), plain CE/NLL and accuracy on a fixed train subset."""
    model.eval()
    obj_sum, weight = 0.0, 0
    for b in batches:
        loss, w = batch_loss(run, model, b)
        obj_sum += loss.item() * w
        weight += w
    out = {"objective": obj_sum / weight}
    out.update(common.evaluate(run, model, batches))  # accuracy + plain CE (image) / token NLL (translation)
    return out


def task_trainnoise(run, kind, model, device, args):
    """Flatness on the training data (experiment 6, finite-size version): same relative noise as
    experiment 1, evaluated on the fixed training subset used for the Hessian."""
    batches, hmeta = hessian_batches(run, device, n_samples=args.hessian_samples, batch_size=args.hessian_batch,
                                     n_translation_batches=args.translation_batches)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    clean = evaluate_train_subset(run, model, batches)
    results = []
    for sigma in args.train_sigmas:
        seeds = [0] if sigma == 0 else list(range(args.train_noise_seeds))
        for seed in seeds:
            model.load_state_dict(state, strict=True)
            add_relative_noise(model, sigma, 1000 * seed + 17)  # same draws as experiment 1 for shared seeds
            results.append({"sigma": sigma, "seed": seed, **evaluate_train_subset(run, model, batches)})
    model.load_state_dict(state, strict=True)
    return {"subset": hmeta, "clean": clean, "sigmas": args.train_sigmas, "noise_seeds": args.train_noise_seeds,
            "noise_rule": "W += sigma * RMS(W) * N(0, I) for every parameter with dim > 1; BN statistics fixed",
            "results": results}


def power_iteration(op, shapes, device, args, seed):
    """Largest-magnitude eigenvalue of the symmetric operator `op`."""
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(s, generator=g).to(device) for s in shapes]
    norm = math.sqrt(sum((x * x).sum().item() for x in v))
    v = [x / norm for x in v]
    history, lam_prev = [], None
    for it in range(args.power_iters):
        hv = op(v)
        lam = flat_dot(v, hv).item()
        hv_norm = math.sqrt(sum((x * x).sum().item() for x in hv))
        v = [x / hv_norm for x in hv]
        history.append(lam)
        if lam_prev is not None and abs(lam - lam_prev) / max(abs(lam), 1e-12) < args.power_tol and it >= 4:
            break
        lam_prev = lam
    return history


def task_sharpness(run, kind, model, device, args):
    batches, hmeta = hessian_batches(run, device, n_samples=args.hessian_samples, batch_size=args.hessian_batch,
                                     n_translation_batches=args.translation_batches)
    model.eval()
    if args.relative:
        # Relative (scale-matched) Hessian D H D on the same tensors and scale as the weight-noise
        # experiment: D = RMS(W) per noised tensor, so E[dL] under noise ~ sigma^2/2 * trace(D H D).
        named = noise_targets(model)
        params = [p for _, p in named]
        with torch.no_grad():
            scales = [p.pow(2).mean().sqrt().item() for p in params]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        scales = [1.0] * len(params)
    with torch.no_grad():
        pairs = [batch_loss(run, model, b) for b in batches]
    total_weight = sum(w for _, w in pairs)
    loss_value = sum(l.item() * w for l, w in pairs) / total_weight
    del pairs
    out = {"subset": hmeta, "loss": loss_value, "num_parameters": sum(p.numel() for p in params),
           "relative": args.relative}
    if args.relative:
        out["relative_rule"] = "D H D with D = RMS(W) per parameter with dim > 1 (others fixed)"
        out["relative_scales"] = {n: s for (n, _), s in zip(named, scales)}

    def op(v):  # D H D v
        hv = hvp(run, model, params, batches, total_weight, [x * s for x, s in zip(v, scales)])
        return [x * s for x, s in zip(hv, scales)]

    # Power iteration gives the largest-magnitude eigenvalue; if it is negative, rerun on the
    # shifted operator (A - lam_neg I), whose top eigenvalue is lam_max - lam_neg >= 0.
    shapes = [p.shape for p in params]
    t0 = time.time()
    history = power_iteration(op, shapes, device, args, args.seed)
    out["power_history"] = history
    out["power_iterations"] = len(history)
    out["power_converged"] = len(history) < args.power_iters
    lam = history[-1]
    if lam < 0:
        shift = lam
        out["lambda_min_estimate"] = shift
        shifted = power_iteration(lambda v: [a - shift * b for a, b in zip(op(v), v)], shapes, device, args,
                                  args.seed + 7)
        out["shifted_power_history"] = shifted
        out["shifted_power_converged"] = len(shifted) < args.power_iters
        lam = shifted[-1] + shift
    out["lambda_max"] = lam
    out["power_seconds"] = time.time() - t0

    if args.hutchinson > 0:
        g = torch.Generator().manual_seed(args.seed + 1)
        samples, t0 = [], time.time()
        for _ in range(args.hutchinson):
            r = [(torch.randint(0, 2, p.shape, generator=g) * 2 - 1).float().to(device) for p in params]
            samples.append(flat_dot(r, op(r)).item())
        out["trace"] = sum(samples) / len(samples)
        out["trace_stderr"] = (torch.tensor(samples).std().item() / math.sqrt(len(samples))) if len(samples) > 1 else None
        out["trace_samples"] = samples
        out["trace_seconds"] = time.time() - t0
    out["weight_norms"] = weight_norms(model)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", nargs="+", choices=["sanity", "noise", "sharpness", "trainnoise"], required=True)
    ap.add_argument("--train-sigmas", type=float, nargs="+",
                    default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--train-noise-seeds", type=int, default=20)
    ap.add_argument("--kinds", nargs="*", default=None, help="subset of x z last")
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-split", choices=["valid", "test"], default="valid",
                    help="held-out split for the noise task (test: final numbers only)")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--noise-seeds", type=int, default=10)
    ap.add_argument("--noise-bn-recal", action="store_true", help="CIFAR: also evaluate with BN recalibrated after noise")
    ap.add_argument("--hessian-samples", type=int, default=5000)
    ap.add_argument("--hessian-batch", type=int, default=200)
    ap.add_argument("--translation-batches", type=int, default=40)
    ap.add_argument("--power-iters", type=int, default=100)
    ap.add_argument("--power-tol", type=float, default=1e-3)
    ap.add_argument("--hutchinson", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relative", action="store_true",
                    help="sharpness of D H D with D = per-tensor weight RMS (matches the noise experiment)")
    args = ap.parse_args()

    run = Run(args.run_dir, args.data_root)
    device = setup_runtime(run.task)
    out_dir = Path(args.out) / run.run_id
    suffix = f"_{args.tag}" if args.tag else ""
    print(f"[{run.run_id}] tasks={args.task} env={env_info()}", flush=True)

    bn_batches = cache_bn_batches(run)
    eval_batches = cache_eval_batches(run, device, args.eval_split)
    models, info = load_models(run, device, bn_batches)
    if args.kinds:
        models = {k: m for k, m in models.items() if k in args.kinds}
    base = {"meta": run.meta(), "env": env_info(), "args": vars(args)}

    if "sanity" in args.task:
        path = out_dir / f"sanity{suffix}.json"
        if not path.exists():
            write(path, {**base, **task_sanity(run, models, info, eval_batches, device, args)})
            print(f"wrote {path}", flush=True)
    for kind, model in models.items():
        for task in ("noise", "sharpness", "trainnoise"):
            if task not in args.task:
                continue
            path = out_dir / f"{kind}_{task}{suffix}.json"
            if path.exists():
                print(f"skip existing {path}", flush=True)
                continue
            t0 = time.time()
            if task == "noise":
                res = task_noise(run, kind, model, eval_batches, bn_batches, args)
            elif task == "trainnoise":
                res = task_trainnoise(run, kind, model, device, args)
            else:
                res = task_sharpness(run, kind, model, device, args)
            write(path, {**base, "kind": kind, "load_info": info, "seconds": time.time() - t0, **res})
            print(f"wrote {path} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
