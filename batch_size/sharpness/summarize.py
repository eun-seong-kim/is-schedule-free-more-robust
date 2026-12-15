"""Aggregate perturbation results into tables aligned across train / val / test.

Aligned data (same sigma grid, same 20 noise draws, BN statistics fixed):
  train: <kind>_trainnoise.json      (fixed training subset)
  val:   <kind>_noise_full.json
  test:  <kind>_noise_test_full.json

Usage: python summarize.py <results_dir> > summary.md   (no torch needed)
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

SPLITS = {"train": "{k}_trainnoise.json", "val": "{k}_noise_full.json", "test": "{k}_noise_test_full.json"}
THRESH = {"cifar": 1.0, "iwslt": 0.1}  # accuracy drop (%p) / token NLL increase


def wl(run_id):
    return "cifar" if run_id.startswith("cifar") else "iwslt"


def damage(w, res, clean):
    """Positive = worse. CIFAR: accuracy drop in %p; IWSLT: token NLL increase."""
    return (clean["accuracy"] - res["accuracy"]) if w == "cifar" else (res["token_nll"] - clean["token_nll"])


def curve(w, d):
    rows = d["results"]["bn_fixed"] if isinstance(d["results"], dict) else d["results"]
    out = {}
    for s in d["sigmas"]:
        v = [damage(w, r, d["clean"]) for r in rows if r["sigma"] == s]
        out[s] = (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v))
    return out


def sigma_star(c, thr):
    """Smallest sigma where mean damage reaches thr (linear interpolation); inf if never."""
    pts = sorted(c.items())
    for (s0, (m0, *_)), (s1, (m1, *_)) in zip(pts, pts[1:]):
        if m1 >= thr:
            return s0 + (thr - m0) / (m1 - m0) * (s1 - s0) if m1 != m0 else s1
    return math.inf


def load(root):
    models = []
    for d in sorted(Path(root).iterdir()):
        k = "x" if "_sf--" in d.name or "--adamw_sf--" in d.name else "last"
        files = {sp: d / f.format(k=k) for sp, f in SPLITS.items()}
        if not all(f.exists() for f in files.values()):
            continue
        data = {sp: json.loads(f.read_text()) for sp, f in files.items()}
        w = wl(d.name)
        m = data["val"]["meta"]
        grids = {sp: tuple(x["sigmas"]) for sp, x in data.items()}
        seeds = {sp: x["noise_seeds"] for sp, x in data.items()}
        if len(set(grids.values())) != 1 or len(set(seeds.values())) != 1:
            raise SystemExit(f"misaligned grids/seeds in {d.name}: {grids} {seeds}")
        models.append({"run": d.name, "w": w, "method": m["method"], "lr": m["lr"],
                       "clean": {sp: x["clean"] for sp, x in data.items()},
                       "curve": {sp: curve(w, x) for sp, x in data.items()},
                       "sigmas": list(grids["val"]), "seeds": seeds["val"]})
    return models


def rank(a):
    order = sorted(range(len(a)), key=lambda i: a[i])
    r = [0.0] * len(a)
    for j, i in enumerate(order):
        r[i] = j
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def main(root):
    models = load(root)
    print(f"models: {len(models)}; sigmas: {models[0]['sigmas']}; noise draws: {models[0]['seeds']}\n")
    for w in ("cifar", "iwslt"):
        ms = sorted([m for m in models if m["w"] == w], key=lambda m: (m["method"], m["lr"]))
        thr = THRESH[w]
        print(f"## {w}\n")
        print("### clean metric per split")
        key = "accuracy" if w == "cifar" else "token_nll"
        for m in ms:
            print(m["method"], m["lr"], {sp: round(c[key], 4) for sp, c in m["clean"].items()})
        print("\n### damage curves (mean ± std) per split")
        for m in ms:
            for sp in SPLITS:
                cells = " ".join(f"{s}:{mu:.3f}±{sd:.3f}" for s, (mu, sd, _) in m["curve"][sp].items() if s > 0)
                print(f"{m['method']} {m['lr']} {sp}: {cells}")
        print(f"\n### sigma* (damage reaches {thr})")
        star = {sp: [sigma_star(m["curve"][sp], thr) for m in ms] for sp in SPLITS}
        for i, m in enumerate(ms):
            print(m["method"], m["lr"], {sp: round(star[sp][i], 3) for sp in SPLITS})
        print("\n### Spearman across models")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            print(f"sigma* {a} vs {b}: {spearman(star[a], star[b]):.2f}")
        for s in ms[0]["sigmas"]:
            if s == 0:
                continue
            da = {sp: [m["curve"][sp][s][0] for m in ms] for sp in SPLITS}
            print(f"damage@{s}: train-test {spearman(da['train'], da['test']):.2f}, "
                  f"val-test {spearman(da['val'], da['test']):.2f}")
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
