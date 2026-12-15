"""Batch-size study CLI. Config/manifest commands import YAML and stdlib only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_experiment
from .manifest import (_atomic_text, generate_rows, read_manifest, select_run,
                       validate_manifest, write_manifest)


WORKLOADS = ("cifar10_wrn16_8", "iwslt14_lstm", "all")


def _selection(parser, *, required=False, center=False):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--index", type=int, help="0-based manifest row index")
    group.add_argument("--run-id", help="exact manifest run_id")
    if center:
        group.add_argument("--center-index", type=int, help="0-based index among k=1 reference runs")


def _data_options(parser, *, prepare=False):
    parser.add_argument("--workload", choices=WORKLOADS, default="all")
    _selection(parser)
    if prepare:
        parser.add_argument("--allow-download", action="store_true",
                            help="explicit opt-in for missing-corpus download/preprocessing; default refuses")
    else:
        parser.add_argument("--cache-only", action="store_true", help="verify source cache read-only; no batch plan required")


def _run_options(parser, *, mode):
    _selection(parser, required=True, center=True)
    parser.add_argument("--resume", nargs="?", const="auto", default="auto" if mode == "resume" else None,
                        help="checkpoint path; without value use the selected run/namespace resume.pt")
    parser.add_argument("--smoke-updates", "--updates" if mode == "smoke" else "--prefix-updates",
                        dest="smoke_updates", type=int, default=3 if mode == "smoke" else None,
                        help="run a prefix while retaining production T/W (smoke defaults to 3)")
    parser.add_argument("--smoke-eval-batches", type=int, default=2)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    # 공통 상대 경로는 실행 cwd 기준이며 하위 명령 앞에 적는다.
    p.add_argument("--config", default="experiment.yaml")
    p.add_argument("--manifest", default="manifests/runs.jsonl")
    sub = p.add_subparsers(dest="command", required=True)
    cfg = sub.add_parser("config", help="pure YAML operations")
    cfg.add_subparsers(dest="config_action", required=True).add_parser("validate")
    manifest = sub.add_parser("manifest", help="pure training-configuration manifest operations")
    mp = manifest.add_subparsers(dest="manifest_action", required=True)
    for name in ("generate", "check"):
        mp.add_parser(name)
    data = sub.add_parser("data", help="explicit cache verification / batch-plan preparation")
    dp = data.add_subparsers(dest="data_action", required=True)
    _data_options(dp.add_parser("verify"))
    _data_options(dp.add_parser("prepare"), prepare=True)
    # 짧은 명령도 제공한다. 어느 config/manifest 분기도 데이터나 모델을 import하지 않는다.
    for name in ("validate", "generate", "check", "centers"):
        sub.add_parser(name)
    _data_options(sub.add_parser("verify"))
    _data_options(sub.add_parser("prepare"), prepare=True)
    for name in ("run", "resume", "smoke"):
        _run_options(sub.add_parser(name), mode=name)
    collect = sub.add_parser("collect")
    collect.add_argument("--destination", default="analysis")
    collect.add_argument("--common-targets", help="optional JSON workload -> absolute validation target")
    sub.add_parser("freeze-test")
    _selection(sub.add_parser("test"), required=True)
    return p


def _selected_rows(args, config_path, manifest_path):
    if getattr(args, "index", None) is not None or getattr(args, "run_id", None) is not None:
        rows = [select_run(config_path, manifest_path, index=args.index, run_id=args.run_id)]
    else:
        rows = read_manifest(manifest_path)
    workload = getattr(args, "workload", "all")
    result = [row for row in rows if workload in ("all", row["workload"])]
    if not result:
        raise ValueError("selected row does not match --workload")
    return result


def _run_row(args, config_path, manifest_path):
    if args.center_index is None:
        return select_run(config_path, manifest_path, index=args.index, run_id=args.run_id)
    centers = [row for row in read_manifest(manifest_path) if row["batch_condition"]["k"] == 1]
    if not 0 <= args.center_index < len(centers):
        raise ValueError("center-index outside k=1 reference list")
    return centers[args.center_index]


def main(argv=None):
    args = parser().parse_args(argv)
    command = args.command
    if command == "config":
        command = args.config_action
    elif command == "manifest":
        command = args.manifest_action
    elif command == "data":
        command = args.data_action
    config_path, manifest_path = Path(args.config).resolve(), Path(args.manifest).resolve()
    root = config_path.parent
    experiment = load_experiment(config_path)
    # 이 분기에서는 데이터·torch·Fairseq·학습 코드를 import하지 않는다.
    if command == "validate":
        rows = generate_rows(experiment)
        print(json.dumps({"status": "valid", "derived_runs": len(rows), "data_accessed": False}, indent=2))
        return
    if command == "generate":
        print(json.dumps(write_manifest(config_path, manifest_path), indent=2))
        return
    if command == "check":
        print(json.dumps(validate_manifest(config_path, manifest_path), indent=2))
        return
    validate_manifest(config_path, manifest_path)
    if command == "centers":
        centers = [row for row in read_manifest(manifest_path) if row["batch_condition"]["k"] == 1]
        print(json.dumps([{"center_index": i, "index": row["index"], "run_id": row["run_id"]}
                          for i, row in enumerate(centers)], indent=2))
        return

    def local_path(value):
        path = Path(value)
        return path if path.is_absolute() else root / path

    data_root, output_root, cache_root = (local_path(experiment["paths"][key]) for key in ("data", "output", "cache"))
    for writable in (data_root, output_root):
        if writable.resolve() == cache_root.resolve() or cache_root.resolve() in writable.resolve().parents:
            raise RuntimeError("new data/output must remain outside the read-only source cache")
    if command in {"verify", "prepare"}:
        from .data import prepare, verify
        seen = set()
        for row in _selected_rows(args, config_path, manifest_path):
            cfg = row["resolved_config"]
            cache_only = command == "verify" and args.cache_only
            key = (row["workload"],) if cache_only else (row["workload"], row["batch_condition"]["k"])
            if key in seen:
                continue
            seen.add(key)
            if command == "prepare":
                result = prepare(cfg, data_root, cache_root=cache_root, allow_download=args.allow_download)
            else:
                result = verify(cfg, data_root, cache_root=cache_root, require_plan=not cache_only)
            print(json.dumps(result, indent=2))
        return
    if command == "collect":
        from .analysis import collect_results
        targets = json.loads(Path(args.common_targets).read_text()) if args.common_targets else None
        print(json.dumps(collect_results(manifest_path, output_root, Path(args.destination),
                                       common_targets=targets, experiment_path=config_path), indent=2))
        return
    if command in {"run", "resume", "smoke"}:
        from .train import run
        row = _run_row(args, config_path, manifest_path)
        if args.smoke_updates is not None and args.smoke_updates <= 0:
            raise ValueError("smoke-updates must be positive")
        if args.smoke_eval_batches <= 0:
            raise ValueError("smoke-eval-batches must be positive")
        resume = args.resume
        if resume == "auto":
            namespace = "smoke" if args.smoke_updates is not None else "production"
            resume = output_root / namespace / row["run_id"] / "resume.pt"
        result = run(row, project_root=root, data_root=data_root, cache_root=cache_root,
                     output_root=output_root, resume=resume, smoke_updates=args.smoke_updates,
                     smoke_eval_batches=args.smoke_eval_batches, experiment_path=config_path)
        print(json.dumps(result, indent=2))
        if result["status"] == "interrupted":
            raise SystemExit(75)
        return

    # Official test는 사용자가 동결한 뒤 명시적으로 선택한 별도 경로에서만 실행한다.
    from .provenance import file_sha256, source_tree_hash
    freeze_path = root / "manifests" / "test_freeze.json"
    contract = {"experiment_sha256": file_sha256(config_path), "runs_sha256": file_sha256(manifest_path),
                "project_source": source_tree_hash(root)["sha256"],
                "rule": "official test only after immutable freeze; never use test for tuning"}
    if command == "freeze-test":
        if freeze_path.exists():
            if json.loads(freeze_path.read_text()) != contract:
                raise RuntimeError("Existing test freeze differs; use a separate new study")
        else:
            _atomic_text(freeze_path, json.dumps(contract, indent=2, sort_keys=True) + "\n")
        print(str(freeze_path))
        return
    if not freeze_path.exists() or json.loads(freeze_path.read_text()) != contract:
        raise RuntimeError("Official test requires a matching immutable freeze-test contract")
    from .train import (configure_runtime, initialize_model, digest, verify_completion,
                        exclusive_lock, runtime_provenance)
    from .data import load_bundle
    from .optim import build_optimizer
    from .evaluation import image_metrics, translation_metrics
    from .checkpoint import atomic_json
    import torch

    row = select_run(config_path, manifest_path, index=args.index, run_id=args.run_id)
    cfg = row["resolved_config"]
    device = configure_runtime(cfg)
    bundle = load_bundle(cfg, data_root, cache_root=cache_root)
    model, initial_path = initialize_model(cfg, bundle, data_root / "initial_states", device)
    optimizer, _ = build_optimizer(model, cfg, bundle.total_updates)
    provenance, _ = runtime_provenance(cfg, bundle, root, optimizer, initial_path, model)
    folder = output_root / "production" / row["run_id"]
    with exclusive_lock(folder / ".run.lock"):
        if not verify_completion(folder, row, bundle.dataset_manifest_hash, digest(provenance),
                                 bundle.total_updates, batch_manifest_hash=bundle.batch_manifest_hash):
            raise RuntimeError("Official test requires a verified production final checkpoint")
        target = folder / "frozen_test.json"
        if target.exists():
            previous = json.loads(target.read_text())
            if previous["freeze"] != contract:
                raise RuntimeError("Stored test contract mismatch")
            print(json.dumps(previous, indent=2))
            return
        snapshot = torch.load(folder / "final_eval.pt", map_location=device, weights_only=False)
        model.load_state_dict(snapshot["model"], strict=True)
        model.eval()
        with torch.no_grad():
            if cfg["task"] == "image_classification":
                metrics = image_metrics(model, bundle.eval_batches("test"), device)
            else:
                metrics = translation_metrics(model, bundle.task, bundle.eval_batches("test"),
                                              cfg["evaluation"]["translation"], device)
        result = {"freeze": contract, "run_id": row["run_id"], "metrics": metrics,
                  "checkpoint": "final_eval.pt", "used_for_tuning": False}
        atomic_json(result, target)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
