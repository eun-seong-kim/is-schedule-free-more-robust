#!/usr/bin/env python3
"""Portable launch commands for the two independent native sfh projects."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECTS = {
    "batch_size": ("experiments", ("batchsize",), "batchsize"),
    "learning_rate_beta_1": ("experiments", ("hyperparam", "lr", "beta1"), "hyperparam"),
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=PROJECTS, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("list", "check", "generate", "prepare", "train", "freeze-test", "test", "sharpness"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--scope", choices=("batchsize", "hyperparam", "lr", "beta1"))
        if action != "list":
            cmd.add_argument("--dry-run", action="store_true", help="Print the plan without running/importing the training runtime")
        if action in ("train", "test", "sharpness"):
            select = cmd.add_mutually_exclusive_group(required=True)
            select.add_argument("--index", type=int, help="0-based index within the selected scope")
            select.add_argument("--run-id")
            select.add_argument("--all", action="store_true", help="Run the scope sequentially, one process at a time")
            cmd.add_argument("--keep-going", action="store_true", help="Continue other settings after an error; final exit remains nonzero")
            if action != "train":
                cmd.add_argument("--completed-only", action="store_true", help="With --all, report and skip settings without a completed training status")
        if action == "prepare":
            cmd.add_argument("--workload", choices=("all", "cifar10_wrn16_8", "iwslt14_lstm"), default="all")
            cmd.add_argument("--allow-download", action="store_true", help="Explicit fresh-corpus download opt-in for batch size")
        if action == "train":
            cmd.add_argument("--resume", nargs="?", const="auto")
            cmd.add_argument("--smoke-updates", type=int)
        if action == "sharpness":
            cmd.add_argument("--out", help="Output root; default EXPERIMENT/outputs/sharpness")
            cmd.add_argument("--runs-root", help="Existing production run parent; default native project/runs/production")
            cmd.add_argument("--data-root", help="Existing prepared data root; default native project/data")
    return p


def read_rows(project, scope):
    manifest = project / "manifests/runs.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    seen = set()
    selected = []
    for row in rows:
        encoded = json.dumps(row["resolved_config"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != row["config_hash"] or row["run_id"] in seen:
            raise ValueError("Invalid or duplicate native manifest record")
        seen.add(row["run_id"])
        axes = {m["axis"] for m in row.get("sweep_memberships", [])}
        include = scope == "batchsize" or (bool(axes & {"lr", "beta1"}) if scope == "hyperparam" else scope in axes)
        if include:
            selected.append(row)
    if not selected:
        raise ValueError("The selected scope is empty")
    return selected


def choose(args, rows):
    if args.all:
        return rows
    if args.index is not None:
        if not 0 <= args.index < len(rows):
            raise ValueError(f"Scope index must be between 0 and {len(rows)-1}")
        return [rows[args.index]]
    selected = [row for row in rows if row["run_id"] == args.run_id]
    if len(selected) != 1:
        raise ValueError("run-id is not part of the selected scope")
    return selected


def full_path(value):
    return str(Path(value).expanduser().absolute())


def plans(args, project, rows):
    base = [sys.executable, "-m", "sfh.cli", "--config", str(project / "experiment.yaml"),
            "--manifest", str(project / "manifests/runs.jsonl")]
    if args.action in ("check", "generate", "freeze-test"):
        return [{"command": base + [args.action], "run_id": None}]
    if args.action == "prepare":
        if args.allow_download and args.experiment != "batch_size":
            raise ValueError("--allow-download is only for batch size; native LR/beta1 prepare downloads missing inputs")
        command = base + ["prepare", "--workload", args.workload]
        if args.allow_download:
            command += ["--allow-download"]
        return [{"command": command, "run_id": None}]
    if args.action == "train":
        if args.smoke_updates is not None and args.smoke_updates <= 0:
            raise ValueError("smoke-updates must be positive")
        if args.all and args.resume not in (None, "auto"):
            raise ValueError("Use automatic --resume with --all, not one checkpoint path for multiple settings")
    records = []
    for row in choose(args, rows):
        if args.action in ("train", "test"):
            command = base + ["run" if args.action == "train" else "test", "--run-id", row["run_id"]]
            if args.action == "train":
                if args.resume is not None:
                    command += ["--resume"] + ([] if args.resume == "auto" else [full_path(args.resume)])
                if args.smoke_updates is not None:
                    command += ["--smoke-updates", str(args.smoke_updates)]
        else:
            runs = Path(full_path(args.runs_root)) if args.runs_root else project / "runs/production"
            data = Path(full_path(args.data_root)) if args.data_root else project / "data"
            output = Path(full_path(args.out)) if args.out else project.parent / "outputs/sharpness"
            script = project.parent / "sharpness/run.py"
            command = [sys.executable, str(script), "--run-dir", str(runs / row["run_id"]),
                       "--data-root", str(data), "--out", str(output), "--task", "sharpness",
                       "--kinds", "x", "last", "--relative", "--tag", "rel"]
        records.append({"command": command, "run_id": row["run_id"], "config": row["resolved_config"]})
    return records


def environment(project):
    env = os.environ.copy()
    paths = [str(project)]
    if env.get("EXPERIMENT_FAIRSEQ_ROOT"):
        paths.insert(0, full_path(env["EXPERIMENT_FAIRSEQ_ROOT"]))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.update({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": "42", "PYTHONDONTWRITEBYTECODE": "1"})
    work = ROOT / ".work"
    temp = Path(full_path(env.get("EXPERIMENT_TMPDIR", str(work / "tmp"))))
    env.update({name: str(temp) for name in ("TMPDIR", "TMP", "TEMP")})
    env.update({"PIP_CACHE_DIR": str(work / "cache/pip"), "XDG_CACHE_HOME": str(work / "cache"),
                "MPLCONFIGDIR": str(work / "cache/matplotlib"), "TORCH_EXTENSIONS_DIR": str(work / "torch-extensions")})
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    return env, temp


def validate_sharpness(record):
    cmd = record["command"]
    folder = Path(cmd[cmd.index("--run-dir") + 1])
    config = json.loads((folder / "resolved_config.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    if config != record["config"] or status.get("status") != "completed":
        raise ValueError("Sharpness requires completed training with the selected configuration")
    kind = "x" if config["optimizer"]["name"] in {"SGDScheduleFree", "AdamWScheduleFreePaper"} else "last"
    target = Path(cmd[cmd.index("--out") + 1]) / record["run_id"] / (kind + "_sharpness_rel.json")
    if target.exists():
        raise FileExistsError(f"Sharpness result already exists; validate/reuse it or choose a new --out: {target}")


def main():
    args = parser().parse_args()
    project_name, scopes, default_scope = PROJECTS[args.experiment]
    args.scope = args.scope or default_scope
    if args.scope not in scopes:
        raise ValueError(f"This experiment supports scopes: {', '.join(scopes)}")
    project = ROOT / args.experiment / project_name
    rows = [] if args.action == "generate" else read_rows(project, args.scope)
    if args.action == "list":
        print("scope_index\tnative_index\trun_id")
        for i, row in enumerate(rows):
            print(f"{i}\t{row['index']}\t{row['run_id']}")
        return 0
    records = plans(args, project, rows)
    skipped = []
    if getattr(args, "completed_only", False):
        if not args.all:
            raise ValueError("--completed-only requires --all")
        completed = []
        for record in records:
            if args.action == "sharpness":
                command = record["command"]
                folder = Path(command[command.index("--run-dir") + 1])
            else:
                folder = project / "runs/production" / record["run_id"]
            status_file = folder / "status.json"
            state = json.loads(status_file.read_text()).get("status") if status_file.exists() else "missing"
            if state == "completed":
                completed.append(record)
            else:
                skipped.append({"run_id": record["run_id"], "training_status": state})
        records = completed
    env, temp = environment(project)
    if args.dry_run:
        print(json.dumps({"experiment": args.experiment, "scope": args.scope, "cwd": str(project),
                          "dry_run": True, "skipped": skipped,
                          "commands": [{k: v for k, v in r.items() if k != "config"} for r in records]}, indent=2))
        return 0
    if not records:
        print(json.dumps({"attempted": 0, "skipped": skipped, "error": "No completed training settings selected"}, indent=2))
        return 2
    if sys.version_info[:2] != (3, 10):
        raise ValueError("Use the Python 3.10.16 environment created by install.sh")
    if len(str(temp / "pymp-12345678/listener-12345678").encode()) >= 108:
        raise ValueError("Temporary path exceeds the DataLoader IPC limit; set EXPERIMENT_TMPDIR to a shorter project-owned directory")
    temp.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, record in enumerate(records):
        print(f"[{i+1}/{len(records)}] {shlex.join(record['command'])}", flush=True)
        try:
            if args.action == "sharpness":
                validate_sharpness(record)
            code = subprocess.call(record["command"], cwd=project, env=env)
        except (OSError, ValueError) as error:
            print(str(error), file=sys.stderr)
            code = 2
        if code:
            failed.append({"run_id": record["run_id"], "exit_code": code})
            if not getattr(args, "keep_going", False):
                break
    if args.action == "generate" and not failed:
        rows = read_rows(project, args.scope)
    print(json.dumps({"scope": args.scope, "selected_settings": len(rows), "attempted": i + 1,
                      "planned": len(records), "skipped": skipped, "failed": failed}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
