"""Single manifest-row runner. No automatic recovery, tuning, or Slurm submission."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback
import torch
import torch.nn.functional as F
from .checkpoint import (atomic_json, atomic_torch_save, isolated_rng, seed_rng,
                         save_checkpoint, load_checkpoint)
from .config import canonical_json
from .data import load_bundle
from .models import build_model, model_provenance
from .optim import build_optimizer, is_schedule_free
from .evaluation import (evaluation_copy, recalibrate_batchnorm, image_metrics,
                         translation_metrics, translation_loss)
from .provenance import capture_provenance, file_sha256


class NumericalFailure(RuntimeError):
    pass


@contextlib.contextmanager
def exclusive_lock(path, *, timeout=0.0, poll_interval=0.2):
    # A run lock must reject duplicate training immediately. A shared initial-state
    # cache instead permits independent runs to wait briefly for its current reader/writer.
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("Lock timeout must be finite and nonnegative")
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("Lock poll interval must be finite and positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if timeout == 0:
                    raise RuntimeError(f"Another process owns {path}") from None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out after {timeout:g}s waiting for shared file lock {path}") from None
                # This never signals the owner or removes/replaces its lock file.
                time.sleep(min(poll_interval, remaining))
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def configure_runtime(cfg):
    rt = cfg["runtime"]
    if rt["precision"] != "float32" or not rt["deterministic"] or rt["tf32"]:
        raise ValueError("This runner requires deterministic FP32 with TF32 disabled")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Native PyTorch LSTM uses the deterministic cuBLAS path. No warn_only fallback.
    if cfg["task"] == "text_translation":
        torch.backends.cudnn.enabled = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no implicit CPU fallback")
    return device


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(to_device(v, device) for v in value)
    return value


def initialize_model(cfg, bundle, asset_root, device):
    # Init seed and state are independent of sampler, augmentation, dropout and eval.
    identity = {"workload": cfg["workload"], "seed": cfg["seed"],
                "model": cfg["model"], "dataset_manifest_hash": bundle.dataset_manifest_hash}
    key = digest(identity)
    path = Path(asset_root) / cfg["workload"] / f"initial-{key}.pt"
    with exclusive_lock(path.with_suffix(".lock"), timeout=120.0), isolated_rng():
        seed_rng(cfg["seed"])
        model = build_model(cfg, bundle).float()
        if path.exists():
            init = torch.load(path, map_location="cpu", weights_only=False)
            if init["identity"] != identity:
                raise RuntimeError("Initial model identity mismatch")
            model.load_state_dict(init["model"], strict=True)
        else:
            atomic_torch_save({"identity": identity, "model": model.state_dict(),
                               "architecture": str(model)}, path)
    return model.to(device), path


def evaluate(model, optimizer, cfg, bundle, device, split="valid", max_batches=None):
    from itertools import islice
    with evaluation_copy(model, optimizer) as (emodel, _):
        if cfg["task"] == "image_classification":
            bn = cfg["evaluation"]["batchnorm"]
            recalibrate_batchnorm(emodel,
                (to_device(b, device) for b in bundle.bn_batches()),
                forward=lambda m, b: m(b["input"]),
                expected_batches=bn["batches"], expected_batch_size=bn["batch_size"])
        batches = bundle.eval_batches(split)
        if max_batches is not None:
            batches = islice(batches, max_batches)
        if cfg["task"] == "image_classification":
            metrics = image_metrics(emodel, batches, device)
        else:
            metrics = translation_metrics(emodel, bundle.task, batches, cfg["evaluation"]["translation"], device,
                                          compute_bleu=True)
        for value in metrics.values():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise NumericalFailure("Nonfinite validation metric")
        estate = {"model": {k: v.detach().cpu().clone() for k, v in emodel.state_dict().items()},
                  "parameter_location": "x" if is_schedule_free(optimizer) else "iterate",
                  "batchnorm": "training-only recalibrated" if cfg["task"] == "image_classification" else None,
                  "split": split, "metrics": metrics}
    return metrics, estate


def verify_completion(folder, row, dataset_hash, provenance_hash, total_updates=None):
    path = Path(folder) / "status.json"
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    if status.get("status") != "completed":
        return False
    if status.get("namespace") != "production" or status.get("run_id") != row["run_id"]:
        raise RuntimeError("Completed status identity or namespace mismatch")
    total = status.get("production_total_updates")
    if type(total) is not int or total <= 0 or status.get("position", {}).get("update") != total:
        raise RuntimeError("Completed status does not reach its production budget")
    if total_updates is not None and total != total_updates:
        raise RuntimeError("Completed budget differs from prepared production batches")
    expected = {"config_hash": row["config_hash"], "dataset_manifest_hash": dataset_hash,
                "provenance_hash": provenance_hash}
    if any(status.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Completed run provenance differs; refusing reuse/overwrite")
    for name, checksum in status.get("artifacts", {}).items():
        file = Path(folder) / name
        if not file.is_file() or file_sha256(file) != checksum:
            raise RuntimeError(f"Completed artifact invalid: {file}")
    if not {"final.pt", "final_eval.pt", "provenance.json", "resolved_config.json"}.issubset(status.get("artifacts", {})):
        raise RuntimeError("Completed run lacks required artifacts")
    for name, expected_hash in (("resolved_config.json", row["config_hash"]),
                                ("provenance.json", provenance_hash)):
        if digest(json.loads((Path(folder) / name).read_text())) != expected_hash:
            raise RuntimeError(f"Completed content identity mismatch: {name}")
    primary = "accuracy" if row["resolved_config"]["task"] == "image_classification" else "token_nll"
    metric = status.get("final_metrics", {}).get(primary)
    if isinstance(metric, bool) or not isinstance(metric, (int, float)) or not math.isfinite(metric):
        raise RuntimeError("Completed final validation metric is invalid")
    return True


def _run_impl(row, *, project_root, data_root, output_root, resume=None, smoke_updates=None,
        smoke_eval_batches=2, experiment_path=None):
    cfg = row["resolved_config"]
    if digest(cfg) != row["config_hash"] or any(row[k] != cfg[k] for k in ("workload", "method")):
        raise RuntimeError("Applied configuration does not match manifest identity")
    device = configure_runtime(cfg)
    bundle = load_bundle(cfg, Path(data_root))
    total = bundle.total_updates  # Full production manifest, including for smoke.
    if smoke_updates is not None and not 0 < smoke_updates <= total:
        raise ValueError("Smoke prefix must be in [1, production T]")
    if smoke_eval_batches <= 0:
        raise ValueError("Smoke evaluation needs at least one validation batch")
    namespace = "smoke" if smoke_updates is not None else "production"
    folder = Path(output_root) / namespace / row["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(folder / ".run.lock"):
        model, init_path = initialize_model(cfg, bundle, Path(data_root) / "initial_states", device)
        optimizer, schedule = build_optimizer(model, cfg, total)
        if is_schedule_free(optimizer):
            optimizer.train()
        provenance = capture_provenance(Path(project_root), optimizer=optimizer)
        scheduler_observation = provenance.pop("slurm", {})
        provenance["initial_state_sha256"] = file_sha256(init_path)
        provenance["dataset_manifest_hash"] = bundle.dataset_manifest_hash
        provenance["model"] = model_provenance(cfg)
        provenance["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        prov_hash = digest(provenance)
        if namespace == "production" and verify_completion(folder, row, bundle.dataset_manifest_hash, prov_hash, total):
            print(f"Verified completed run reused: {row['run_id']}", flush=True)
            return json.loads((folder / "status.json").read_text())
        status_path = folder / "status.json"
        prior = json.loads(status_path.read_text()) if status_path.exists() else None
        if prior and resume is None:
            raise RuntimeError("Existing incomplete/smoke run requires explicit --resume; no overwrite")
        if prior and prior.get("status") == "numerical_failure":
            raise RuntimeError("Numerical failure is terminal; no implicit optimizer reset/recovery")
        base = {"run_id": row["run_id"], "config_hash": row["config_hash"],
                "dataset_manifest_hash": bundle.dataset_manifest_hash, "provenance_hash": prov_hash,
                "namespace": namespace, "production_total_updates": total,
                "warmup_updates": schedule.warmup_updates,
                "smoke_prefix_updates": smoke_updates, "seed": cfg["seed"]}
        base["scheduler_observation"] = scheduler_observation
        if prior:
            for key in ("config_hash", "dataset_manifest_hash", "provenance_hash", "namespace", "smoke_prefix_updates"):
                if prior.get(key) != base[key]:
                    raise RuntimeError(f"Existing run {key} mismatch")
        atomic_json(provenance, folder / "provenance.json")
        atomic_json(cfg, folder / "resolved_config.json")
        atomic_json(row, folder / "run_manifest_row.json")
        if experiment_path is not None:
            source = Path(experiment_path).read_bytes()
            if (folder / "experiment.yaml").exists() and (folder / "experiment.yaml").read_bytes() != source:
                raise RuntimeError("Original experiment YAML changed during existing run")
            (folder / "experiment.yaml").write_bytes(source)
        seed_rng(int(digest({"domain": "training_dropout", "seed": cfg["seed"]})[:8], 16))
        model.train()
        position = {"epoch": 0, "batch": 0, "update": 0}
        execution_context = {"run_id": row["run_id"], "namespace": namespace,
                             "smoke_prefix_updates": smoke_updates,
                             "output_directory": str(folder.resolve())}
        loaded = None
        best = None
        accumulated_runtime = 0.0
        if resume:
            loaded = load_checkpoint(resume, model, optimizer, schedule,
                config_hash=row["config_hash"], dataset_manifest_hash=bundle.dataset_manifest_hash,
                provenance_hash=prov_hash, map_location=device, execution_context=execution_context)
            position, best = loaded["position"], loaded["best_metric"]
            accumulated_runtime = loaded["runtime_seconds"]
        stop = {"requested": False}
        def on_signal(signum, frame):
            stop["requested"] = True
        handlers = {}
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            handlers[sig] = signal.signal(sig, on_signal)
        started = time.monotonic()
        def checkpoint(name="resume.pt"):
            audit_logs = {}
            for logname, stream in (("updates.jsonl", updates), ("validation.jsonl", validations)):
                stream.flush()
                os.fsync(stream.fileno())
                audit_logs[logname] = {"bytes": (folder / logname).stat().st_size,
                                       "sha256": file_sha256(folder / logname)}
            save_checkpoint(folder / name, model, optimizer, schedule, position=position.copy(),
                config_hash=row["config_hash"], dataset_manifest_hash=bundle.dataset_manifest_hash,
                provenance_hash=prov_hash, resolved_config=cfg, best_metric=best,
                runtime_seconds=accumulated_runtime + time.monotonic() - started,
                execution_context=execution_context, audit_logs=audit_logs)
        atomic_json({**base, "status": "running", "position": position}, status_path)
        try:
            # Commit offsets/checksums survive even a partial JSON write after the saved checkpoint.
            if loaded is not None:
                audit = loaded.get("audit_logs")
                if not isinstance(audit, dict) or set(audit) != {"updates.jsonl", "validation.jsonl"}:
                    raise RuntimeError("Resume checkpoint lacks committed audit-log provenance")
                for logname, expected in audit.items():
                    logfile = folder / logname
                    with logfile.open("r+b") as stream:
                        prefix = stream.read(expected["bytes"])
                        if len(prefix) != expected["bytes"] or hashlib.sha256(prefix).hexdigest() != expected["sha256"]:
                            raise RuntimeError(f"Missing or changed committed audit history: {logname}")
                        stream.truncate(expected["bytes"])
                        stream.flush()
                        os.fsync(stream.fileno())
            elif any((folder / n).exists() for n in ("updates.jsonl", "validation.jsonl")):
                raise RuntimeError("Unowned existing training logs cannot be overwritten")
            with (folder / "updates.jsonl").open("a", buffering=1) as updates, (folder / "validation.jsonl").open("a", buffering=1) as validations:
                final_metrics = None
                if position["update"] == total:
                    final_metrics, estate = evaluate(model, optimizer, cfg, bundle, device)
                    atomic_torch_save(estate, folder / "final_eval.pt")
                for epoch in range(position["epoch"], cfg["training"]["epochs"]):
                    first = position["batch"] if epoch == position["epoch"] else 0
                    for bi, cpu_batch in enumerate(bundle.train_loader(epoch, start_batch=first), start=first):
                        if smoke_updates is not None and position["update"] >= smoke_updates:
                            break
                        if stop["requested"]:
                            checkpoint()
                            atomic_json({**base, "status": "interrupted", "position": position}, status_path)
                            return {**base, "status": "interrupted"}
                        batch = to_device(cpu_batch, device)
                        t = position["update"] + 1
                        optimizer.zero_grad(set_to_none=True)
                        lr_log = schedule.before_update(t)
                        if cfg["task"] == "image_classification":
                            logits = model(batch["input"])
                            loss = F.cross_entropy(logits, batch["target"], label_smoothing=cfg["loss"]["label_smoothing"])
                            count = int(batch["target"].numel())
                        else:
                            output = model(**batch["net_input"])
                            loss, nll, count = translation_loss(output[0], batch["target"],
                                bundle.target_dictionary.pad(), cfg["loss"]["label_smoothing"])
                            count = int(count.item())
                        if not torch.isfinite(loss):
                            raise NumericalFailure(f"Nonfinite loss before update {t}")
                        loss.backward()
                        norm2 = torch.zeros((), device=device, dtype=torch.float64)
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                if not torch.isfinite(parameter.grad).all():
                                    raise NumericalFailure(f"Nonfinite gradient at update {t}")
                                norm2 += parameter.grad.detach().double().square().sum()
                        grad_norm = float(norm2.sqrt())
                        optimizer.step()
                        for parameter in model.parameters():
                            if not torch.isfinite(parameter).all():
                                raise NumericalFailure(f"Nonfinite parameter after update {t}")
                        position = {"epoch": epoch, "batch": bi + 1, "update": t}
                        record = {"update": t, "epoch": epoch + 1, "batch": bi,
                                  "loss": float(loss.detach()), "gradient_norm": grad_norm,
                                  "count": count, **lr_log}
                        if cfg["task"] == "text_translation":
                            record["token_nll"] = float(nll.detach()) / count
                        updates.write(json.dumps(record, allow_nan=False) + "\n")
                    if smoke_updates is not None and position["update"] >= smoke_updates:
                        break
                    position = {"epoch": epoch + 1, "batch": 0, "update": position["update"]}
                    if (epoch + 1) % cfg["evaluation"]["every_epochs"] == 0 or position["update"] == total:
                        final_metrics, estate = evaluate(model, optimizer, cfg, bundle, device)
                        metric = final_metrics["accuracy"] if cfg["task"] == "image_classification" else -final_metrics["token_nll"]
                        validations.write(json.dumps({"epoch": epoch + 1, "update": position["update"], **final_metrics}, allow_nan=False) + "\n")
                        atomic_torch_save(estate, folder / "latest_eval.pt")
                        if best is None or metric > best:
                            best = metric
                            atomic_torch_save(estate, folder / "best_validation_eval.pt")
                            checkpoint("best_validation.pt")
                    checkpoint()
                if smoke_updates is not None:
                    metrics, estate = evaluate(model, optimizer, cfg, bundle, device, max_batches=smoke_eval_batches)
                    atomic_torch_save(estate, folder / "smoke_eval.pt")
                    checkpoint()
                    result = {**base, "status": "smoke_complete", "position": position,
                              "smoke_validation_batches": smoke_eval_batches, "smoke_metrics": metrics}
                else:
                    if position["update"] != total:
                        raise RuntimeError("Incomplete production budget cannot be completed")
                    if final_metrics is None:
                        final_metrics, estate = evaluate(model, optimizer, cfg, bundle, device)
                    atomic_torch_save(estate, folder / "final_eval.pt")
                    checkpoint("final.pt")
                    artifacts = {name: file_sha256(folder / name) for name in
                        ("final.pt", "final_eval.pt", "provenance.json", "resolved_config.json",
                         "experiment.yaml", "run_manifest_row.json", "updates.jsonl", "validation.jsonl")
                        if (folder / name).is_file()}
                    result = {**base, "status": "completed", "position": position,
                              "final_metrics": final_metrics, "artifacts": artifacts,
                              "final_checkpoint_sha256": artifacts["final.pt"]}
                result["runtime_seconds"] = accumulated_runtime + time.monotonic() - started
                atomic_json(result, status_path)
                return result
        except BaseException as error:
            state = "numerical_failure" if isinstance(error, (NumericalFailure, FloatingPointError)) else "infrastructure_failure"
            atomic_json({**base, "status": state, "position": position,
                         "error": repr(error), "traceback": traceback.format_exc(),
                         "runtime_seconds": accumulated_runtime + time.monotonic() - started}, status_path)
            raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def run(row, *, project_root, data_root, output_root, resume=None, smoke_updates=None,
        smoke_eval_batches=2, experiment_path=None):
    """Record startup failures too, without mutating a concurrently owned/completed run."""
    try:
        return _run_impl(row, project_root=project_root, data_root=data_root,
            output_root=output_root, resume=resume, smoke_updates=smoke_updates,
            smoke_eval_batches=smoke_eval_batches, experiment_path=experiment_path)
    except BaseException as error:
        folder = Path(output_root) / ("smoke" if smoke_updates is not None else "production") / row["run_id"]
        try:
            with exclusive_lock(folder / ".run.lock"):
                path = folder / "status.json"
                existing = json.loads(path.read_text()) if path.exists() else {}
                if existing.get("status") not in {"completed", "numerical_failure", "infrastructure_failure"}:
                    state = "numerical_failure" if isinstance(error, (NumericalFailure, FloatingPointError)) else "infrastructure_failure"
                    atomic_json({**existing, "run_id": row["run_id"], "config_hash": row["config_hash"],
                        "namespace": "smoke" if smoke_updates is not None else "production",
                        "smoke_prefix_updates": smoke_updates, "status": state,
                        "error": repr(error), "traceback": traceback.format_exc(),
                        "failure_phase": "startup_or_resume"}, path)
        except Exception:
            # A different live owner, or failed output storage, must remain untouched.
            pass
        raise
