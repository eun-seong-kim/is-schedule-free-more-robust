"""Synthetic runner integration: no real dataset, network or Slurm submission."""
import copy
import json
import signal
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from sfh import train
from sfh.config import config_hash, load_experiment, resolve_config
from sfh.evaluation import evaluation_copy

ROOT = Path(__file__).resolve().parents[1]
METHODS = [("cifar10_wrn16_8", "sgd_sf"), ("cifar10_wrn16_8", "sgd_linear"),
           ("cifar10_wrn16_8", "sgd_cosine"), ("iwslt14_lstm", "adamw_sf"),
           ("iwslt14_lstm", "adamw_linear"), ("iwslt14_lstm", "adamw_cosine")]


class ToyTranslation(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(4, 4)
        self.dropout = torch.nn.Dropout(.3)
        self.output = torch.nn.Linear(4, 4)

    def forward(self, src_tokens, src_lengths, prev_output_tokens):
        return (self.output(self.dropout(self.embedding(prev_output_tokens))),)


class SyntheticBundle:
    dataset_manifest_hash = "synthetic-corpus"
    batch_manifest_hash = "synthetic-1.5-epoch-batch-plan"
    total_updates = 7
    train_batches = [[[0], [1], [2]], [[0], [1], [2], [3]]]
    full_epoch_batch_counts = [3, 8]
    validation_interval_updates = 3
    task = None
    target_dictionary = SimpleNamespace(pad=lambda: 0)

    def __init__(self, config, handlers, interrupt):
        self.config, self.handlers, self.interrupt = config, handlers, interrupt

    def train_loader(self, epoch, start_batch=0):
        for bi in range(start_batch, len(self.train_batches[epoch])):
            if self.interrupt and epoch == 1 and bi == 0:
                self.handlers[signal.SIGUSR1](signal.SIGUSR1, None)
                self.interrupt = False
            if self.config["task"] == "image_classification":
                yield {"input": torch.full((2, 4), .1 + epoch + bi / 10),
                       "target": torch.tensor([0, 1])}
            else:
                yield {"net_input": {"src_tokens": torch.tensor([[1, 2, 1], [2, 1, 0]]),
                                     "src_lengths": torch.tensor([3, 2]),
                                     "prev_output_tokens": torch.tensor([[1, 1, 2], [2, 1, 1]])},
                       "target": torch.tensor([[1, 2, 0], [2, 1, 2]])}

    def train_batch_metadata(self, epoch, bi):
        return {"synthetic_fixture": True, "epoch": epoch, "batch": bi}


def _compare(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _compare(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            _compare(left, right)
    else:
        assert a == b


@pytest.mark.parametrize("workload,method", METHODS)
def test_synthetic_runner_partial_epoch_resume_and_validation_grid(tmp_path, monkeypatch, workload, method):
    cfg = resolve_config(load_experiment(ROOT / "experiment.yaml"), workload, method)
    cfg["runtime"] = {**cfg["runtime"], "device": "cpu", "num_workers": 0}
    cfg["training"]["target_epochs"] = 1.5
    # Explicit small synthetic schedule; never changes the production YAML/manifest.
    cfg["schedule"].pop("warmup_fraction", None)
    cfg["schedule"]["warmup_updates"] = 2
    row = {"index": 0, "run_id": "synthetic-" + method, "workload": workload, "method": method,
           "config_hash": config_hash(cfg), "resolved_config": cfg, "batch_condition": {"k": 1}}
    handlers = {}
    def register(sig, handler):
        old = handlers.get(sig, signal.SIG_DFL)
        handlers[sig] = handler
        return old
    monkeypatch.setattr(train.signal, "signal", register)
    monkeypatch.setattr(train, "build_model", lambda c, b:
                        torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(.3), torch.nn.Linear(4, 2))
                        if c["task"] == "image_classification" else ToyTranslation())
    monkeypatch.setattr(train, "capture_provenance", lambda *a, **k: {"fixture": "synthetic", "slurm": {}})
    monkeypatch.setattr(train, "model_provenance", lambda c: {"fixture": True})
    def evaluate(model, optimizer, config, bundle, device, **kwargs):
        with evaluation_copy(model, optimizer) as (emodel, _):
            state = {k: v.detach().cpu().clone() for k, v in emodel.state_dict().items()}
        metrics = {"accuracy": 50.0} if config["task"] == "image_classification" else {"token_nll": 1.0}
        return metrics, {"model": state, "metrics": metrics, "fixture": True}
    monkeypatch.setattr(train, "evaluate", evaluate)
    interrupt = {"value": False}
    monkeypatch.setattr(train, "load_bundle", lambda c, root, **kw: SyntheticBundle(c, handlers, interrupt["value"]))
    common = {"project_root": ROOT, "data_root": tmp_path / "assets"}
    first = train.run(row, output_root=tmp_path / "continuous", **common)
    assert first["status"] == "completed" and first["position"]["update"] == 7
    assert first["position"]["epochs_consumed"] == 1.5
    directory = tmp_path / "continuous" / "production" / row["run_id"]
    validations = [json.loads(s) for s in (directory / "validation.jsonl").read_text().splitlines()]
    assert [r["update"] for r in validations] == [3, 6, 7]
    assert len((directory / "updates.jsonl").read_text().splitlines()) == 7
    interrupt["value"] = True
    stopped = train.run(row, output_root=tmp_path / "resumed", **common)
    assert stopped["status"] == "interrupted"
    resume_dir = tmp_path / "resumed" / "production" / row["run_id"]
    saved = torch.load(resume_dir / "resume.pt", weights_only=False)
    assert saved["position"]["update"] == 3
    original_status = (resume_dir / "status.json").read_bytes()
    with pytest.raises(RuntimeError, match="explicit --resume"):
        train.run(row, output_root=tmp_path / "resumed", **common)
    assert (resume_dir / "status.json").read_bytes() == original_status
    interrupt["value"] = False
    final = train.run(row, output_root=tmp_path / "resumed", resume=resume_dir / "resume.pt", **common)
    assert final["status"] == "completed"
    continuous = torch.load(directory / "final.pt", weights_only=False)
    resumed = torch.load(resume_dir / "final.pt", weights_only=False)
    for field in ("model", "optimizer", "scheduler", "position"):
        _compare(continuous[field], resumed[field])
    assert final["training_statistics"]["processed_examples"] == 14
    if cfg["task"] == "text_translation":
        assert final["training_statistics"]["processed_target_tokens"] == 35
    assert train.run(row, output_root=tmp_path / "resumed", **common)["status"] == "completed"


def test_failure_categories():
    assert train.failure_category(train.NumericalFailure("nonfinite")) == "numerical_failure"
    assert train.failure_category(torch.cuda.OutOfMemoryError("OOM")) == "resource_failure"
    assert train.failure_category(OSError("storage")) == "infrastructure_failure"
