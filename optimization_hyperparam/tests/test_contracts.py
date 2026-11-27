"""Small correctness fixtures. These are provided for later allocation-only execution.

No fixture downloads data, evaluates official test data, or submits Slurm jobs.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from sfh.config import config_hash, load_experiment, resolve_config
from sfh.manifest import generate_rows, select_run, validate_manifest, write_manifest
from sfh.optim import build_optimizer, is_schedule_free, warmup_updates
from sfh.evaluation import (evaluation_copy, fairseq_bits_to_nats, recalibrate_batchnorm,
                            rng_state, translation_loss)
from sfh.checkpoint import load_checkpoint, save_checkpoint, seed_rng


ROOT = Path(__file__).resolve().parents[1]
METHODS = [("cifar10_wrn16_8", "sgd_sf"), ("cifar10_wrn16_8", "sgd_linear"),
           ("cifar10_wrn16_8", "sgd_cosine"), ("iwslt14_lstm", "adamw_sf"),
           ("iwslt14_lstm", "adamw_linear"), ("iwslt14_lstm", "adamw_cosine")]


def _resolved(workload, method):
    return resolve_config(load_experiment(ROOT / "experiment.yaml"), workload, method)


def _same(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _same(a, b)
    else:
        assert left == right


def test_current_manifest_contract():
    experiment = load_experiment(ROOT / "experiment.yaml")
    rows = generate_rows(experiment)
    # This is a fixture assertion for the supplied experiment, never a generator rule.
    assert len(rows) == 78
    assert [row["index"] for row in rows] == list(range(78))
    assert len({row["run_id"] for row in rows}) == 78
    assert len({row["config_hash"] for row in rows}) == 78
    assert {row["workload"] for row in rows} == {w for w, _ in METHODS}
    for workload, method in METHODS:
        group = [r for r in rows if r["workload"] == workload and r["method"] == method]
        assert len(group) == 13
        centers = [r for r in group if len(r["sweep_memberships"]) == 3]
        assert len(centers) == 1
        assert all(m["is_center"] for m in centers[0]["sweep_memberships"])
        assert {m["axis"] for m in centers[0]["sweep_memberships"]} == {"lr", "weight_decay", "beta1"}
        center = resolve_config(experiment, workload, method)
        assert centers[0]["resolved_config"] == center
        for axis in ("lr", "weight_decay", "beta1"):
            assert len([m for r in group for m in r["sweep_memberships"] if m["axis"] == axis]) == 5
        for row in group:
            assert config_hash(row["resolved_config"]) == row["config_hash"]
            noncenters = [m for m in row["sweep_memberships"] if not m["is_center"]]
            overrides = {noncenters[0]["axis"]: noncenters[0]["value"]} if noncenters else None
            assert row["resolved_config"] == resolve_config(experiment, workload, method, overrides)


def test_manifest_reproducible_identity_and_stale_detection(tmp_path):
    import yaml
    source = tmp_path / "experiment.yaml"
    source.write_text((ROOT / "experiment.yaml").read_text())
    path = tmp_path / "runs.jsonl"
    write_manifest(source, path)
    initial = path.read_bytes()
    write_manifest(source, path)
    assert path.read_bytes() == initial
    validate_manifest(source, path)
    row = select_run(source, path, index=0)
    assert select_run(source, path, run_id=row["run_id"]) == row
    changed = yaml.safe_load(source.read_text())
    changed["workloads"]["cifar10_wrn16_8"]["methods"]["sgd_sf"]["lr"] *= 2
    source.write_text(yaml.safe_dump(changed, sort_keys=False))
    with pytest.raises((ValueError, RuntimeError)):
        select_run(source, path, index=0)


def test_all_oat_values_reach_optimizer_without_lr_compensation():
    experiment = load_experiment(ROOT / "experiment.yaml")
    for row in generate_rows(experiment):
        config = row["resolved_config"]
        optimizer, schedule = build_optimizer(torch.nn.Linear(2, 1), config, 10000)
        group = optimizer.param_groups[0]
        values = config["optimizer"]
        assert group["lr"] == values["lr"]
        assert group["weight_decay"] == values["weight_decay"]
        beta1 = group["betas"][0] if "betas" in group else group["momentum"]
        assert beta1 == values["beta1"]
        center = resolve_config(experiment, row["workload"], row["method"])
        for membership in row["sweep_memberships"]:
            if membership["axis"] == "beta1":
                assert values["lr"] == center["optimizer"]["lr"]
        unit = config["schedule"]
        expected_warmup = math.ceil(unit["warmup_fraction"] * 10000) if "warmup_fraction" in unit else unit["warmup_updates"]
        assert schedule.warmup_updates == expected_warmup


def test_stateless_augmentation_shared_between_methods():
    from types import SimpleNamespace
    from sfh.data import _ImageSamples
    image = np.arange(32 * 32 * 3, dtype=np.uint16).astype(np.uint8).reshape(32, 32, 3)
    raw = SimpleNamespace(data=np.stack([image, image[::-1].copy()]), targets=[0, 1])
    configs = [_resolved("cifar10_wrn16_8", method) for method in ("sgd_sf", "sgd_linear", "sgd_cosine")]
    before_rng = rng_state()
    samples = []
    for config in configs:
        bundle = SimpleNamespace(config=config, raw_train=raw, raw_test=None)
        dataset = _ImageSamples(bundle, "train", epoch=4, augment=True)
        samples.append(dataset[1])
        _same(dataset[1], samples[-1])
    _same(samples[0], samples[1])
    _same(samples[0], samples[2])
    _same(rng_state(), before_rng)


@pytest.mark.parametrize("workload,method", METHODS)
def test_real_optimizer_arguments_and_lr_schedule(workload, method):
    config = _resolved(workload, method)
    total = 10000  # Explicit unit fixture, unrelated to production data update counts.
    model = torch.nn.Linear(3, 2)
    optimizer, schedule = build_optimizer(model, config, total)
    expected = config["optimizer"]
    assert optimizer.__class__.__name__ == expected["name"]
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert {id(p) for p in group["params"]} == {id(p) for p in model.parameters()}
    assert group["weight_decay"] == expected["weight_decay"]
    assert group["foreach"] is False
    if "betas" in group:
        assert group["betas"] == (expected["beta1"], expected["beta2"])
        assert group["eps"] == expected["eps"]
    else:
        assert group["momentum"] == expected["beta1"]
    if expected["name"] == "SGD":
        assert group["nesterov"] is False and group["dampening"] == 0
    if expected["name"] == "AdamW":
        assert group["amsgrad"] is False
    if is_schedule_free(optimizer):
        assert group["warmup_steps"] == schedule.warmup
        assert group["r"] == expected["r"] and group["weight_lr_power"] == expected["weight_lr_power"]
        assert group["train_mode"] is True
    assert schedule.nominal_factor(1) == 1 / schedule.warmup
    assert schedule.nominal_factor(schedule.warmup) == 1.0
    assert schedule.nominal_factor(total) == (1.0 if method.endswith("_sf") else 0.0)
    for t in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        log = schedule.before_update(t)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        assert group["lr"] == expected["lr"] * (1 if is_schedule_free(optimizer) else t / schedule.warmup)
        optimizer.step()
        if is_schedule_free(optimizer):
            effective = expected["lr"] * (t / schedule.warmup)
            if method == "adamw_sf":
                effective *= math.sqrt(1 - expected["beta2"] ** t)
            assert group["scheduled_lr"] == pytest.approx(effective)
            assert log["external_lr_factor"] == 1.0
    assert schedule.total_updates == total and schedule.warmup > 3  # Prefix retains production fixture T/W.


def test_warmup_rounding_and_endpoint_small_fixture():
    config = _resolved("cifar10_wrn16_8", "sgd_linear")
    assert warmup_updates(config["schedule"], 21) == 2
    for method in ("sgd_linear", "sgd_cosine"):
        config = _resolved("cifar10_wrn16_8", method)
        _, schedule = build_optimizer(torch.nn.Linear(1, 1), config, 21)
        assert schedule.nominal_factor(1) == .5
        assert schedule.nominal_factor(2) == 1.0
        assert 0 < schedule.nominal_factor(3) < 1.0
        assert schedule.nominal_factor(21) == 0.0
    with pytest.raises(ValueError):
        warmup_updates({"warmup_updates": 4}, 4)


@pytest.mark.parametrize("workload,method", [("cifar10_wrn16_8", "sgd_sf"), ("iwslt14_lstm", "adamw_sf")])
def test_sf_y_training_x_evaluation_without_live_roundtrip(workload, method):
    config = _resolved(workload, method)
    model = torch.nn.Linear(2, 1)
    optimizer, schedule = build_optimizer(model, config, 10000)
    for t in range(1, 4):
        schedule.before_update(t)
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(2, 2)).sum().backward()
        optimizer.step()
    live_state = copy.deepcopy(model.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    with evaluation_copy(model, optimizer) as (evaluated, evaluated_optimizer):
        assert all(g["train_mode"] is False for g in evaluated_optimizer.param_groups)
        assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), evaluated.parameters()))
        for y, x in zip(model.parameters(), evaluated.parameters()):
            beta = config["optimizer"]["beta1"]
            expected_x = torch.lerp(y, optimizer.state[y]["z"], 1 - 1 / beta)
            assert torch.equal(x, expected_x)
    _same(model.state_dict(), live_state)
    _same(optimizer.state_dict(), optimizer_state)


def test_bn_copy_dropout_disabled_and_rng_preserved():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Dropout(.5), torch.nn.Linear(3, 2))
    optimizer, _ = build_optimizer(model, _resolved("cifar10_wrn16_8", "sgd_linear"), 10000)
    model.train()
    before_model = copy.deepcopy(model.state_dict())
    before_rng = rng_state()
    with evaluation_copy(model, optimizer) as (evaluated, _):
        batches = [(torch.full((128, 3), float(i)), torch.zeros(128, dtype=torch.long)) for i in range(50)]
        recalibrate_batchnorm(evaluated, batches)
        assert not evaluated[1].training
        assert evaluated[0].num_batches_tracked.item() == 50
        assert torch.allclose(evaluated[0].running_mean, torch.full((3,), 24.5), atol=1e-5, rtol=0)
        assert not evaluated.training
        assert not torch.equal(evaluated[0].running_mean, model[0].running_mean)
    assert model.training and model[1].training
    _same(model.state_dict(), before_model)
    _same(rng_state(), before_rng)


def test_raw_nll_padding_nats_and_label_smoothed_separation():
    logits = torch.tensor([[[1.0, 2.0, 0.0], [0.0, 1.0, 2.0], [100.0, -100.0, -100.0]]], requires_grad=True)
    target = torch.tensor([[1, 2, 0]])
    loss, nll_sum, count = translation_loss(logits, target, pad_idx=0, label_smoothing=.1)
    assert count.item() == 2
    expected = 2 * math.log(math.exp(-1) + 1 + math.exp(-2))
    assert nll_sum.item() == pytest.approx(expected)
    assert loss.item() != pytest.approx(nll_sum.item() / count.item())
    loss.backward()
    assert torch.equal(logits.grad[0, 2], torch.zeros(3))
    assert fairseq_bits_to_nats(1.0) == math.log(2)


def _toy_model():
    return torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.Dropout(.3), torch.nn.Linear(5, 2))


def _step(model, optimizer, schedule, t):
    inputs = torch.randn(3, 4) * float(np.random.random() + random.random())
    targets = torch.randn(3, 2)
    optimizer.zero_grad(set_to_none=True)
    schedule.before_update(t)
    loss = torch.nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    optimizer.step()
    return loss.detach().clone()


@pytest.mark.parametrize("workload,method", METHODS)
def test_checkpoint_resume_next_step_matches_uninterrupted(tmp_path, workload, method):
    config = _resolved(workload, method)
    seed_rng(17)
    initial = copy.deepcopy(_toy_model().state_dict())
    continuous = _toy_model()
    continuous.load_state_dict(initial)
    opt1, sched1 = build_optimizer(continuous, config, 10000)
    seed_rng(42)
    for t in (1, 2):
        _step(continuous, opt1, sched1, t)
    path = tmp_path / "train.pt"
    hashes = {"config_hash": config_hash(config), "dataset_manifest_hash": "fixture-dataset", "provenance_hash": "fixture-source"}
    save_checkpoint(path, continuous, opt1, sched1, position={"epoch": 0, "batch": 2, "update": 2},
                    resolved_config=config, **hashes)
    uninterrupted_loss = _step(continuous, opt1, sched1, 3)
    final_rng = rng_state()
    resumed = _toy_model()  # Deliberately consumes RNG before load restores it.
    opt2, sched2 = build_optimizer(resumed, config, 10000)
    saved = load_checkpoint(path, resumed, opt2, sched2, **hashes)
    assert saved["position"]["batch"] == 2
    assert saved["parameter_location"] == ("y" if method.endswith("_sf") else "iterate")
    resumed_loss = _step(resumed, opt2, sched2, 3)
    _same(uninterrupted_loss, resumed_loss)
    _same(continuous.state_dict(), resumed.state_dict())
    _same(opt1.state_dict(), opt2.state_dict())
    _same(sched1.state_dict(), sched2.state_dict())
    _same(final_rng, rng_state())
    with pytest.raises(RuntimeError, match="mismatch"):
        load_checkpoint(path, resumed, opt2, sched2, **{**hashes, "config_hash": "stale"})
    if is_schedule_free(opt2):
        opt2.eval()
        with pytest.raises(RuntimeError, match="y/train"):
            save_checkpoint(tmp_path / "invalid.pt", resumed, opt2, sched2,
                            position=saved["position"], resolved_config=config, **hashes)


def test_smoke_checkpoint_cannot_resume_as_production(tmp_path):
    config = _resolved("cifar10_wrn16_8", "sgd_sf")
    model = _toy_model()
    optimizer, schedule = build_optimizer(model, config, 10000)
    path = tmp_path / "smoke.pt"
    hashes = {"config_hash": config_hash(config), "dataset_manifest_hash": "fixture-data",
              "provenance_hash": "fixture-source"}
    context = {"run_id": "fixture", "namespace": "smoke", "smoke_prefix_updates": 3,
               "output_directory": str(tmp_path)}
    save_checkpoint(path, model, optimizer, schedule, position={"epoch": 0, "batch": 0, "update": 0},
                    resolved_config=config, execution_context=context, **hashes)
    production = {**context, "namespace": "production", "smoke_prefix_updates": None}
    with pytest.raises(RuntimeError, match="namespace"):
        load_checkpoint(path, model, optimizer, schedule, execution_context=production, **hashes)


@pytest.mark.parametrize("method", ["sgd_linear", "sgd_cosine"])
def test_lr_is_applied_before_last_update(method):
    config = _resolved("cifar10_wrn16_8", method)
    model = torch.nn.Linear(1, 1)
    optimizer, schedule = build_optimizer(model, config, 21)
    for t in range(1, 22):
        schedule.before_update(t)
        expected = config["optimizer"]["lr"] * schedule.nominal_factor(t)
        assert optimizer.param_groups[0]["lr"] == expected
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        before = copy.deepcopy(model.state_dict())
        optimizer.step()
        if t == 21:
            assert expected == 0
            _same(model.state_dict(), before)
