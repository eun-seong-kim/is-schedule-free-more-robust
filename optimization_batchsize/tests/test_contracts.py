"""Synthetic optimizer/evaluation/resume contracts; never downloads or uses real data."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sfh.config import config_hash, load_experiment, resolve_config
from sfh.manifest import generate_rows
from sfh.optim import build_optimizer, is_schedule_free, warmup_updates
from sfh.evaluation import (evaluation_copy, fairseq_bits_to_nats, recalibrate_batchnorm,
                            rng_state, translation_loss, translation_metrics)
from sfh.checkpoint import load_checkpoint, save_checkpoint, seed_rng

ROOT = Path(__file__).resolve().parents[1]
METHODS = [("cifar10_wrn16_8", "sgd_sf"), ("cifar10_wrn16_8", "sgd_linear"),
           ("cifar10_wrn16_8", "sgd_cosine"), ("iwslt14_lstm", "adamw_sf"),
           ("iwslt14_lstm", "adamw_linear"), ("iwslt14_lstm", "adamw_cosine")]


def _resolved(workload, method, k=1.0):
    return resolve_config(load_experiment(ROOT / "experiment.yaml"), workload, method, k=k)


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


def test_every_condition_reaches_optimizer_with_lr_scaled_exactly_once():
    experiment = load_experiment(ROOT / "experiment.yaml")
    for row in generate_rows(experiment):
        config = row["resolved_config"]
        condition = row["batch_condition"]
        optimizer, schedule = build_optimizer(torch.nn.Linear(2, 1), config, 10000)
        group, values = optimizer.param_groups[0], config["optimizer"]
        assert group["lr"] == values["lr"]
        assert group["lr"] == condition["baseline_lr"] * math.sqrt(condition["k"])
        assert group["weight_decay"] == values["weight_decay"]
        actual_beta1 = group["betas"][0] if "betas" in group else group["momentum"]
        assert actual_beta1 == values["beta1"]
        assert optimizer.__class__.__name__ == values["name"]
        if "betas" in group:
            assert group["betas"][1] == values["beta2"]
        assert schedule.total_updates == 10000  # Synthetic scheduler fixture only.


@pytest.mark.parametrize("workload,method", METHODS)
def test_real_optimizer_arguments_and_one_based_schedule(workload, method):
    config = _resolved(workload, method)
    total = 10000  # Explicit synthetic budget, never a production update estimate.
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
                assert log["paper_internal_bias_correction_factor"] == pytest.approx(math.sqrt(1 - expected["beta2"] ** t))
            assert group["scheduled_lr"] == pytest.approx(effective)
            assert log["external_lr_factor"] == 1.0
    assert schedule.total_updates == total and schedule.warmup > 3


def test_warmup_ceil_boundaries_and_invalid_update_units():
    schedule_config = _resolved("cifar10_wrn16_8", "sgd_linear")["schedule"]
    assert warmup_updates(schedule_config, 21) == 2
    assert warmup_updates(schedule_config, 20) == 1
    assert warmup_updates({"warmup_fraction": .07}, 100) == 7
    for invalid in (0, -1, 20.5, True):
        with pytest.raises(ValueError):
            warmup_updates(schedule_config, invalid)
    with pytest.raises(ValueError):
        warmup_updates({"warmup_updates": 4}, 4)
    with pytest.raises(ValueError):
        warmup_updates({"warmup_updates": 1.5}, 20)
    with pytest.raises(ValueError):
        warmup_updates({"warmup_fraction": .05, "warmup_updates": 1}, 20)


@pytest.mark.parametrize("method", ["sgd_linear", "sgd_cosine"])
def test_lr_applied_before_boundary_and_last_update(method):
    config = _resolved("cifar10_wrn16_8", method)
    model = torch.nn.Linear(1, 1)
    optimizer, schedule = build_optimizer(model, config, 21)
    assert schedule.nominal_factor(1) == .5
    assert schedule.nominal_factor(2) == 1.0
    assert 0 < schedule.nominal_factor(3) < 1.0
    for t in range(1, 22):
        schedule.before_update(t)
        expected = config["optimizer"]["lr"] * schedule.nominal_factor(t)
        assert optimizer.param_groups[0]["lr"] == expected
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        before = copy.deepcopy(model.state_dict())
        optimizer.step()
        if t == 21:
            assert expected == 0.0
            _same(model.state_dict(), before)


@pytest.mark.parametrize("workload,method", [("cifar10_wrn16_8", "sgd_sf"), ("iwslt14_lstm", "adamw_sf")])
def test_sf_y_training_x_evaluation_never_changes_live_state(workload, method):
    config = _resolved(workload, method)
    model = torch.nn.Linear(2, 1)
    optimizer, schedule = build_optimizer(model, config, 10000)
    for t in range(1, 4):
        schedule.before_update(t)
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(2, 2)).sum().backward()
        optimizer.step()
    live_state, optimizer_state = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
    before_rng = rng_state()
    with evaluation_copy(model, optimizer) as (evaluated, evaluated_optimizer):
        assert all(g["train_mode"] is False for g in evaluated_optimizer.param_groups)
        assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), evaluated.parameters()))
        for y, x in zip(model.parameters(), evaluated.parameters()):
            beta = config["optimizer"]["beta1"]
            assert torch.equal(x, torch.lerp(y, optimizer.state[y]["z"], 1 - 1 / beta))
        # Deliberately consume all RNG domains; the surrounding context restores them.
        random.random(), np.random.random(), torch.rand(1)
    _same(model.state_dict(), live_state)
    _same(optimizer.state_dict(), optimizer_state)
    _same(rng_state(), before_rng)
    with pytest.raises(ValueError, match="fixture"):
        with evaluation_copy(model, optimizer):
            random.random(), np.random.random(), torch.rand(1)
            raise ValueError("fixture")
    _same(model.state_dict(), live_state)
    _same(optimizer.state_dict(), optimizer_state)
    _same(rng_state(), before_rng)


@pytest.mark.parametrize("k", [.25, 1.0, 4.0])
def test_bn_recalibration_stays_50x128_and_preserves_training_state(k):
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Dropout(.5), torch.nn.Linear(3, 2))
    optimizer, _ = build_optimizer(model, _resolved("cifar10_wrn16_8", "sgd_linear", k), 10000)
    model.train()
    before_model, before_optimizer, before_rng = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()), rng_state()
    with evaluation_copy(model, optimizer) as (evaluated, _):
        batches = [{"input": torch.full((128, 3), float(i)), "target": torch.zeros(128, dtype=torch.long)} for i in range(50)]
        recalibrate_batchnorm(evaluated, batches)
        assert not evaluated[1].training
        assert evaluated[0].num_batches_tracked.item() == 50
        assert torch.allclose(evaluated[0].running_mean, torch.full((3,), 24.5), atol=1e-5, rtol=0)
        assert not evaluated.training
        assert not torch.equal(evaluated[0].running_mean, model[0].running_mean)
    assert model.training and model[1].training
    _same(model.state_dict(), before_model)
    _same(optimizer.state_dict(), before_optimizer)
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


def test_translation_nll_aggregates_sums_and_token_counts_not_batch_means():
    class ForwardLogits(torch.nn.Module):
        def forward(self, values):
            return values
    probabilities = torch.tensor([.1, .8, .1])
    first = {"net_input": {"values": probabilities.log().repeat(2, 2, 1)}, "target": torch.tensor([[1, 1], [0, 0]])}
    second = {"net_input": {"values": probabilities.log().reshape(1, 1, 3)}, "target": torch.tensor([[2]])}
    task = SimpleNamespace(target_dictionary=SimpleNamespace(pad=lambda: 0))
    config = _resolved("iwslt14_lstm", "adamw_linear")["evaluation"]["translation"]
    metrics = translation_metrics(ForwardLogits(), task, [first, second], config, "cpu", compute_bleu=False)
    expected_sum = -2 * math.log(.8) - math.log(.1)
    assert metrics["target_tokens"] == 3
    assert metrics["nll_sum_nats"] == pytest.approx(expected_sum)
    assert metrics["token_nll"] == pytest.approx(expected_sum / 3)
    assert metrics["nll_unit"] == "nats"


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
def test_checkpoint_resume_next_step_matches_continuous_execution(tmp_path, workload, method):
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
    hashes = {"config_hash": config_hash(config), "dataset_manifest_hash": "fixture-corpus",
              "batch_manifest_hash": "fixture-batch-plan", "provenance_hash": "fixture-source"}
    save_checkpoint(path, continuous, opt1, sched1, position={"epoch": 0, "batch": 2, "update": 2},
                    resolved_config=config, **hashes)
    uninterrupted_loss = _step(continuous, opt1, sched1, 3)
    final_rng = rng_state()
    resumed = _toy_model()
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
                            position={"epoch": 0, "batch": 3, "update": 3}, resolved_config=config, **hashes)
