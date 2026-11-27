"""Optimizer semantics and one-based update schedules; no implicit Fairseq optimizer."""
from __future__ import annotations

import importlib.metadata
import math
from decimal import Decimal, ROUND_CEILING
from typing import Any

import torch


SF_NAMES = {"SGDScheduleFree", "AdamWScheduleFreePaper"}


def is_schedule_free(optimizer) -> bool:
    return optimizer.__class__.__name__ in SF_NAMES


def warmup_updates(schedule: dict, total_updates: int) -> int:
    if type(total_updates) is not int or total_updates <= 0:
        raise ValueError("Total updates must come from a nonempty prepared batch manifest")
    if ("warmup_fraction" in schedule) == ("warmup_updates" in schedule):
        raise ValueError("Specify exactly one warmup unit")
    if "warmup_fraction" in schedule:
        fraction = schedule["warmup_fraction"]
        if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 <= fraction < 1:
            raise ValueError("Warmup fraction must be finite and in [0,1)")
        # YAML decimal fractions should not gain an update at a binary-float boundary.
        value = int((Decimal(str(fraction)) * total_updates).to_integral_value(rounding=ROUND_CEILING))
    else:
        value = schedule["warmup_updates"]
        if type(value) is not int:
            raise ValueError("Fixed warmup is an integer number of optimizer updates")
    if not 0 <= value < total_updates:
        raise ValueError(f"Production schedule requires 0 <= W < T, received W={value}, T={total_updates}; smoke must preserve production T/W")
    return value


class UpdateSchedule:
    """Set LR immediately before update t=1,...,T. SF warmup lives inside SF."""

    def __init__(self, optimizer, schedule: dict, total_updates: int):
        self.optimizer = optimizer
        self.total_updates = total_updates
        self.warmup = warmup_updates(schedule, self.total_updates)
        self.warmup_updates = self.warmup
        self.name = schedule["name"]
        self.sf = is_schedule_free(optimizer)
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.update_index = 0
        if schedule["warmup_shape"] != "linear" or schedule["warmup_rounding"] != "ceil":
            raise ValueError("Only the declared linear/ceil warmup is implemented")
        if schedule["eta_min"] != 0 or schedule["cosine_restarts"]:
            raise ValueError("Only zero endpoint without restarts is implemented")
        if self.sf != (self.name == "constant"):
            raise ValueError("SF must use internal warmup and constant external LR; scheduled baselines require linear/cosine")
        if self.name not in {"constant", "linear", "cosine"}:
            raise ValueError(self.name)

    def nominal_factor(self, t: int) -> float:
        if not 1 <= t <= self.total_updates:
            raise ValueError(f"Update outside production budget: {t}")
        if self.warmup and t <= self.warmup:
            return t / self.warmup
        if self.name == "constant":
            return 1.0
        u = (t - self.warmup) / (self.total_updates - self.warmup)
        return 1.0 - u if self.name == "linear" else (1.0 + math.cos(math.pi * u)) / 2.0

    def before_update(self, t: int) -> dict[str, Any]:
        if t != self.update_index + 1:
            raise ValueError(f"Expected update {self.update_index + 1}, received {t}")
        factor = self.nominal_factor(t)
        if self.sf and any(int(group["k"]) != t - 1 for group in self.optimizer.param_groups):
            raise ValueError("SF optimizer step index disagrees with checkpoint schedule")
        for base, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base if self.sf else base * factor
        self.update_index = t
        # Paper AdamW applies sqrt(1-beta2**t) internally in addition to warmup.
        bias_factor = 1.0
        if self.optimizer.__class__.__name__ == "AdamWScheduleFreePaper":
            bias_factor = math.sqrt(1.0 - self.optimizer.param_groups[0]["betas"][1] ** t)
        return {
            "update": t,
            "total_updates": self.total_updates,
            "warmup_updates": self.warmup,
            "nominal_schedule_factor": factor,
            "external_lr_factor": 1.0 if self.sf else factor,
            "internal_warmup_factor": factor if self.sf else 1.0,
            "paper_internal_bias_correction_factor": bias_factor,
            "optimizer_group_lr": [g["lr"] for g in self.optimizer.param_groups],
            "nominal_lr": [base * factor for base in self.base_lrs],
            "paper_effective_lr": [base * factor * bias_factor for base in self.base_lrs] if self.optimizer.__class__.__name__ == "AdamWScheduleFreePaper" else None,
        }

    def state_dict(self) -> dict:
        return {"total_updates": self.total_updates, "warmup": self.warmup, "name": self.name,
                "base_lrs": self.base_lrs, "update_index": self.update_index, "sf": self.sf}

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        for key in ("total_updates", "warmup", "name", "base_lrs", "sf"):
            if state[key] != expected[key]:
                raise ValueError(f"Checkpoint schedule mismatch: {key}")
        if type(state["update_index"]) is not int:
            raise ValueError("Checkpoint update index must be an integer")
        self.update_index = state["update_index"]
        if not 0 <= self.update_index <= self.total_updates:
            raise ValueError("Invalid checkpoint update index")


def build_optimizer(model, resolved: dict, total_updates: int):
    config = resolved["optimizer"]
    name = config["name"]
    if config["weight_decay_parameters"] != "all":
        raise ValueError("This design applies decay to every trainable parameter")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters")
    common = {"lr": config["lr"], "weight_decay": config["weight_decay"], "foreach": config["foreach"]}
    if name in SF_NAMES:
        if importlib.metadata.version("schedulefree") != "1.4.1":
            raise RuntimeError("schedulefree==1.4.1 is required; no alternate optimizer substitution")
        import schedulefree
        common.update(warmup_steps=warmup_updates(resolved["schedule"], total_updates),
                      r=config["r"], weight_lr_power=config["weight_lr_power"])
        if name == "SGDScheduleFree":
            optimizer = schedulefree.SGDScheduleFree(params, momentum=config["beta1"], **common)
        else:
            optimizer = schedulefree.AdamWScheduleFreePaper(params, betas=(config["beta1"], config["beta2"]), eps=config["eps"], **common)
        optimizer.train()
    elif name == "SGD":
        optimizer = torch.optim.SGD(params, momentum=config["beta1"], dampening=config["dampening"],
                                    nesterov=config["nesterov"], **common)
    elif name == "AdamW":
        optimizer = torch.optim.AdamW(params, betas=(config["beta1"], config["beta2"]), eps=config["eps"],
                                      amsgrad=config["amsgrad"], **common)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")
    return optimizer, UpdateSchedule(optimizer, resolved["schedule"], total_updates)
