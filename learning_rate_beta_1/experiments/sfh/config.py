"""Strict, side-effect-free scientific configuration resolution.

No torch/fairseq imports, model construction, dataset access or scheduler queries.
experiment.yaml is the only executable configuration source.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


class _UniqueSafeLoader(yaml.SafeLoader):
    """Duplicate YAML keys otherwise silently overwrite scientific settings."""


def _unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ConfigError("YAML mapping keys must be scalar") from exc
        if duplicate:
            raise ConfigError(f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def config_hash(resolved: dict) -> str:
    return hashlib.sha256(canonical_json(resolved).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _keys(value: Any, allowed: set[str], where: str, required: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected mapping")
    extra = set(value) - allowed
    missing = (allowed if required is None else required) - set(value)
    if extra or missing:
        raise ConfigError(f"{where}: unknown keys={sorted(extra)}, missing keys={sorted(missing)}")
    return value


def _number(value: Any, where: str, low: float | None = None, high: float | None = None,
            integer: bool = False, exclusive_high: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{where}: expected finite number")
    if integer and (not isinstance(value, int)):
        raise ConfigError(f"{where}: expected integer")
    if low is not None and value < low:
        raise ConfigError(f"{where}: must be >= {low}")
    if high is not None and (value >= high if exclusive_high else value > high):
        raise ConfigError(f"{where}: outside supported range")


def _bool(value: Any, where: str) -> None:
    if type(value) is not bool:
        raise ConfigError(f"{where}: expected boolean")


def _equal(value: Any, expected: Any, where: str) -> None:
    if value != expected or type(value) is not type(expected):
        raise ConfigError(f"{where}: supported contract requires {expected!r}, received {value!r}")


def validate_experiment(e: dict) -> dict:
    _keys(e, {"schema_version", "seed", "paths", "runtime", "sweep", "optimizer_defaults",
              "training", "scheduler", "evaluation", "workloads"}, "experiment")
    _equal(e["schema_version"], 2, "schema_version")
    _equal(e["seed"], 42, "seed")
    _keys(e["paths"], {"data", "output"}, "paths")
    if any(not isinstance(v, str) or not v for v in e["paths"].values()):
        raise ConfigError("paths: expected nonempty path strings")
    rt = _keys(e["runtime"], {"device", "precision", "deterministic", "tf32", "num_workers"}, "runtime")
    if rt["device"] not in {"cuda", "cpu"}:
        raise ConfigError("runtime.device: expected cuda or cpu")
    _equal(rt["precision"], "float32", "runtime.precision")
    _equal(rt["deterministic"], True, "runtime.deterministic")
    _equal(rt["tf32"], False, "runtime.tf32")
    _number(rt["num_workers"], "runtime.num_workers", low=0, integer=True)
    sw = _keys(e["sweep"], {"strategy", "deduplicate", "lr_multipliers", "weight_decay_multipliers", "beta1_values"}, "sweep")
    _equal(sw["strategy"], "one_factor_at_a_time", "sweep.strategy")
    _equal(sw["deduplicate"], True, "sweep.deduplicate")
    for axis in ("lr_multipliers", "weight_decay_multipliers", "beta1_values"):
        values = sw[axis]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ConfigError(f"sweep.{axis}: expected nonempty unique list")
        for v in values:
            _number(v, f"sweep.{axis}", low=0)
            if v <= 0 or (axis == "beta1_values" and v >= 1):
                raise ConfigError(f"sweep.{axis}: values outside optimizer domain")
    for axis in ("lr_multipliers", "weight_decay_multipliers"):
        if 1 not in sw[axis]:
            raise ConfigError(f"sweep.{axis}: must contain center multiplier 1")
    od = _keys(e["optimizer_defaults"], {"foreach", "weight_decay_parameters", "SGD", "AdamW", "SGDScheduleFree", "AdamWScheduleFreePaper"}, "optimizer_defaults")
    _equal(od["foreach"], False, "optimizer_defaults.foreach")
    _equal(od["weight_decay_parameters"], "all", "optimizer_defaults.weight_decay_parameters")
    _keys(od["SGD"], {"dampening", "nesterov"}, "optimizer_defaults.SGD")
    _equal(od["SGD"]["nesterov"], False, "SGD.nesterov")
    _number(od["SGD"]["dampening"], "SGD.dampening", low=0)
    if od["SGD"]["dampening"] != 0:
        raise ConfigError("SGD.dampening must be zero for the current experiment contract")
    _keys(od["AdamW"], {"eps", "amsgrad"}, "optimizer_defaults.AdamW")
    _equal(od["AdamW"]["amsgrad"], False, "AdamW.amsgrad")
    _keys(od["SGDScheduleFree"], {"r", "weight_lr_power"}, "optimizer_defaults.SGDScheduleFree")
    _keys(od["AdamWScheduleFreePaper"], {"eps", "r", "weight_lr_power"}, "optimizer_defaults.AdamWScheduleFreePaper")
    for name in ("SGD", "AdamW", "SGDScheduleFree", "AdamWScheduleFreePaper"):
        for key, value in od[name].items():
            if key not in {"amsgrad", "nesterov"}:
                _number(value, f"optimizer_defaults.{name}.{key}", low=0)
                if key == "eps" and value == 0:
                    raise ConfigError(f"{name}.eps must be positive")
    tr = _keys(e["training"], {"gradient_accumulation_steps", "gradient_clip_norm"}, "training")
    _equal(tr["gradient_accumulation_steps"], 1, "training.gradient_accumulation_steps")
    if tr["gradient_clip_norm"] != 0:
        raise ConfigError("gradient clipping is outside current experiment contract")
    sched = _keys(e["scheduler"], {"warmup_shape", "warmup_rounding", "eta_min", "cosine_restarts"}, "scheduler")
    _equal(sched["warmup_shape"], "linear", "scheduler.warmup_shape")
    _equal(sched["warmup_rounding"], "ceil", "scheduler.warmup_rounding")
    if sched["eta_min"] != 0:
        raise ConfigError("scheduler.eta_min must be zero")
    _equal(sched["cosine_restarts"], False, "scheduler.cosine_restarts")
    ev = _keys(e["evaluation"], {"every_epochs", "checkpoint", "batchnorm", "translation"}, "evaluation")
    _number(ev["every_epochs"], "evaluation.every_epochs", low=1, integer=True)
    _equal(ev["checkpoint"], "final", "evaluation.checkpoint")
    bn = _keys(ev["batchnorm"], {"batches", "batch_size"}, "evaluation.batchnorm")
    for key in bn:
        _number(bn[key], f"evaluation.batchnorm.{key}", low=1, integer=True)
    te = _keys(ev["translation"], {"metrics", "nll_log_base", "bleu", "detokenization", "beam", "length_penalty", "max_len_a", "max_len_b"}, "evaluation.translation")
    _equal(te["metrics"], ["token_nll", "bleu"], "evaluation.translation.metrics")
    _equal(te["nll_log_base"], "e", "evaluation.translation.nll_log_base")
    _equal(te["detokenization"], "subword_nmt_bpe_then_moses", "evaluation.translation.detokenization")
    _number(te["beam"], "evaluation.translation.beam", low=1, integer=True)
    for k in ("length_penalty", "max_len_a", "max_len_b"):
        _number(te[k], f"evaluation.translation.{k}", low=0)
    bleu = _keys(te["bleu"], {"implementation", "tokenizer", "lowercase"}, "evaluation.translation.bleu")
    _equal(bleu["implementation"], "sacrebleu", "bleu.implementation")
    if bleu["tokenizer"] not in {"13a", "intl", "none"}:
        raise ConfigError("unsupported SacreBLEU tokenizer")
    _bool(bleu["lowercase"], "bleu.lowercase")
    workloads = _keys(e["workloads"], {"cifar10_wrn16_8", "iwslt14_lstm"}, "workloads")
    for key, w in workloads.items():
        image = key == "cifar10_wrn16_8"
        allowed = {"task", "dataset", "model", "training", "loss", "optimizer", "methods"}
        if image:
            allowed |= {"augmentation", "normalization"}
        _keys(w, allowed, f"workloads.{key}")
        _equal(w["task"], "image_classification" if image else "text_translation", f"{key}.task")
        if image:
            ds = _keys(w["dataset"], {"name", "validation_size", "validation_split"}, f"{key}.dataset")
            _equal(ds["name"], "cifar10", f"{key}.dataset.name")
            _equal(ds["validation_split"], "stratified", "CIFAR validation_split")
            _number(ds["validation_size"], "validation_size", low=10, high=49990, integer=True)
            if ds["validation_size"] % 10:
                raise ConfigError("CIFAR validation_size must divide equally across ten classes")
            au = _keys(w["augmentation"], {"crop_size", "padding", "padding_mode", "horizontal_flip"}, "augmentation")
            _equal(au["crop_size"], 32, "augmentation.crop_size")
            _number(au["padding"], "augmentation.padding", low=0, high=31, integer=True)
            _equal(au["padding_mode"], "reflect", "augmentation.padding_mode")
            _number(au["horizontal_flip"], "augmentation.horizontal_flip", low=0, high=1)
            no = _keys(w["normalization"], {"mean", "std"}, "normalization")
            for field in no:
                if not isinstance(no[field], list) or len(no[field]) != 3:
                    raise ConfigError(f"normalization.{field} must have three entries")
                for value in no[field]:
                    _number(value, f"normalization.{field}")
                    if field == "std" and value <= 0:
                        raise ConfigError("normalization.std must be positive")
            mo = _keys(w["model"], {"name", "depth", "width_multiplier", "normalization", "dropout"}, f"{key}.model")
            _equal(mo["name"], "wide_resnet", f"{key}.model.name")
            _equal(mo["depth"], 16, "WideResNet depth")
            _equal(mo["width_multiplier"], 8, "WideResNet width")
            _equal(mo["normalization"], "batchnorm", "WideResNet normalization")
            wt = _keys(w["training"], {"epochs", "batch_size", "drop_last"}, f"{key}.training")
            _number(wt["batch_size"], "batch_size", low=1, integer=True)
            _equal(wt["drop_last"], False, "drop_last")
            expected_optimizers = {"sgd_sf": "SGDScheduleFree", "sgd_linear": "SGD", "sgd_cosine": "SGD"}
        else:
            ds = _keys(w["dataset"], {"name", "source_lang", "target_lang", "preprocessing", "bpe_merges", "lowercase"}, f"{key}.dataset")
            for field, expected in {"name": "iwslt14", "source_lang": "de", "target_lang": "en", "preprocessing": "fairseq_iwslt14", "lowercase": True}.items():
                _equal(ds[field], expected, f"{key}.dataset.{field}")
            _number(ds["bpe_merges"], "bpe_merges", low=1, integer=True)
            mo = _keys(w["model"], {"name", "dropout", "encoder_dropout_in", "encoder_dropout_out", "decoder_dropout_in", "decoder_dropout_out", "share_decoder_input_output_embed"}, f"{key}.model")
            _equal(mo["name"], "lstm_wiseman_iwslt_de_en", f"{key}.model.name")
            _equal(mo["share_decoder_input_output_embed"], True, "decoder embedding sharing")
            wt = _keys(w["training"], {"epochs", "max_tokens"}, f"{key}.training")
            _number(wt["max_tokens"], "max_tokens", low=1, integer=True)
            expected_optimizers = {"adamw_sf": "AdamWScheduleFreePaper", "adamw_linear": "AdamW", "adamw_cosine": "AdamW"}
        for field in mo:
            if "dropout" in field:
                _number(mo[field], f"{key}.model.{field}", low=0, high=1, exclusive_high=True)
        _number(wt["epochs"], f"{key}.training.epochs", low=1, integer=True)
        loss = _keys(w["loss"], {"name", "label_smoothing"}, f"{key}.loss")
        _equal(loss["name"], "cross_entropy" if image else "label_smoothed_cross_entropy", f"{key}.loss.name")
        _number(loss["label_smoothing"], "label_smoothing", low=0, high=1, exclusive_high=True)
        opt = _keys(w["optimizer"], {"weight_decay", "beta1"} if image else {"weight_decay", "beta1", "beta2"}, f"{key}.optimizer")
        _number(opt["weight_decay"], "weight_decay", low=0)
        for beta in ("beta1",) if image else ("beta1", "beta2"):
            _number(opt[beta], beta, low=0, high=1, exclusive_high=True)
            if opt[beta] == 0:
                raise ConfigError(f"{beta}: zero unsupported by SF comparisons")
        if opt["beta1"] not in sw["beta1_values"]:
            raise ConfigError(f"{key}: beta1 candidates must include baseline beta1")
        methods = _keys(w["methods"], set(expected_optimizers), f"{key}.methods")
        for method, m in methods.items():
            _keys(m, {"optimizer", "lr", "schedule", "warmup_fraction", "warmup_updates"}, f"{key}.{method}", {"optimizer", "lr", "schedule"})
            _equal(m["optimizer"], expected_optimizers[method], f"{key}.{method}.optimizer")
            schedule = "constant" if method.endswith("_sf") else "linear" if method.endswith("_linear") else "cosine"
            _equal(m["schedule"], schedule, f"{key}.{method}.schedule")
            _number(m["lr"], f"{method}.lr", low=0)
            if m["lr"] == 0:
                raise ConfigError("learning rate must be positive")
            if ("warmup_fraction" in m) == ("warmup_updates" in m):
                raise ConfigError(f"{method}: specify exactly one warmup unit")
            if "warmup_fraction" in m:
                _number(m["warmup_fraction"], "warmup_fraction", low=0, high=1, exclusive_high=True)
            else:
                _number(m["warmup_updates"], "warmup_updates", low=0, integer=True)
    canonical_json(e)  # Reject non-JSON or nonfinite YAML values as well.
    return e


def load_experiment(path: str | Path = "experiment.yaml") -> dict:
    with open(path, encoding="utf-8") as stream:
        experiment = yaml.load(stream, Loader=_UniqueSafeLoader)
    return validate_experiment(experiment)


def resolve_config(experiment: dict, workload: str, method: str, overrides: dict | None = None) -> dict:
    """Resolve one OAT point. Updates/warmup are intentionally not inferred here."""
    validate_experiment(experiment)
    w = experiment["workloads"][workload]
    m = w["methods"][method]
    optimizer = {"name": m["optimizer"], "lr": m["lr"], **copy.deepcopy(w["optimizer"]),
                 "foreach": experiment["optimizer_defaults"]["foreach"],
                 "weight_decay_parameters": experiment["optimizer_defaults"]["weight_decay_parameters"],
                 **copy.deepcopy(experiment["optimizer_defaults"][m["optimizer"]])}
    overrides = overrides or {}
    if set(overrides) - {"lr", "weight_decay", "beta1"} or len(overrides) > 1:
        raise ConfigError("only one of lr, weight_decay, beta1 may be overridden for OAT")
    optimizer.update(overrides)
    schedule = {"name": m["schedule"], **copy.deepcopy(experiment["scheduler"])}
    for unit in ("warmup_fraction", "warmup_updates"):
        if unit in m:
            schedule[unit] = m[unit]
    resolved = {"schema_version": experiment["schema_version"], "workload": workload, "method": method,
                "seed": experiment["seed"], "task": w["task"],
                "dataset": copy.deepcopy(w["dataset"]), "model": copy.deepcopy(w["model"]),
                "training": {**copy.deepcopy(experiment["training"]), **copy.deepcopy(w["training"])},
                "loss": copy.deepcopy(w["loss"]), "optimizer": optimizer, "schedule": schedule,
                "runtime": copy.deepcopy(experiment["runtime"]), "evaluation": copy.deepcopy(experiment["evaluation"])}
    for field in ("augmentation", "normalization"):
        if field in w:
            resolved[field] = copy.deepcopy(w[field])
    return resolved
