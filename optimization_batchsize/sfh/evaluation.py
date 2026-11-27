"""Isolated x-parameter evaluation, train-only BN calibration, and raw token NLL."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import random

import numpy as np
import torch
import torch.nn.functional as F

from .optim import is_schedule_free


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG state cannot be restored without CUDA")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


@contextmanager
def evaluation_copy(model, optimizer):
    """Deepcopy both together so optimizer state continues to reference copied parameters.

    Never round-trip the live SF model through eval/train: that can introduce rounding.
    The training checkpoint retains y and its original BN buffers exactly.
    """
    state = rng_state()
    try:
        evaluated, evaluated_optimizer = copy.deepcopy((model, optimizer))
        if is_schedule_free(evaluated_optimizer):
            evaluated_optimizer.eval()
        evaluated.eval()
        with torch.no_grad():
            yield evaluated, evaluated_optimizer
    finally:
        restore_rng(state)


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value


@torch.no_grad()
def recalibrate_batchnorm(model, batches, forward=None, expected_batches=50, expected_batch_size=128):
    """Invoke only on an independent evaluation model, with fixed training-only inputs."""
    modules = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not modules:
        return
    state = rng_state()
    original_momenta = [m.momentum for m in modules]
    model.eval()  # Includes every dropout; only BN below is placed in training mode.
    try:
        for module in modules:
            module.reset_running_stats()
            module.momentum = None  # Equal-weight cumulative average; all batches are 128.
            module.train()
        count = 0
        device = next(model.parameters()).device
        for batch in batches:
            inputs = batch["input"] if isinstance(batch, dict) else batch[0] if isinstance(batch, (tuple, list)) else batch
            if not torch.is_tensor(inputs) or len(inputs) != expected_batch_size:
                raise ValueError("BN calibration requires fixed full training batches")
            if forward is None:
                model(inputs.to(device))
            else:
                forward(model, to_device(batch, device))
            count += 1
        if count != expected_batches:
            raise ValueError(f"BN calibration expected {expected_batches} batches; got {count}")
    finally:
        for module, momentum in zip(modules, original_momenta):
            module.momentum = momentum
        model.eval()
        restore_rng(state)


def translation_loss(logits, target, pad_idx: int, label_smoothing: float = 0.0):
    """Return training mean loss, summed unsmoothed NLL in nats, non-padding count.

    Label smoothing follows Fairseq label_smoothed_cross_entropy's epsilon/(V-1)
    convention. The raw NLL always comes directly from natural-log log_softmax.
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    nonpadding = target.ne(pad_idx)
    token_nll = -log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    nll_sum = token_nll.masked_select(nonpadding).sum()
    count = nonpadding.sum()
    if count.item() == 0:
        raise ValueError("Batch contains no non-padding target tokens")
    if label_smoothing:
        epsilon_i = label_smoothing / (log_probs.size(-1) - 1)
        smooth_sum = (-log_probs.sum(-1)).masked_select(nonpadding).sum()
        loss_sum = (1.0 - label_smoothing - epsilon_i) * nll_sum + epsilon_i * smooth_sum
    else:
        loss_sum = nll_sum
    return loss_sum / count, nll_sum, count


def fairseq_bits_to_nats(nll_bits: float) -> float:
    import math
    return nll_bits * math.log(2.0)


@torch.no_grad()
def image_metrics(model, batches, device):
    total, correct, ce = 0, 0, 0.0
    for batch in batches:
        images, labels = (batch["input"], batch["target"]) if isinstance(batch, dict) else batch
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite image evaluation logits")
        ce += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += logits.argmax(-1).eq(labels).sum().item()
        total += labels.numel()
    if not total:
        raise ValueError("Empty evaluation dataset")
    return {"accuracy": 100.0 * correct / total, "cross_entropy": ce / total, "samples": total}


def _detokenize(tokens, dictionary, detokenizer):
    # Dictionary.string removes EOS/PAD. Joint subword_nmt BPE is undone before Moses.
    text = dictionary.string(tokens.cpu(), bpe_symbol="@@ ")
    return detokenizer.detokenize(text.replace("@@ ", "").replace("@@", "").split())


@torch.no_grad()
def translation_metrics(model, task, batches, config, device, compute_bleu=True):
    target_dictionary = task.target_dictionary
    pad = target_dictionary.pad()
    if config["nll_log_base"] != "e" or config["detokenization"] != "subword_nmt_bpe_then_moses":
        raise ValueError("Unsupported metric units/detokenization")
    bleu_config = config["bleu"]
    if bleu_config["implementation"] != "sacrebleu":
        raise ValueError("Only SacreBLEU is supported")
    if compute_bleu:
        from sacremoses import MosesDetokenizer
        import sacrebleu
        from fairseq.sequence_generator import SequenceGenerator
        scorer = sacrebleu.metrics.BLEU(tokenize=bleu_config["tokenizer"], lowercase=bleu_config["lowercase"])
        detokenizer = MosesDetokenizer(lang="en")
        generator = SequenceGenerator([model], target_dictionary, beam_size=config["beam"],
                                     len_penalty=config["length_penalty"], max_len_a=config["max_len_a"],
                                     max_len_b=config["max_len_b"])
    nll_sum, count = 0.0, 0
    hypotheses, references = [], []
    for batch in batches:
        sample = to_device(batch, device)
        output = model(**sample["net_input"])
        logits = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite translation evaluation logits")
        _, nll, tokens = translation_loss(logits, sample["target"], pad)
        nll_sum += nll.double().item()
        count += tokens.item()
        if compute_bleu:
            generated = task.inference_step(generator, [model], sample)
            for hypothesis, target in zip(generated, sample["target"]):
                hypotheses.append(_detokenize(hypothesis[0]["tokens"], target_dictionary, detokenizer))
                references.append(_detokenize(target[target.ne(pad)], target_dictionary, detokenizer))
    if not count:
        raise ValueError("Empty translation evaluation dataset")
    metrics = {"token_nll": nll_sum / count, "nll_sum_nats": nll_sum, "target_tokens": count, "nll_unit": "nats"}
    if compute_bleu:
        score = scorer.corpus_score(hypotheses, [references])
        metrics.update(bleu=score.score, sacrebleu_version=sacrebleu.__version__,
                       sacrebleu_signature=str(scorer.get_signature()), bleu_sentences=len(hypotheses))
    return metrics


def evaluate(model, optimizer, resolved, bundle, device, split="valid", max_batches=None):
    """Return metrics and a CPU state at x with independently calibrated evaluation BN."""
    from itertools import islice
    with evaluation_copy(model, optimizer) as (evaluated, _):
        if resolved["task"] == "image_classification":
            bn = resolved["evaluation"]["batchnorm"]
            recalibrate_batchnorm(evaluated, bundle.bn_batches(), expected_batches=bn["batches"], expected_batch_size=bn["batch_size"])
        batches = bundle.eval_batches(split)
        if max_batches is not None:
            batches = islice(batches, max_batches)
        if resolved["task"] == "image_classification":
            metrics = image_metrics(evaluated, batches, device)
        else:
            translation = resolved["evaluation"]["translation"]
            metrics = translation_metrics(evaluated, bundle.task, batches, translation, device,
                                          compute_bleu="bleu" in translation["metrics"])
        evaluation_state = {key: value.detach().cpu().clone() for key, value in evaluated.state_dict().items()}
    return metrics, evaluation_state
