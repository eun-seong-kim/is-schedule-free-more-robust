"""Actual model factories with CPU synthetic inputs and in-memory dictionaries.

No CIFAR10/translation dataset, cache, data loader, optimizer, or training loop
is constructed. Frozen model source hashes remain enforced by build_model.
"""
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from sfh.config import load_experiment
from sfh.manifest import generate_rows
from sfh.models import build_model, model_provenance


PROJECT = Path(__file__).resolve().parents[1]


def resolved(workload):
    rows = generate_rows(load_experiment(PROJECT / "experiment.yaml"))
    return next(row["resolved_config"] for row in rows
                if row["workload"] == workload and row["batch_condition"]["k"] == 1)


def test_actual_wrn16_8_factory_structure_and_synthetic_cpu_output():
    cfg = resolved("cifar10_wrn16_8")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = build_model(cfg, SimpleNamespace()).cpu().float().eval()
    assert model.__class__.__name__ == "WideResNet"
    assert model.conv1.in_channels == 3 and model.conv1.out_channels == 16
    assert model.conv1.kernel_size == (3, 3) and model.conv1.bias is None
    stages = [model.block1.layer, model.block2.layer, model.block3.layer]
    assert [len(stage) for stage in stages] == [2, 2, 2]
    assert [stage[0].conv1.out_channels for stage in stages] == [128, 256, 512]
    assert [stage[0].conv1.stride for stage in stages] == [(1, 1), (2, 2), (2, 2)]
    for stage in stages:
        for block in stage:
            assert block.conv1.kernel_size == block.conv2.kernel_size == (3, 3)
            assert block.conv1.bias is None and block.conv2.bias is None
            assert block.droprate == cfg["model"]["dropout"] == 0.0
            assert isinstance(block.bn1, nn.BatchNorm2d) and isinstance(block.bn2, nn.BatchNorm2d)
    assert model.fc.in_features == 512 and model.fc.out_features == 10
    # Frozen canonical WRN-16-8 parameter count catches depth/width substitutions.
    assert sum(p.numel() for p in model.parameters()) == 10_961_370
    assert all(p.requires_grad for p in model.parameters())
    generator = torch.Generator(device="cpu").manual_seed(912)
    images = torch.randn(2, 3, 32, 32, generator=generator)
    buffers_before = {name: value.clone() for name, value in model.named_buffers()}
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (2, 10) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert all(torch.equal(value, buffers_before[name]) for name, value in model.named_buffers())
    assert "WRN-16-8" in model_provenance(cfg)["architecture"]


def test_actual_wiseman_factory_structure_dropout_tying_and_synthetic_cpu_output():
    from fairseq.data import Dictionary
    cfg = resolved("iwslt14_lstm")
    source_dictionary, target_dictionary = Dictionary(), Dictionary()
    for symbol in ("synthetic-de-a", "synthetic-de-b", "synthetic-de-c", "synthetic-de-d"):
        source_dictionary.add_symbol(symbol)
    for symbol in ("synthetic-en-a", "synthetic-en-b", "synthetic-en-c"):
        target_dictionary.add_symbol(symbol)
    task = SimpleNamespace(source_dictionary=source_dictionary, target_dictionary=target_dictionary)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = build_model(cfg, SimpleNamespace(task=task)).cpu().float().eval()
    encoder, decoder = model.encoder, model.decoder
    assert model.__class__.__name__ == "LSTMModel"
    assert encoder.num_layers == decoder.num_layers == 1
    assert encoder.embed_tokens.embedding_dim == decoder.embed_tokens.embedding_dim == 256
    assert encoder.hidden_size == decoder.hidden_size == 256
    assert encoder.lstm.input_size == encoder.lstm.hidden_size == 256
    assert encoder.lstm.num_layers == 1 and not encoder.lstm.bidirectional
    assert not encoder.bidirectional and decoder.attention is not None
    assert len(decoder.layers) == 1 and decoder.layers[0].hidden_size == 256
    assert decoder.layers[0].input_size == 512  # embedding plus 256-d input feed
    assert encoder.embed_tokens.num_embeddings == len(source_dictionary)
    assert decoder.embed_tokens.num_embeddings == len(target_dictionary)
    assert encoder.embed_tokens.weight is not decoder.embed_tokens.weight
    assert decoder.share_input_output_embed is True
    assert not hasattr(decoder, "fc_out")  # output projection uses embedding weight directly
    assert encoder.dropout_in_module.p == cfg["model"]["encoder_dropout_in"] == 0.0
    assert encoder.dropout_out_module.p == cfg["model"]["encoder_dropout_out"] == 0.0
    assert decoder.dropout_in_module.p == cfg["model"]["decoder_dropout_in"] == 0.0
    assert decoder.dropout_out_module.p == cfg["model"]["decoder_dropout_out"] == cfg["model"]["dropout"] == 0.3
    assert model.sfh_architecture["decoder_out_embed_dim"] == 256
    assert model.sfh_architecture["share_decoder_input_output_embed"] is True
    assert all(p.requires_grad for p in model.parameters())

    # Sorted lengths and left source padding follow the actual Fairseq encoder
    # contract; all token IDs are generated in-memory, never read from a corpus.
    s = [source_dictionary.index(f"synthetic-de-{letter}") for letter in "abcd"]
    t = [target_dictionary.index(f"synthetic-en-{letter}") for letter in "abc"]
    source = torch.tensor([[s[0], s[1], s[2], source_dictionary.eos()],
                           [source_dictionary.pad(), s[1], s[3], source_dictionary.eos()]])
    lengths = torch.tensor([4, 3])
    previous = torch.tensor([[target_dictionary.eos(), t[0], t[1]],
                             [target_dictionary.eos(), t[2], target_dictionary.pad()]])
    features = torch.arange(2 * 3 * 256, dtype=torch.float32).reshape(2, 3, 256) / 1000.0
    with torch.no_grad():
        output = model(src_tokens=source, src_lengths=lengths, prev_output_tokens=previous)
        repeated = model(src_tokens=source, src_lengths=lengths, prev_output_tokens=previous)
        projected = decoder.output_layer(features)
    logits = output[0]
    assert logits.shape == (2, 3, len(target_dictionary))
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    assert torch.equal(logits, repeated[0])  # decoder dropout is disabled for evaluation
    assert torch.equal(projected, F.linear(features, decoder.embed_tokens.weight))
    assert model_provenance(cfg)["layers"] == {"encoder": 1, "decoder": 1}
