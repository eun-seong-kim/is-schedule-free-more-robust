"""Model factories. No training, downloads or implicit optimizer selection."""
from argparse import Namespace
import hashlib
import inspect
import json
from pathlib import Path


def _check_source(symbol, source, key):
    lock = json.loads((Path(__file__).resolve().parents[1] / "sources.lock.json").read_text())
    actual = hashlib.sha256(Path(inspect.getsourcefile(symbol)).read_bytes()).hexdigest()
    if actual != lock[source][key]:
        raise RuntimeError(f"{source} model source differs from sources.lock.json")


def build_model(config, bundle):
    if config["task"] == "image_classification":
        from vendor.wideresnet import WideResNet
        _check_source(WideResNet, "wideresnet", "source_sha256")
        m = config["model"]
        return WideResNet(depth=m["depth"], num_classes=10,
                          widen_factor=m["width_multiplier"], dropRate=m["dropout"])
    if config["task"] == "text_translation":
        from fairseq.models.lstm import LSTMModel, lstm_wiseman_iwslt_de_en
        _check_source(LSTMModel, "fairseq", "lstm_source_sha256")
        m = config["model"]
        args = Namespace(arch=m["name"], criterion="label_smoothed_cross_entropy",
                         **{k: v for k, v in m.items() if k != "name"})
        # The official architecture function sets the 1-layer, 256-dimension,
        # unidirectional attention variant; this is not a generic vanilla LSTM.
        lstm_wiseman_iwslt_de_en(args)
        for key in ("encoder_embed_dim", "decoder_embed_dim", "encoder_hidden_size",
                    "decoder_hidden_size", "decoder_out_embed_dim"):
            if getattr(args, key) != 256:
                raise ValueError(f"Unexpected Wiseman architecture: {key}")
        if args.encoder_layers != 1 or args.decoder_layers != 1 or args.encoder_bidirectional:
            raise ValueError("Unexpected Wiseman LSTM structure")
        model = LSTMModel.build_model(args, bundle.task)
        if m["share_decoder_input_output_embed"] and not model.decoder.share_input_output_embed:
            raise ValueError("Decoder input/output embedding sharing was not applied")
        model.sfh_architecture = vars(args)
        return model
    raise ValueError(f"Unsupported task {config['task']}")


def model_provenance(config):
    """Describe exact choices, including details the paper did not specify."""
    if config["task"] == "image_classification":
        return {
            "source": "vendor/wideresnet.py",
            "upstream": "https://github.com/xternalz/WideResNet-pytorch",
            "commit": "1171f93d5a9ae28eb5e603e5e7545f488d0df6ab",
            "architecture": "WRN-16-8: stem 3x3 3->16; 3 stages [128,256,512], 2 preactivation residual blocks each, strides [1,2,2]; 2 bias-free 3x3 convolutions per block, 1x1 projection at width transitions; terminal BN/ReLU, 8x8 average pool, linear 10 classes",
            "initialization": "upstream Kaiming normal fan_out convolution; BN weight=1/bias=0; linear bias=0; PyTorch default linear weight",
            "batchnorm": {"eps": 1e-5, "momentum": 0.1, "affine": True},
            "qualification": "Canonical public implementation choice; exact unpublished paper CIFAR training source is unknown.",
        }
    return {
        "source": "fairseq.models.lstm.lstm_wiseman_iwslt_de_en",
        "fairseq_commit": "4a388e64cd646ed7d7ad8de8fae55df2b8eea91d",
        "layers": {"encoder": 1, "decoder": 1}, "embedding_hidden_dimensions": 256,
        "encoder_bidirectional": False, "attention": True,
        "share_decoder_input_output_embed": config["model"]["share_decoder_input_output_embed"],
        "dropouts": {k: v for k, v in config["model"].items() if "dropout" in k},
    }
