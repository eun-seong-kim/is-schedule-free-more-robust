"""Allocation-only dependency/source inventory. No real-data training/evaluation."""
from pathlib import Path
import importlib.metadata as metadata
import inspect
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfh.checkpoint import atomic_json
from sfh.config import file_sha256
from sfh.provenance import capture_provenance


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this inventory with srun in a Slurm allocation")
    import schedulefree
    from fairseq.models import lstm
    from vendor import wideresnet
    locks = json.loads((ROOT / "sources.lock.json").read_text())
    if metadata.version("schedulefree") != "1.4.1":
        raise RuntimeError("Requires schedulefree==1.4.1")
    if not hasattr(schedulefree, "AdamWScheduleFreePaper"):
        raise RuntimeError("AdamWScheduleFreePaper is required; no fallback")
    observed = file_sha256(inspect.getsourcefile(lstm))
    if observed != locks["fairseq"]["lstm_source_sha256"]:
        raise RuntimeError("Fairseq LSTM source mismatch")
    if file_sha256(inspect.getsourcefile(wideresnet)) != locks["wideresnet"]["source_sha256"]:
        raise RuntimeError("Vendored WRN source mismatch")
    result = capture_provenance(ROOT)
    result["verification_scope"] = "dependency inventory only; no real data or GPU training"
    result["fairseq_checkout"] = os.environ["FAIRSEQ_ROOT"]
    result["fairseq_commit"] = subprocess.check_output(
        ["git", "-C", os.environ["FAIRSEQ_ROOT"], "rev-parse", "HEAD"], text=True).strip()
    if result["fairseq_commit"] != locks["fairseq"]["commit"]:
        raise RuntimeError("Fairseq checkout commit mismatch")
    atomic_json(result, ROOT / "provenance/environment.json")
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    (ROOT / "provenance/requirements-observed.lock").write_text(frozen)
    print(json.dumps({name: metadata.version(name) for name in
                     ("torch", "torchvision", "torchaudio", "schedulefree", "fairseq",
                      "numpy", "PyYAML", "pytest", "sacrebleu", "pip")}, indent=2))


if __name__ == "__main__":
    main()
