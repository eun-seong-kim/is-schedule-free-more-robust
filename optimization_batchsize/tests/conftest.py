"""Record the allocation's actual synthetic test outcome, even after queue wait."""
import json
import os
from pathlib import Path
import tempfile


def pytest_sessionfinish(session, exitstatus):
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return
    from sfh.provenance import source_tree_hash
    root = Path(__file__).resolve().parents[1]
    destination = root / "provenance" / f"verification-{job}.json"
    reporter = session.config.pluginmanager.getplugin("terminalreporter")
    counts = {key: len(value) for key, value in reporter.stats.items()
              if key in {"passed", "failed", "error", "skipped", "xfailed", "xpassed"}} if reporter else {}
    result = {"job_id": job, "node": os.environ.get("SLURMD_NODENAME"),
              "exit_code": int(exitstatus), "status": "passed" if int(exitstatus) == 0 else "failed",
              "tests_collected": session.testscollected, "tests_failed": session.testsfailed,
              "outcome_counts": counts, "project_source": source_tree_hash(root),
              "scope": "synthetic CPU correctness tests; real-data preparation/training/validation/smoke not run"}
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
