"""Synthetic file-lock contention regressions; no real run or dataset is touched."""
import multiprocessing

import pytest

from sfh.train import exclusive_lock


def _contender(path, timeout, started, finished, result):
    started.set()
    try:
        with exclusive_lock(path, timeout=timeout, poll_interval=0.02):
            result.put("acquired")
    except (RuntimeError, TimeoutError) as error:
        result.put(type(error).__name__)
    finally:
        finished.set()


def test_shared_cache_waits_then_acquires_after_owner_releases(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    path = tmp_path / "initial.lock"
    path.write_text("preserve lock inode and contents")
    started, finished, result = ctx.Event(), ctx.Event(), ctx.Queue()
    child = ctx.Process(target=_contender, args=(path, 5.0, started, finished, result))
    try:
        with exclusive_lock(path):
            child.start()
            assert started.wait(10)
            assert not finished.wait(0.2)
        child.join(10)
        assert child.exitcode == 0
        assert result.get(timeout=2) == "acquired"
        assert path.read_text() == "preserve lock inode and contents"
    finally:
        if child.is_alive():
            child.terminate()
            child.join(5)


def test_duplicate_run_lock_still_rejects_immediately(tmp_path):
    path = tmp_path / ".run.lock"
    with exclusive_lock(path):
        with pytest.raises(RuntimeError, match="Another process owns"):
            with exclusive_lock(path):
                pytest.fail("Duplicate run acquired an already held lock")


def test_shared_cache_timeout_preserves_owner_lock(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    path = tmp_path / "initial.lock"
    started, finished, result = ctx.Event(), ctx.Event(), ctx.Queue()
    child = ctx.Process(target=_contender, args=(path, 0.15, started, finished, result))
    try:
        with exclusive_lock(path):
            child.start()
            child.join(15)
            assert child.exitcode == 0
            assert result.get(timeout=2) == "TimeoutError"
            with pytest.raises(RuntimeError, match="Another process owns"):
                with exclusive_lock(path):
                    pytest.fail("Timed-out waiter released another owner's lock")
    finally:
        if child.is_alive():
            child.terminate()
            child.join(5)


@pytest.mark.parametrize("timeout,poll", [(-1, .2), (float("inf"), .2), (float("nan"), .2), (1, 0), (1, -1)])
def test_invalid_lock_wait_configuration_is_rejected(tmp_path, timeout, poll):
    with pytest.raises(ValueError):
        with exclusive_lock(tmp_path / "fixture.lock", timeout=timeout, poll_interval=poll):
            pytest.fail("Invalid lock configuration acquired a lock")
