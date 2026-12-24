"""The code executor: whose process its resource limits land on, what it reads and returns, and a worker that fails.

`_apply_rlimits` sets a CPU budget and a 4 GB address space with `setrlimit`, which
applies to whatever process calls it. That is right for the child that runs one sample
and wrong for every other caller, a test that reaches `_exec_all` directly included.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
from typing import Any, Dict, List, Tuple

import pytest

from c3.envs.code import executor as code_executor


def _real_limits() -> Dict[str, Any]:
    """RLIMIT_CPU and RLIMIT_AS of this process, or None where there is no `resource`."""
    try:
        import resource  # type: ignore
    except Exception:
        return {}
    return {
        "RLIMIT_CPU": resource.getrlimit(resource.RLIMIT_CPU),
        "RLIMIT_AS": resource.getrlimit(resource.RLIMIT_AS),
    }


def _fake_resource(recorder: List[Tuple[int, Tuple[int, int]]]) -> types.ModuleType:
    """A stand-in for `resource` that records instead of limiting anything.

    `_apply_rlimits` imports the module inside the function, so replacing it in
    sys.modules is enough to watch the calls without a Linux runner and without putting
    a real limit on the process running the tests.
    """
    module = types.ModuleType("resource")
    module.RLIMIT_CPU = 0
    module.RLIMIT_AS = 9
    module.setrlimit = lambda which, pair: recorder.append((which, pair))
    module.getrlimit = lambda which: (-1, -1)
    return module


def test_a_main_process_keeps_its_own_resource_limits() -> None:
    """The guard: a call from a process multiprocessing did not start changes nothing."""
    before = _real_limits()
    if not before:
        pytest.skip("this platform has no `resource` module, so there is nothing to limit")

    assert code_executor.mp.parent_process() is None, "pytest is expected to be a main process"
    code_executor._apply_rlimits(120, mem_mb=None, cpu_s=None)
    assert _real_limits() == before


def test_a_worker_child_still_gets_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other half: the limits are not gone, they are the child's.

    The child is simulated rather than started: what is under test is the guard, and a
    real child would put a real 4 GB limit somewhere for no reason.
    """
    calls: List[Tuple[int, Tuple[int, int]]] = []
    monkeypatch.setitem(sys.modules, "resource", _fake_resource(calls))
    monkeypatch.setattr(code_executor.mp, "parent_process", lambda: object())

    code_executor._apply_rlimits(120, mem_mb=None, cpu_s=None)

    assert calls == [
        (0, (121, 121)),  # RLIMIT_CPU: the timeout plus one second
        (9, (4096 * 1024 * 1024, 4096 * 1024 * 1024)),  # RLIMIT_AS: C3_CODE_MAX_MEM_MB
    ]


def test_the_evaluation_path_still_asks_for_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_exec_all` must keep requesting them, so that the child keeps receiving them.

    `_apply_rlimits` is replaced by a recorder, so the one call in this path that can
    touch the process running the tests does not, and the sample executed is `pass`.
    """
    seen: List[Tuple[int, Any, Any]] = []
    monkeypatch.setattr(
        code_executor,
        "_apply_rlimits",
        lambda timeout_s, *, mem_mb, cpu_s: seen.append((timeout_s, mem_mb, cpu_s)),
    )

    result = code_executor._exec_all(
        candidate_code="pass",
        setup_code="",
        tests=[],
        challenge=[],
        test_script=None,
        timeout_s=120,
        mem_mb=None,
        cpu_s=None,
    )

    assert seen == [(120, None, None)]
    assert result["total"] == 0


def test_a_failure_with_a_long_message_does_not_become_a_timeout() -> None:
    """The child's result has to fit the pipe: the parent reads it after the child ends."""
    score, info = code_executor.run_mbpp_tests(
        candidate_code="def f(x):\n    return x\n\n\ndef boom():\n    raise ValueError('x' * 200000)\n",
        ref_code=None,
        sample_meta={"test_list": ["assert f(1) == 1", "boom()", "assert f(1) == 2"]},
        timeout=5,
    )
    assert info["timed_out"] is False
    assert (info["passed"], info["total"]) == (1, 3)
    assert score == pytest.approx(1 / 3)
    assert all(len(text) < 1000 for text in info["fail_examples"])


def test_a_worker_that_never_reaches_the_program_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A child that starts by importing a main module that is not there ends before the program: no score is given."""
    if code_executor._get_mp_ctx().get_start_method() == "fork":
        pytest.skip("a forked child imports nothing when it starts")
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__spec__", None)
    monkeypatch.setattr(main, "__file__", str(tmp_path / "gone.py"), raising=False)
    with pytest.raises(RuntimeError, match="did not reach the program"):
        code_executor.run_mbpp_tests(
            candidate_code="def add(a, b):\n    return a + b",
            ref_code=None,
            sample_meta={"test_list": ["assert add(1, 2) == 3"]},
            timeout=5,
        )


def test_a_program_that_ends_its_worker_fails_its_tests() -> None:
    """Past its CPU budget the worker is killed: the program was reached, so it scores 0."""
    pytest.importorskip("resource")
    score, info = code_executor.run_mbpp_tests(
        candidate_code="def spin():\n    while True:\n        pass",
        ref_code=None,
        sample_meta={"test_list": ["spin()"]},
        timeout=1,
        cpu_s=1,
    )
    assert (score, info["passed"], info["total"]) == (0.0, 0, 1)


def test_the_order_of_a_set_is_the_same_in_every_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A program that returns `list(set(...))` keeps its score: the worker's string hashing has the seed 0."""
    monkeypatch.setenv("C3_CODE_MP_CTX", "spawn")
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    order = subprocess.run([sys.executable, "-c", "print(list(set('abcdefgh')))"], check=True, text=True,
                           capture_output=True, env={**os.environ, "PYTHONHASHSEED": "0"}).stdout.strip()
    score, info = code_executor.run_mbpp_tests(
        candidate_code="def letters():\n    return list(set('abcdefgh'))",
        ref_code=None,
        sample_meta={"test_list": [f"assert letters() == {order}"]},
        timeout=5,
    )
    assert (score, info["fail_examples"]) == (1.0, [])
    assert "PYTHONHASHSEED" not in os.environ


@pytest.mark.parametrize("end", ["<|im_end|>", "<|endoftext|>", "\n<|im_end|>", ""])
def test_a_message_as_the_generation_path_records_it_scores(end: str) -> None:
    """The Actor writes its program without a fence, and the recorded message ends in the end-of-turn text."""
    score, info = code_executor.run_mbpp_tests(
        candidate_code="def add(a, b):\n    return a + b" + end,
        ref_code=None,
        sample_meta={"test_list": ["assert add(1, 2) == 3"]},
        timeout=5,
    )
    assert (score, info["fail_examples"]) == (1.0, [])


@pytest.mark.parametrize("fence", ["```python\n", "```python3\n", "```py\n", "```\n", "```Python\n"])
def test_the_program_is_read_out_of_its_code_block(fence: str) -> None:
    assert code_executor._extract_code(f"Here it is:\n{fence}def f():\n    return 1\n```\nDone.") == (
        "def f():\n    return 1"
    )
