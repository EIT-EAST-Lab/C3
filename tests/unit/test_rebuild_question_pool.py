"""Tests for scripts/70_rebuild/question_pool.py, the selection of the question pool.

The probe is a handful of synthetic buckets, so every count is read off by hand.
What is pinned: a question qualifies when its rewards are not all equal, the pool
is the first qualifying questions in the order of the question file, the ids are
the ones the pool builder computes, and a short or a mixed probe is refused.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "70_rebuild" / "question_pool.py"

_spec = importlib.util.spec_from_file_location("question_pool", SCRIPT)
assert _spec is not None and _spec.loader is not None
pool = importlib.util.module_from_spec(_spec)
sys.modules["question_pool"] = pool
_spec.loader.exec_module(pool)

from c3.analysis.rebuild.pool_ids import row_id  # noqa: E402

#: (problem statement, the returns of its two alternatives)
PROBE = [
    ("What is 1 + 1?", [[1, 1], [1, 1]]),        # always solved
    ("What is 2 + 2?", [[1, 0], [1, 1]]),        # differs inside one alternative
    ("What is 3 + 3?", [[0, 0], [0, 0]]),        # never solved
    ("What is 4 + 4?", [[0, 0], [1, 1]]),        # differs between the alternatives
    ("What is 5 +  5?", [[0, 1], [0, 0]]),       # differs, with a doubled space in the statement
]


def _bucket(question: str, returns: List[List[float]], **meta: Any) -> Dict[str, Any]:
    base = {"workflow": "a2", "pretrain": "/models/Qwen3-4B-Instruct-2507", "n_alternatives": 2,
            "replays_per_alt": 2, "seed": 7}
    return {
        "restart": {"question": question},
        "candidates": [{"returns": [float(v) for v in alternative]} for alternative in returns],
        "meta": {**base, **meta},
    }


def _write(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _files(tmp_path: Path) -> Dict[str, Path]:
    # The buckets are written in another order than the question file.
    buckets = _write(tmp_path / "buckets.jsonl", [_bucket(q, r) for q, r in reversed(PROBE)])
    questions = _write(tmp_path / "questions.jsonl",
                       [{"input": q.replace("5 +  5", "5 + 5"), "answer": "0"} for q, _r in PROBE])
    return {"buckets": buckets, "questions": questions, "out": tmp_path / "ids.json"}


def _run(files: Dict[str, Path], *extra: str) -> int:
    return pool.main(["--buckets", str(files["buckets"]), "--questions", str(files["questions"]),
                      "--out", str(files["out"]), *extra])


def test_the_pool_is_the_first_questions_whose_rewards_differ(tmp_path: Path) -> None:
    files = _files(tmp_path)
    assert _run(files, "--take", "2") == 0
    document = json.loads(files["out"].read_text(encoding="utf-8"))
    assert document["source"] == "MATH-test"
    assert document["screen"] == {
        "workflow": "a2", "model": "Qwen3-4B-Instruct-2507", "n": 2, "c": 2, "seed": 7,
        "screened": 5, "informative": 3, "taken": 2,
    }
    assert document["unique_ids"] == [row_id({"input": "What is 2 + 2?"}), row_id({"input": "What is 4 + 4?"})]


def test_take_zero_keeps_every_question_that_qualifies(tmp_path: Path) -> None:
    files = _files(tmp_path)
    assert _run(files, "--take", "0") == 0
    document = json.loads(files["out"].read_text(encoding="utf-8"))
    assert document["screen"]["taken"] == document["screen"]["informative"] == len(document["unique_ids"]) == 3


def test_a_statement_that_differs_in_whitespace_only_is_the_same_question(tmp_path: Path) -> None:
    files = _files(tmp_path)
    assert _run(files, "--take", "3") == 0
    document = json.loads(files["out"].read_text(encoding="utf-8"))
    assert document["unique_ids"][-1] == row_id({"input": "What is 5 + 5?"})


def test_a_probe_with_too_few_qualifying_questions_writes_nothing(tmp_path: Path, capsys) -> None:
    files = _files(tmp_path)
    assert _run(files, "--take", "4") == 1
    assert "only 3 of the 5 questions qualify" in capsys.readouterr().err
    assert not files["out"].exists()


def test_buckets_of_two_probes_are_refused(tmp_path: Path, capsys) -> None:
    files = _files(tmp_path)
    _write(files["buckets"], [_bucket(q, r, seed=index) for index, (q, r) in enumerate(PROBE)])
    assert _run(files, "--take", "2") == 2
    assert "disagree on the seed" in capsys.readouterr().err
    assert not files["out"].exists()


@pytest.mark.parametrize("path,name", [
    ("/models/Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507"),
    ("/cache/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f/", "Qwen3-4B-Instruct-2507"),
])
def test_the_model_is_named_without_the_machine_path(path: str, name: str) -> None:
    assert pool._model_name(path) == name
