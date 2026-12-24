# tests/unit/test_rebuild_e6.py
"""C3's credit on code and on search, Table R6: the driver of its cells and their aggregation.

The driver's eight commands are paper-facing facts (Appendix B.10): the measured
roles, the budgets, the seeds and the reuse of the first seed's alternatives. The
aggregation is read on synthetic cells in the driver's layout, against the
functions the math workflows are read with.

    python -m pytest tests/unit/test_rebuild_e6.py -q
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import yaml
from scipy import stats

from c3.analysis.rebuild import aggregate_e6 as a6
from c3.analysis.rebuild import noise_law, splithalf
from c3.analysis.rebuild.summary import DEFAULT_MANIFEST
from c3.task.config import load_task

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "scripts" / "70_rebuild"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import e6_cells  # noqa: E402


def _commands(capsys, *extra: str) -> List[List[str]]:
    assert e6_cells.main(["--model_root", "/models", "--results_root", "/r", "--dry-run", *extra]) == 0
    return [shlex.split(line) for line in capsys.readouterr().out.splitlines() if line and not line.startswith("#")]


def _flag(argv: List[str], name: str) -> str:
    return argv[argv.index(name) + 1]


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------


def test_the_eight_cells_of_the_table(capsys):
    cells = {_flag(a, "--out"): (_flag(a, "--target_role"), _flag(a, "--next_role"), _flag(a, "--split"),
                                 _flag(a, "--num_candidates"), _flag(a, "--num_completions"), _flag(a, "--seed"))
             for a in _commands(capsys)}
    code = ("reasoner", "actor", "CODEPOOL", "4")
    first = ("searcher_a", "searcher_b", "SEARCHPOOL", "4")
    second = ("searcher_b", "answerer", "SEARCHPOOL", "4")
    assert cells == {
        "/r/E6/code/4b/reasoner/seedA/buckets.jsonl": code + ("4", "0"),
        "/r/E6/code/4b/reasoner/seedB/buckets.jsonl": code + ("4", "2002"),
        "/r/E6/code/4b/reasoner/reference/buckets.jsonl": code + ("16", "3003"),
        "/r/E6/search/4b/searcher_a/seedA/buckets.jsonl": first + ("4", "0"),
        "/r/E6/search/4b/searcher_a/seedB/buckets.jsonl": first + ("4", "2002"),
        "/r/E6/search/4b/searcher_a/reference/buckets.jsonl": first + ("16", "3003"),
        "/r/E6/search/4b/searcher_b/seedA/buckets.jsonl": second + ("4", "0"),
        "/r/E6/search/4b/searcher_b/seedB/buckets.jsonl": second + ("4", "2002"),
    }


def test_every_cell_but_the_first_seed_reuses_its_alternatives(capsys):
    done = []
    for argv in _commands(capsys):
        out = Path(_flag(argv, "--out"))
        if out.parent.name == "seedA":
            assert "--reuse_candidates_from" not in argv
        else:
            source = Path(_flag(argv, "--reuse_candidates_from"))
            assert source == out.parent.parent / "seedA" / "buckets.jsonl" and source in done
        done.append(out)


def test_the_roles_and_the_pools_are_those_of_the_task_files():
    for position in e6_cells.POSITIONS:
        task = REPO_ROOT / e6_cells.TASKS[position.workflow]
        roles = {role.name: role for role in load_task(str(task)).roles}
        assert position.role in (roles[position.next_role].depends_on or ())
        suites = {s["name"]: s["path"] for s in yaml.safe_load(task.read_text(encoding="utf-8"))["environment"]["eval_suites"]}
        assert suites[e6_cells.SPLITS[position.workflow]].endswith("pool_informative.jsonl")
        ids = json.loads((REPO_ROOT / a6.POOL_IDS[position.workflow]).read_text(encoding="utf-8"))["unique_ids"]
        assert len(ids) <= e6_cells.LIMIT


def test_the_engine_settings_lead_the_command_and_yield_to_the_environment(capsys, monkeypatch):
    for name in ("C3_VLLM_MAX_NUM_SEQS", "C3_VLLM_MAX_MODEL_LEN"):
        monkeypatch.delenv(name, raising=False)
    code, search = _commands(capsys, "--only", "code")[0], _commands(capsys, "--only", "search")[0]
    assert code[:3] == ["env", "C3_VLLM_MAX_NUM_SEQS=256", "python"]
    assert search[:4] == ["env", "C3_VLLM_MAX_NUM_SEQS=256", "C3_VLLM_MAX_MODEL_LEN=16384", "python"]
    monkeypatch.setenv("C3_VLLM_MAX_NUM_SEQS", "32")
    assert _commands(capsys, "--only", "code")[0][1] == "C3_VLLM_MAX_NUM_SEQS=32"


def test_the_meta_says_what_the_cell_is(capsys):
    for argv in _commands(capsys):
        meta = json.loads(_flag(argv, "--meta_json"))
        assert meta["replays_per_alt"] == int(_flag(argv, "--num_completions"))
        assert meta["seed"] == int(_flag(argv, "--seed")) and meta["question_order_seed"] == 0
        assert meta["dataset"] == _flag(argv, "--split") and meta["include_real_as_j0"] is False
        assert (meta["temperature"], meta["top_p"], meta["top_k"]) == (0.7, 0.8, 20)


def test_only_takes_a_workflow(capsys):
    assert len(_commands(capsys, "--only", "code")) == 3
    assert len(_commands(capsys, "--only", "search")) == 5
    assert e6_cells.main(["--model_root", "/m", "--dry-run", "--only", "math"]) == 2


def test_a_cell_waits_for_the_alternatives_it_reuses(tmp_path, monkeypatch, capsys):
    ran = []

    class Failed:
        returncode = 1

    monkeypatch.setattr("subprocess.run", lambda argv, **_: ran.append(argv) or Failed())
    assert e6_cells.main(["--model_root", "/m", "--results_root", str(tmp_path), "--only", "code"]) == 1
    assert len(ran) == 1 and _flag(ran[0], "--seed") == "0"
    out = capsys.readouterr().out
    assert "[e6_cells] (1/3) code/4b/reasoner/seedA" in out
    assert out.count("REFUSED: it reuses the alternatives of") == 2


# ---------------------------------------------------------------------------
# the aggregation
# ---------------------------------------------------------------------------


def _cell(rng, points: int, c: int, *, texts: bool = True) -> List[Dict]:
    """Binary returns whose success rate is the alternative's own; one point in five has one alternative."""
    truth = np.random.default_rng(7).uniform(0.1, 0.9, size=(points, 4))
    return [{"question_id": "q%d" % q, "candidates": [
        {"action_text": "q%d-a%d" % (q, j) if texts else "x", "returns": [float(v) for v in rng.random(c) < truth[q, j]]}
        for j in range(1 if q % 5 == 0 else 4)]} for q in range(points)]


def _write(path: Path, buckets) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(b) + "\n" for b in buckets), encoding="utf-8")


@pytest.fixture()
def tree(tmp_path) -> Path:
    root = tmp_path / "results" / "E6"
    rng = np.random.default_rng(0)
    for position in e6_cells.POSITIONS:
        for run in position.runs:
            _write(root / position.workflow / "4b" / position.role / run.name / "buckets.jsonl",
                   _cell(rng, 60, run.completions))
    return root


def _summary(root: Path, tmp_path: Path) -> dict:
    out = tmp_path / "summary.json"
    assert a6.main(["--results", str(root), "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_the_readings_are_those_of_the_math_workflows(tree, tmp_path, capsys):
    keys = _summary(tree, tmp_path)["keys"]
    schema = json.loads(Path(DEFAULT_MANIFEST).read_text(encoding="utf-8"))
    assert set(keys) == {key for key in schema if key.startswith("E6.")}

    base = tree / "search" / "4b" / "searcher_a"
    seed_a, seed_b, reference = (splithalf.load_buckets(str(base / name / "buckets.jsonl"))
                                 for name in ("seedA", "seedB", "reference"))
    cell = splithalf.cell_reliability(seed_a)
    value = {name: keys["E6.search.4b.searcher_a." + name]["value"] for name in
             ("rel", "rel_ci_lo", "rel_ci_hi", "noise_ratio", "ref_rank_corr", "n_points", "continuations")}
    assert (value["rel"], value["rel_ci_lo"], value["rel_ci_hi"]) == (cell.rel_evenodd, cell.rel_ci_lo, cell.rel_ci_hi)
    assert value["noise_ratio"] == noise_law.cell_noise_ratio(seed_a, seed_b)["ratio"]
    assert value["ref_rank_corr"] == a6.reference_rank_correlation(seed_a, reference)[0]
    assert (value["n_points"], value["continuations"]) == (60, 4 * (12 + 4 * 48))
    assert "Search, searcher B   reliability" in capsys.readouterr().out


def test_the_pool_counts_are_those_of_the_shipped_lists(tree, tmp_path):
    keys = _summary(tree, tmp_path)["keys"]
    assert keys["E6.pool.code.informative"]["value"] == 73
    assert (keys["E6.pool.search.screened"]["value"], keys["E6.pool.search.informative"]["value"]) == (6000, 344)
    assert keys["E6.pool.code.informative"]["source"] == ["configs/data/pool_code_ids.json"]


def test_the_held_out_points_follow_the_critics_rule():
    """`e4_critic.py split` holds out the first round(fraction * eligible) of the same permutation."""
    buckets = _cell(np.random.default_rng(1), 60, 4)
    eligible = [b for b in buckets if len(b["candidates"]) >= 2]
    order = np.random.RandomState(0).permutation(len(eligible))
    assert a6.heldout_points(buckets, count=10) == [eligible[i] for i in sorted(order[:10])]
    assert len(a6.heldout_points(buckets)) == len(eligible) - 1  # a pool below 100 keeps one back
    assert a6.heldout_points([]) == []


def test_the_reference_correlation_by_hand():
    def point(q, means):
        return {"question_id": q, "candidates": [{"action_text": str(j), "returns": [m, m]} for j, m in enumerate(means)]}

    ours = [point("q0", [0.0, 0.5, 1.0]), point("q1", [1.0, 0.0, 0.5]), point("q2", [0.5, 0.5, 0.5]),
            point("q3", [0.2, 0.1, 0.9])]
    theirs = [point("q0", [0.1, 0.6, 0.9]), point("q1", [0.0, 0.4, 0.8]), point("q2", [0.1, 0.2, 0.3]),
              point("q3", [0.2, 0.1, 0.9])]
    held = {b["question_id"] for b in a6.heldout_points(ours)}
    assert len(held) == 3
    by_question = {"q0": 1.0, "q1": stats.spearmanr([1.0, 0.0, 0.5], [0.0, 0.4, 0.8]).statistic, "q3": 1.0}
    read = [by_question[q] for q in held if q in by_question]  # q2 orders nothing on our side
    rho, points, n_held = a6.reference_rank_correlation(ours, theirs)
    assert rho == pytest.approx(np.mean(read)) and (points, n_held) == (len(read), 3)


def test_a_reference_of_other_alternatives_is_refused(tree, tmp_path, capsys):
    path = tree / "code" / "4b" / "reasoner" / "reference" / "buckets.jsonl"
    _write(path, _cell(np.random.default_rng(3), 60, 16, texts=False))
    assert a6.main(["--results", str(tree), "--out", str(tmp_path / "s.json")]) == 2
    assert "does not carry the alternatives" in capsys.readouterr().err
    _write(path, _cell(np.random.default_rng(3), 10, 16))
    assert a6.main(["--results", str(tree), "--out", str(tmp_path / "s.json")]) == 2
    assert "the reference has no question" in capsys.readouterr().err


def test_a_partial_tree_writes_the_readings_it_supports(tree, tmp_path, capsys):
    (tree / "code" / "4b" / "reasoner" / "seedA" / "buckets.jsonl").unlink()
    (tree / "search" / "4b" / "searcher_a" / "reference" / "buckets.jsonl").unlink()
    keys = _summary(tree, tmp_path)["keys"]
    assert not [key for key in keys if key.startswith(("E6.code.", "E6.pool.code."))]
    assert "E6.search.4b.searcher_a.noise_ratio" in keys and "E6.search.4b.searcher_a.ref_rank_corr" not in keys
    err = capsys.readouterr().err
    assert "skip E6.code.4b.reasoner" in err and "skip E6.search.4b.searcher_a.ref_rank_corr" in err
    assert "searcher_b.ref_rank_corr" not in err  # the paper has no reference there
