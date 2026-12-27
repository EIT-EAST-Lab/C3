# tests/unit/test_estimator.py
"""
c3/estimator.py is the estimator written a second time, for people who want it
without the training stack. These tests hold the two together: every function is
compared with the code the paper's training runs and analyses use, on synthetic
returns, so the file people copy cannot drift from the method.
"""

from __future__ import annotations

import ast
import doctest
import gzip
import json
import math
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from c3 import estimator as est
from c3.analysis.rebuild import e1_signal_noise, splithalf
from c3.baselines.utils import standardize_within_groups
from c3.credit.provider import _baseline_loo

SOURCE = Path(est.__file__)


def _binary_returns(rng: random.Random, n: int, counts) -> list:
    return [[float(rng.random() < p) for _ in range(c)]
            for p, c in zip([rng.random() for _ in range(n)], counts)]


def _record(returns) -> dict:
    return {"candidates": [{"j": j, "action_text": str(j), "returns": r} for j, r in enumerate(returns)]}


# -------------------------
# the file can be copied
# -------------------------


def test_the_file_imports_the_standard_library_only():
    names = set()
    for node in ast.walk(ast.parse(SOURCE.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import would break the copied file"
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names) | {"__future__"}


def test_a_copy_runs_on_its_own(tmp_path):
    copy = tmp_path / "my_c3.py"
    copy.write_text(SOURCE.read_text(encoding="utf-8"), encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", "-c",
                           "import sys; sys.path.insert(0, %r); import my_c3; print(my_c3.credits([[1, 1], [0, 0]]))"
                           % str(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[1.0, -1.0]"


def test_the_examples_in_the_docstrings():
    result = doctest.testmod(est)
    assert result.attempted >= 8
    assert result.failed == 0


# -------------------------
# Equation 4
# -------------------------


def test_credits_are_the_trainer_s_leave_one_out_credits():
    rng = random.Random(0)
    for n in (2, 3, 4, 8):
        returns = _binary_returns(rng, n, [4] * n)
        means = torch.tensor([sum(r) / len(r) for r in returns], dtype=torch.float32)
        assert est.credits(returns) == pytest.approx((means - _baseline_loo(means)).tolist(), abs=1e-6)
        assert est.credits(returns) == pytest.approx(splithalf.loo_adv(means.tolist()).tolist(), abs=1e-6)


def test_unequal_counts_weight_every_other_alternative_by_its_own_count():
    returns = [[1.0, 0.0, 1.0], [0.0], [1.0, 1.0]]
    pooled_others = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]]
    expected = [np.mean(own) - np.mean(others) for own, others in zip(returns, pooled_others)]
    assert est.credits(returns) == pytest.approx(expected)


def test_credits_refuse_a_point_with_nothing_to_compare():
    with pytest.raises(ValueError):
        est.credits([[1.0, 0.0]])
    with pytest.raises(ValueError):
        est.credits([[1.0], []])


def test_credits_are_unbiased():
    """Alternatives drawn from the policy, credited against each other, average to the advantage."""
    rng = random.Random(7)
    value = {"good": 0.9, "fair": 0.5, "poor": 0.1}
    policy = ["good", "fair", "fair", "poor"]
    truth = {m: v - sum(value[p] for p in policy) / len(policy) for m, v in value.items()}
    seen = {m: [] for m in value}
    for _ in range(20000):
        point = est.measure(lambda: rng.choice(policy), lambda m: float(rng.random() < value[m]),
                            alternatives=3, continuations=2)
        for message, credit in zip(point.messages, point.credits):
            seen[message].append(credit)
    for message, credits in seen.items():
        error = np.std(credits) / math.sqrt(len(credits))
        assert np.mean(credits) == pytest.approx(truth[message], abs=5 * error)


# -------------------------
# the tree of the training runs, and the standardization
# -------------------------


def test_the_2_by_4_tree_gives_the_credits_of_the_two_roles():
    rewards = [[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
    reasoner, actor = est.tree_credits(rewards)
    assert reasoner == pytest.approx(est.credits(rewards))
    assert actor == pytest.approx([c for row in rewards for c in est.credits([[r] for r in row])])


def test_a_deeper_tree_credits_every_level_from_the_runs_below_it():
    rng = random.Random(3)
    tree = [[[float(rng.random() < 0.5) for _ in range(2)] for _ in range(3)] for _ in range(2)]
    planner, solver, checker = est.tree_credits(tree)
    assert planner == pytest.approx(est.credits([sum(branch, []) for branch in tree]))
    assert solver == pytest.approx([c for branch in tree for c in est.credits(branch)])
    assert len(checker) == 12


def test_a_single_alternative_gets_no_credit():
    reasoner, actor = est.tree_credits([[1.0, 0.0, 0.0, 1.0]])
    assert reasoner == [0.0]
    assert actor == pytest.approx([2 / 3, -2 / 3, -2 / 3, 2 / 3])


def test_standardize_is_the_trainer_s_standardization_within_a_question():
    rng = random.Random(1)
    questions = []
    for _ in range(3):
        tree = [[float(rng.random() < 0.5) for _ in range(4)] for _ in range(2)]
        questions.append(sum(est.tree_credits(tree), []))
    questions.append([0.0] * 10)
    ids = torch.tensor([q for q, credits in enumerate(questions) for _ in credits])
    flat = torch.tensor([c for credits in questions for c in credits], dtype=torch.float64)
    expected = standardize_within_groups(flat, ids).tolist()
    assert sum((est.standardize(credits) for credits in questions), []) == pytest.approx(expected, abs=1e-9)
    assert est.standardize([]) == []


# -------------------------
# measuring a workflow
# -------------------------


def test_measure_hands_every_alternative_its_own_continuations():
    messages = iter(["a", "b", "c"])
    played = []

    def play_out(message):
        played.append(message)
        return {"a": 1, "b": 0, "c": 0.5}[message]

    point = est.measure(lambda: next(messages), play_out, alternatives=3, continuations=2)
    assert point.messages == ["a", "b", "c"]
    assert played == ["a", "a", "b", "b", "c", "c"]
    assert point.values == [1.0, 0.0, 0.5]
    assert point.credits == pytest.approx([0.75, -0.75, 0.0])


def test_measure_runs_on_a_thread_pool():
    with ThreadPoolExecutor(8) as pool:
        point = est.measure(lambda: "m", lambda m: 1.0, alternatives=4, continuations=5, mapper=pool.map)
    assert [len(r) for r in point.returns] == [5] * 4
    assert point.credits == [0.0] * 4


@pytest.mark.parametrize("kwargs", [{"alternatives": 1}, {"continuations": 0}])
def test_measure_refuses_a_budget_with_no_comparison(kwargs):
    with pytest.raises(ValueError):
        est.measure(lambda: "m", lambda m: 1.0, **kwargs)


# -------------------------
# reliability
# -------------------------


def _cell(seed: int, points: int = 60, n: int = 4, c: int = 4) -> list:
    rng = random.Random(seed)
    return [_binary_returns(rng, n, [c] * n) for _ in range(points)]


def test_signal_and_noise_are_those_of_table_3():
    cell = _cell(5)
    signal, noise = est.signal_and_noise(cell)
    s, n, used = e1_signal_noise.decompose([_record(r) for r in cell])
    assert used == len(cell)
    assert signal == pytest.approx(s)
    assert noise / 4 == pytest.approx(n)
    assert est.reliability(signal, noise, 2) == pytest.approx(e1_signal_noise.implied_reliability(s, n))


def test_split_half_is_the_observed_reliability_of_table_1():
    cell = _cell(6) + [[[1.0] * 4] * 4]
    value, used = est.split_half(cell)
    expected = splithalf.cell_reliability([_record(r) for r in cell], n_random_splits=1, n_boot=10)
    assert used == expected.n_groups < len(cell)
    assert value == pytest.approx(expected.rel_evenodd)


def test_rank_agreement_is_spearman_with_ties():
    rng = random.Random(2)
    for _ in range(50):
        a = [rng.randrange(4) for _ in range(6)]
        b = [rng.randrange(4) for _ in range(6)]
        if len(set(a)) > 1 and len(set(b)) > 1:
            assert est.rank_agreement(a, b) == pytest.approx(stats.spearmanr(a, b).statistic)
    assert est.rank_agreement([1, 1, 1], [1, 2, 3]) is None
    with pytest.raises(ValueError):
        est.rank_agreement([1, 2], [1, 2, 3])


def test_the_budget_of_a_target_reliability():
    # Section 3: sigma2 = 0.1959 and S = 0.003243 at the 10-agent chain's opening decision point.
    assert est.continuations_for(0.5, 0.003243, 0.1959) == 61
    c = est.continuations_for(0.8, 0.077, 0.092)
    assert est.reliability(0.077, 0.092, c) >= 0.8 > est.reliability(0.077, 0.092, c - 1)
    assert est.continuations_for(0.9, 1.0, 1.0) == 9
    assert est.continuations_for(0.5, 0.0, 1.0) == math.inf
    with pytest.raises(ValueError):
        est.continuations_for(1.0, 1.0, 1.0)


# -------------------------
# command line
# -------------------------


def test_the_command_reads_plain_returns_and_the_records_of_the_drivers(tmp_path, capsys):
    cell = _cell(9)
    plain = tmp_path / "plain.jsonl"
    plain.write_text("".join(json.dumps({"returns": r}) + "\n" for r in cell), encoding="utf-8")
    packed = tmp_path / "buckets.jsonl.gz"
    with gzip.open(packed, "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(_record(r)) + "\n" for r in cell)
    assert est.main([str(plain)]) == 0
    first = capsys.readouterr().out
    assert est.main([str(packed)]) == 0
    assert capsys.readouterr().out == first
    assert "decision points                        60" in first
    assert "%.2f" % est.split_half(cell)[0] in first
