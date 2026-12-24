# tests/unit/test_rebuild_e1b_budget.py
"""The variance law across budgets: Table R3, and the budgets of Section 3.

Pinned here: the law's two formulas on numbers done by hand, the agreement of two
seeds against numpy's own correlation, that it follows the law on synthetic data
whose signal and noise are known, the pairing of the two seeds, and the summary
the command line writes from a tree in the layout of the drivers.

    python -m pytest tests/unit/test_rebuild_e1b_budget.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from c3.analysis.rebuild import e1b_budget as eb
from c3.analysis.rebuild.summary import DEFAULT_MANIFEST

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "scripts" / "70_rebuild"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import e1b_cells  # noqa: E402

SIGNAL, SIGMA2 = 0.02, 0.4


def _values(rng, points, alternatives=4):
    return [rng.normal(0.0, SIGNAL ** 0.5, size=alternatives) for _ in range(points)]


def _buckets(rng, values, c):
    """One seed's buckets: c continuations of every alternative around its true value."""
    return [{"question_id": "q%d" % q,
             "candidates": [{"action_text": "q%d-a%d" % (q, j), "returns": list(rng.normal(v, SIGMA2 ** 0.5, size=c))}
                            for j, v in enumerate(vs)]}
            for q, vs in enumerate(values)]


def _write(path: Path, buckets) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(b) + "\n" for b in buckets), encoding="utf-8")


def _tree(root: Path, points=200) -> None:
    """The three cells the module reads; every tenth point of the check has one alternative."""
    rng = np.random.default_rng(0)
    values = _values(rng, points)
    _write(root / "E1" / "c10" / "4b" / "sweep_n4" / "buckets.jsonl", _buckets(rng, values, 4))
    _write(root / "E1" / "a2" / "4b" / "sweep_n4" / "buckets.jsonl", _buckets(rng, [3 * v for v in values], 4))
    checked = [v[:1] if q % 10 == 0 else v for q, v in enumerate(values)]
    for tag in "AB":
        _write(root / "E1b_c10" / "c10" / "4b" / "n4_c64" / ("seed" + tag) / "buckets.jsonl", _buckets(rng, checked, 64))


def test_the_two_formulas_of_the_law():
    assert eb.law_agreement(0.01, 0.16, 16) == pytest.approx(0.5)
    assert eb.law_agreement(0.01, 0.16, 48) == pytest.approx(0.75)
    assert eb.continuations_for(0.01, 0.16, 0.5) == 16
    assert eb.continuations_for(0.01, 0.161, 0.5) == 17
    # The numbers of Section 3: sigma^2 / S = 60.4 on the 10-agent chain.
    needed = eb.continuations_for(0.003243, 0.1959, 0.5)
    assert needed == 61
    assert 4 * needed * eb.DOWNSTREAM_ROLES == 2196 and 4 * 4 * eb.DOWNSTREAM_ROLES == 144


def test_the_agreement_is_the_correlation_over_all_alternatives():
    rng = np.random.default_rng(1)
    values = _values(rng, 40)
    pairs = eb.paired_returns(_buckets(rng, values, 8), _buckets(rng, values, 8))

    def credits(side):
        out = []
        for point in pairs:
            q = np.asarray([np.mean(r[:4]) for r in point[side]])
            out.extend(q - (q.sum() - q) / (len(q) - 1))
        return out

    got = eb.pooled_agreement(pairs, 4, np.random.default_rng(0), n_boot=500)
    assert got["r"] == pytest.approx(np.corrcoef(credits(0), credits(1))[0, 1])
    assert got["ci_lo"] < got["r"] < got["ci_hi"]


def test_the_agreement_follows_the_law_on_known_signal_and_noise():
    rng = np.random.default_rng(2)
    values = _values(rng, 4000)
    pairs = eb.paired_returns(_buckets(rng, values, 64), _buckets(rng, values, 64))
    for c in eb.BUDGETS:
        got = eb.pooled_agreement(pairs, c, np.random.default_rng(0), n_boot=2)
        assert got["r"] == pytest.approx(eb.law_agreement(SIGNAL, SIGMA2, c), abs=0.03), c


def test_the_pairing_follows_seed_a_and_refuses_other_alternatives():
    rng = np.random.default_rng(3)
    values = _values(rng, 5)
    a, b = _buckets(rng, values, 2), _buckets(rng, values, 2)
    pairs = eb.paired_returns(a, list(reversed(b))[:-1])  # seed B lacks the first question of A
    assert [p[0] for p in pairs] == [[c["returns"] for c in x["candidates"]] for x in a[1:]]
    b[2]["candidates"][0]["action_text"] = "another message"
    with pytest.raises(ValueError, match="q2"):
        eb.paired_returns(a, b)


def test_the_command_writes_the_keys_of_the_paper(tmp_path, capsys):
    root = tmp_path / "results"
    _tree(root)
    out = tmp_path / "summary.json"
    assert eb.main(["--results", str(root), "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    schema = json.loads(Path(DEFAULT_MANIFEST).read_text(encoding="utf-8"))
    assert set(doc["keys"]) == {key for key in schema if key.startswith("E1b.budget.")}

    values = {key[len("E1b.budget.c10.4b."):]: entry["value"] for key, entry in doc["keys"].items()}
    assert (values["points"], values["points_used"]) == (200, 180)
    for c in eb.BUDGETS:
        assert values["rel_pred.c%d" % c] == pytest.approx(
            eb.law_agreement(values["signal_var"], values["sigma2_single"], c))
        assert values["agree.c%d.ci_lo" % c] < values["agree.c%d" % c] < values["agree.c%d.ci_hi" % c]
    assert values["sigma2_single_c64"] == pytest.approx(SIGMA2, rel=0.05)
    assert values["msgs_rel50"] == 36 * values["c_for_rel50"]
    assert doc["keys"]["E1b.budget.signal_ratio_a2_c10"]["value"] > 4
    assert "predicted %.2f, observed %.2f" % (values["rel_pred.c64"], values["agree.c64"]) in capsys.readouterr().out


def test_a_partial_tree_writes_the_part_it_supports(tmp_path, capsys):
    root = tmp_path / "results"
    _tree(root, points=20)
    (root / "E1b_c10" / "c10" / "4b" / "n4_c64" / "seedB" / "buckets.jsonl").unlink()
    out = tmp_path / "summary.json"
    assert eb.main(["--results", str(root), "--out", str(out)]) == 0
    keys = json.loads(out.read_text(encoding="utf-8"))["keys"]
    assert "E1b.budget.c10.4b.rel_pred.c64" in keys
    assert not [key for key in keys if ".agree." in key or key.endswith("_c64")]
    assert "skip the check at 64 continuations" in capsys.readouterr().err


def test_a_check_with_fewer_continuations_is_refused(tmp_path, capsys):
    root = tmp_path / "results"
    _tree(root, points=20)
    path = root / "E1b_c10" / "c10" / "4b" / "n4_c64" / "seedB" / "buckets.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[3]["candidates"][1]["returns"].pop()
    _write(path, rows)
    assert eb.main(["--results", str(root), "--out", str(tmp_path / "summary.json")]) == 2
    assert "fewer than 64 continuations" in capsys.readouterr().err


def test_the_grid_driver_writes_the_check_where_the_module_reads_it(capsys):
    assert e1b_cells.main(["--model_root", "/m", "--results_root", "/r", "--dry-run", "--workflow", "c10",
                           "--ns", "4", "--cs", "64", "--tree", eb.CHECK_TREE]) == 0
    printed = capsys.readouterr().out
    for tag in "AB":
        assert "--out /r/E1b_c10/c10/4b/n4_c64/seed%s/buckets.jsonl" % tag in printed
    assert "configs/tasks/math_c10.yaml" in printed and "--target_role reader" in printed
