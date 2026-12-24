"""The group C3's per-message credit is standardized within (paper, Appendix B.2).

One question under the paper's 2 x 4 tree has 10 messages: 2 Reasoner alternatives
and 2 groups of 4 Actor alternatives. The credit of all 10 is standardized together,
which keeps the scale between decision points that the credit itself assigns. The
other scope, one group per decision point, is kept as a switch; the second test
states what it gives up.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="the credit is defined over torch tensors")

from c3.baselines.utils import c3_norm_group_ids, group_mean_std, standardize_within_groups  # noqa: E402

# Leaf rewards of two questions, 2 Reasoner alternatives x 4 Actor alternatives each.
QUESTIONS = (
    ((1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 0.0)),
    ((1.0, 1.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
)


def _credit(values, baseline):
    n = len(values)
    mean = sum(values) / n
    scale = n / (n - 1) if baseline == "loo" else 1.0
    return [(v - mean) * scale for v in values]


def _rows(baseline):
    """Credits in tree order, with the question id and the decision point id of each row."""
    credit, question, sibling = [], [], []
    group = 0
    for qid, tree in enumerate(QUESTIONS):
        for siblings in [[sum(leaves) / len(leaves) for leaves in tree], *map(list, tree)]:
            credit += _credit(siblings, baseline)
            question += [qid] * len(siblings)
            sibling += [group] * len(siblings)
            group += 1
    return torch.tensor(credit), torch.tensor(question), torch.tensor(sibling)


def _standardized(baseline, scope):
    credit, question, sibling = _rows(baseline)
    ids = c3_norm_group_ids(scope, question_ids=question, sibling_group_ids=sibling)
    return standardize_within_groups(credit, ids)


def test_the_default_group_is_the_whole_question() -> None:
    credit, question, sibling = _rows("loo")
    ids = c3_norm_group_ids(None, question_ids=question, sibling_group_ids=sibling)
    assert torch.equal(ids, question)
    out = standardize_within_groups(credit, ids)
    mean, std = group_mean_std(out, question)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-6)
    assert torch.allclose(std, torch.ones_like(std), atol=1e-4)
    # One factor per question: the ratio of any two credits of a question is unchanged.
    for qid in (0, 1):
        rows = question == qid
        scale = out[rows] / credit[rows]
        assert torch.allclose(scale, scale[0].expand_as(scale), rtol=1e-5)


def test_only_the_question_scope_tells_the_two_baselines_apart() -> None:
    """Leave-one-out credit is n / (n - 1) times the group-mean credit. One group per
    decision point divides that factor out; one group per question keeps it, because
    n is 2 at the Reasoner and 4 at the Actor."""
    assert torch.allclose(_standardized("loo", "sibling"), _standardized("full_mean", "sibling"), atol=1e-4)
    gap = (_standardized("loo", "question") - _standardized("full_mean", "question")).abs()
    assert float(gap.max()) > 0.1


def test_a_question_whose_runs_all_agree_gets_zero_credit() -> None:
    zeros = torch.zeros(10)
    ids = torch.zeros(10, dtype=torch.long)
    assert torch.equal(standardize_within_groups(zeros, ids), zeros)


def test_an_unknown_scope_is_refused() -> None:
    ids = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="c3_adv_norm_scope"):
        c3_norm_group_ids("batch", question_ids=ids, sibling_group_ids=ids)
