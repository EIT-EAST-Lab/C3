# c3/analysis/rebuild/e1b_budget.py
"""
The variance law across budgets: Table R3, and the budgets of Section 3.

    python -m c3.analysis.rebuild.e1b_budget --results results --out results/E1b_c10/summary.json

Two independent estimates of the leave-one-out credits of a decision point, from
c continuations per alternative each, agree with the correlation

    S / (S + sigma^2 / c),

with S the variance of the alternatives' true values and sigma^2 the variance of
one continuation's return. Both are read off the 4-continuation sweep cell of the
workflow, the signal and noise of Table 3 (`e1_signal_noise.decompose`,
sigma^2 = 4 N), so the law states the agreement at every budget, and the budget a
target agreement needs, before any further run.

The run that checks it is one cell of the grid driver, on the 10-agent chain at
its opening decision point: the 500 questions of the sweep, 4 alternatives, 64
continuations of each under two seeds, the second seed on the alternatives of the
first. It has a tree of its own, because `aggregate_e1b` names a cell by (n, c)
alone.

    python scripts/70_rebuild/e1b_cells.py --model_root /models --results_root results \
        --workflow c10 --ns 4 --cs 64 --tree E1b_c10

Read from `--results`:

    E1/c10/4b/sweep_n4/buckets.jsonl                 S and sigma^2 of the 10-agent chain
    E1/a2/4b/sweep_n4/buckets.jsonl                  S of the 2-agent chain
    E1b_c10/c10/4b/n4_c64/seed{A,B}/buckets.jsonl    the check

The agreement observed at a budget c is the Pearson correlation of the two seeds'
credits from their first c continuations, over the alternatives of every decision
point that has two or more. Its interval is the 95 percent percentile interval of
a bootstrap over decision points. The part whose files are missing is left out,
with a line on stderr.

Only numpy and the standard library are imported (through this package).
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import e1_signal_noise as sn
from . import splithalf as sh
from .aggregate_e1 import SummaryBuilder, build_parser
from .summary import load_manifest, source_path

__all__ = [
    "BUDGETS",
    "law_agreement",
    "continuations_for",
    "paired_returns",
    "pooled_agreement",
    "build_budget_summary",
    "main",
]

WORKFLOW = "c10"
MODEL = "4b"
N_ALTERNATIVES = 4
#: Roles after the opening one, each of which writes one message per continuation.
DOWNSTREAM_ROLES = 9
#: The workflow whose signal the 10-agent chain's is compared with in Section 3.
REFERENCE_WORKFLOW = "a2"

#: Continuations per alternative: the measured cells of the paper, and the check.
PAPER_CONTINUATIONS = 4
CHECK_CONTINUATIONS = 64
BUDGETS = (4, 8, 16, 32, 64)
#: The agreement Section 3 prices.
TARGET = 0.5

CHECK_TREE = "E1b_c10"
PREFIX = "E1b.budget.%s.%s" % (WORKFLOW, MODEL)

#: The bootstrap of Table R3: its resamples, its seed, and how many readings of the
#: same points its random stream carried before the ones of the table. With the
#: three, the intervals come out as the paper prints them.
N_BOOT = 2000
SEED = 20261109
READINGS_BEFORE = 6

Returns = List[List[float]]


def law_agreement(signal: float, sigma2: float, c: float) -> float:
    """S / (S + sigma^2 / c): the correlation of two estimates from c continuations each."""
    return float(signal) / (float(signal) + float(sigma2) / float(c))


def continuations_for(signal: float, sigma2: float, target: float) -> int:
    """The fewest continuations per alternative at which the law gives `target` or more."""
    return int(math.ceil(target / (1.0 - target) * float(sigma2) / float(signal)))


def paired_returns(buckets_a: Sequence[Mapping[str, Any]], buckets_b: Sequence[Mapping[str, Any]]
                   ) -> List[Tuple[Returns, Returns]]:
    """The returns per alternative of every decision point both seeds measured, in the order of the first.

    ValueError when a point's alternatives are not the same texts in the same order
    under both seeds: their credits would then differ by more than continuations.
    """
    by_question = {str(b.get("question_id")): b for b in buckets_b}
    out = []
    for a in buckets_a:
        b = by_question.get(str(a.get("question_id")))
        if b is None:
            continue
        texts_a, texts_b = ([cand.get("action_text") for cand in bucket.get("candidates") or []] for bucket in (a, b))
        if texts_a != texts_b:
            raise ValueError("the second seed does not carry the first seed's alternatives at question %s"
                             % a.get("question_id"))
        out.append((sh.candidate_returns(a), sh.candidate_returns(b)))
    return out


def pooled_agreement(pairs: Sequence[Tuple[Returns, Returns]], c: int, rng: np.random.Generator, *,
                     n_boot: int = N_BOOT) -> Dict[str, float]:
    """The two seeds' agreement at c continuations: {r, ci_lo, ci_hi}.

    Every decision point of `pairs` has two alternatives or more and c continuations
    of each under both seeds. It enters with the leave-one-out credits of its
    alternatives, from the first c continuations; the correlation runs over all the
    alternatives together, and the bootstrap resamples decision points.
    """
    moments = []
    for sides in pairs:
        x, y = (sh.loo_adv([float(np.mean(r[:c])) for r in side]) for side in sides)
        moments.append([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])
    sums = np.asarray(moments, dtype=float)

    def pearson(total: np.ndarray) -> np.ndarray:
        n, sx, sy, sxx, syy, sxy = np.moveaxis(total, -1, 0)
        return (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))

    draws = pearson(sums[rng.integers(0, len(sums), size=(n_boot, len(sums)))].sum(axis=1))
    return {"r": float(pearson(sums.sum(axis=0))),
            "ci_lo": float(np.percentile(draws, sh.CI_LO_PCT)), "ci_hi": float(np.percentile(draws, sh.CI_HI_PCT))}


def _signal_sigma2(path: str, c: int) -> Tuple[float, float, int]:
    """(S, sigma^2, decision points) of a cell with c continuations per alternative."""
    signal, noise, points = sn.decompose(sh.load_buckets(path))
    return signal, c * noise, points


def build_budget_summary(results: str, manifest: Mapping[str, Any], *, stream=None) -> SummaryBuilder:
    """The keys of Table R3 and of the budgets of Section 3 that the tree supports."""
    builder = SummaryBuilder("E1b", "c3.analysis.rebuild.e1b_budget", manifest, stream=stream,
                             extra={"results_root": source_path(results)})
    e1 = os.path.join(results, "E1")
    sweep, reference = (sn.bucket_path(e1, workflow, MODEL, N_ALTERNATIVES)
                        for workflow in (WORKFLOW, REFERENCE_WORKFLOW))
    if not os.path.isfile(sweep):
        builder.note("skip %s: no %s, whose signal and noise the law needs" % (PREFIX, source_path(sweep)))
        return builder

    signal, sigma2, points = _signal_sigma2(sweep, PAPER_CONTINUATIONS)
    if not signal > 0:
        raise ValueError("the signal of %s is %.6f, and the law needs a positive one" % (source_path(sweep), signal))
    src = source_path(sweep)

    def put(name: str, value: Any, note: str, *, n: int = points, source: Any = src) -> None:
        builder.add("%s.%s" % (PREFIX, name), value, n=n, source=source, note=note)

    put("signal_var", signal, "S, the variance of the alternatives' true values")
    put("sigma2_single", sigma2, "sigma^2 = %d N, the variance of one continuation's return" % PAPER_CONTINUATIONS)
    put("sigma2_over_signal_var", sigma2 / signal, "sigma^2 / S")
    needed = continuations_for(signal, sigma2, TARGET)
    put("c_for_rel50", needed, "the fewest continuations per alternative at which the law gives %.1f" % TARGET)
    for name, c in (("msgs_rel50", needed), ("msgs_paper", PAPER_CONTINUATIONS)):
        put(name, N_ALTERNATIVES * c * DOWNSTREAM_ROLES, "%d alternatives x %d continuations x %d downstream roles"
            % (N_ALTERNATIVES, c, DOWNSTREAM_ROLES))
    for c in BUDGETS:
        put("rel_pred.c%d" % c, law_agreement(signal, sigma2, c),
            "S / (S + sigma^2 / %d) from the %d-continuation cell" % (c, PAPER_CONTINUATIONS))
    if os.path.isfile(reference):
        builder.add("E1b.budget.signal_ratio_%s_%s" % (REFERENCE_WORKFLOW, WORKFLOW),
                    _signal_sigma2(reference, PAPER_CONTINUATIONS)[0] / signal, n=points,
                    source=[source_path(reference), src], note="S of the 2-agent chain over S of the 10-agent chain")
    else:
        builder.note("skip the signal ratio: no %s" % source_path(reference))

    cell = os.path.join(results, CHECK_TREE, WORKFLOW, MODEL, "n%d_c%d" % (N_ALTERNATIVES, CHECK_CONTINUATIONS))
    seeds = [os.path.join(cell, "seed%s" % tag, "buckets.jsonl") for tag in "AB"]
    absent = [source_path(path) for path in seeds if not os.path.isfile(path)]
    if absent:
        builder.note("skip the check at %d continuations: no %s" % (CHECK_CONTINUATIONS, ", ".join(absent)))
        return builder
    pairs = paired_returns(*(sh.load_buckets(path) for path in seeds))
    used = [pair for pair in pairs if len(pair[0]) >= 2]
    if not used or any(len(r) < CHECK_CONTINUATIONS for pair in used for side in pair for r in side):
        raise ValueError("%s: no decision point has two alternatives, or one of them has fewer than %d continuations"
                         % (source_path(cell), CHECK_CONTINUATIONS))
    both = [source_path(path) for path in seeds]
    put("points", len(pairs), "decision points measured under both seeds", n=len(pairs), source=both)
    put("points_used", len(used), "decision points with two alternatives or more", n=len(used), source=both)
    rng = np.random.default_rng(SEED)
    rng.integers(0, len(used), size=(READINGS_BEFORE * N_BOOT, len(used)))
    for c in BUDGETS:
        got = pooled_agreement(used, c, rng)
        put("agree.c%d" % c, got["r"], "Pearson correlation of the two seeds' credits from %d continuations" % c,
            n=len(used), source=both)
        for bound in ("ci_lo", "ci_hi"):
            put("agree.c%d.%s" % (c, bound), got[bound], "percentile bootstrap over decision points, B=%d" % N_BOOT,
                n=len(used), source=both)
    signal_c64, sigma2_c64, points_c64 = _signal_sigma2(seeds[0], CHECK_CONTINUATIONS)
    put("signal_var_c64", signal_c64, "S from the %d continuations of seed A" % CHECK_CONTINUATIONS,
        n=points_c64, source=both[:1])
    put("sigma2_single_c64", sigma2_c64, "sigma^2 from the %d continuations of seed A" % CHECK_CONTINUATIONS,
        n=points_c64, source=both[:1])
    return builder


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser("E1b")
    ap.prog = "python -m c3.analysis.rebuild.e1b_budget"
    ap.description = "The variance law across budgets (Table R3) and the budgets of Section 3."
    args = ap.parse_args(argv)
    try:
        builder = build_budget_summary(args.results, load_manifest(args.manifest))
    except ValueError as exc:
        print("[e1b_budget] ERROR: %s" % exc, file=sys.stderr)
        return 2
    builder.write(args.out)

    def value(name: str) -> str:
        entry = builder.keys.get("%s.%s" % (PREFIX, name))
        return "%.2f" % entry["value"] if entry else "n/a"

    for c in BUDGETS:
        print("  c = %-3d predicted %s, observed %s [%s, %s]"
              % (c, value("rel_pred.c%d" % c), value("agree.c%d" % c),
                 value("agree.c%d.ci_lo" % c), value("agree.c%d.ci_hi" % c)))
    print("wrote %d key(s) to %s" % (len(builder.keys), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
