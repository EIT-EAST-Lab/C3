# c3/analysis/rebuild/aggregate_e6.py
"""
E6 aggregation: C3's credit on the coding and the search workflow, Table R6.

    python -m c3.analysis.rebuild.aggregate_e6 --results results/E6 --out results/E6/summary.json

Directory layout, the one `scripts/70_rebuild/e6_cells.py` writes:

    <results>/<workflow>/<model>/<role>/{seedA,seedB,reference}/buckets.jsonl

    code      reasoner
    search    searcher_a, searcher_b (which has no reference)

Three readings per decision point, each by the function that reads it on math:

- split-half reliability with its 95 percent bootstrap interval, on seedA
  (`splithalf.cell_reliability`, the protocol of Table 1);
- observed over predicted noise, on seedA and seedB, which share their
  alternatives (`noise_law.cell_noise_ratio`, the protocol of Table 3);
- rank correlation of seedA's credit with the reference of 16 continuations
  (`reference_rank_correlation`, the protocol of Appendix B.7): the Spearman
  correlation of the alternatives' mean returns at each held-out decision point,
  averaged over the points at which both sides order the alternatives. The
  held-out points are 100 of the points that have two alternatives or more, drawn
  by the rule `e4_critic.py split` draws them by. A pool with fewer such points
  keeps one of them back and reads the rest.

The math row of the table repeats keys of E1, E1b and E4. The counts of the two
question pools come from the id lists the repository ships. A decision point
whose seedA is missing is passed over, and a reading whose second file is missing
is left out, each with a line on stderr.

Only numpy, scipy and the standard library are imported (through this package).
"""

from __future__ import annotations

import os
import sys
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from . import noise_law as nl
from . import splithalf as sh
from .aggregate_e1 import BUCKET_FILE, SummaryBuilder, build_parser
from .aggregate_e2 import ManifestGate
from .pool_ids import add_pool_counts
from .summary import load_manifest, source_path

__all__ = ["POSITIONS", "POOL_IDS", "heldout_points", "reference_rank_correlation", "build_e6_summary", "main"]

MODEL = "4b"
#: (workflow, measured role, row name), in the row order of Table R6.
POSITIONS = (
    ("code", "reasoner", "Code (MBPP)"),
    ("search", "searcher_a", "Search, searcher A"),
    ("search", "searcher_b", "Search, searcher B"),
)
POOL_IDS = {"code": "configs/data/pool_code_ids.json", "search": "configs/data/pool_search_ids.json"}

HELDOUT_POINTS = 100
HELDOUT_SEED = 0


def heldout_points(buckets: Sequence[Mapping[str, Any]], *, count: int = HELDOUT_POINTS,
                   seed: int = HELDOUT_SEED) -> List[Mapping[str, Any]]:
    """The decision points the reference is read at, in file order.

    The first `count` of a random permutation of the points with two alternatives
    or more, each with a return; one point is always kept back.
    """
    eligible = [b for b in buckets if len(sh.candidate_returns(b)) >= 2 and all(sh.candidate_returns(b))]
    order = np.random.RandomState(seed).permutation(len(eligible))
    return [eligible[i] for i in sorted(order[:min(count, max(len(eligible) - 1, 0))])]


def reference_rank_correlation(buckets: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]
                               ) -> Tuple[Optional[float], int, int]:
    """(mean Spearman correlation, points read, points held out) of a cell with its reference.

    ValueError when the reference lacks a held-out question or carries other
    alternatives there.
    """
    by_question = {str(b.get("question_id")): b for b in reference}
    rhos: List[float] = []
    held = heldout_points(buckets)
    for bucket in held:
        question = str(bucket.get("question_id"))
        other = by_question.get(question)
        if other is None:
            raise ValueError("the reference has no question %s" % question)
        if [c.get("action_text") for c in bucket["candidates"]] != [c.get("action_text") for c in other["candidates"]]:
            raise ValueError("the reference does not carry the alternatives of question %s" % question)
        ours, theirs = ([float(np.mean(r)) for r in sh.candidate_returns(b)] for b in (bucket, other))
        if len(set(ours)) > 1 and len(set(theirs)) > 1:
            rhos.append(float(stats.spearmanr(ours, theirs).statistic))
    return (float(np.mean(rhos)) if rhos else None), len(rhos), len(held)


def build_e6_summary(results: str, manifest: Mapping[str, Any], *, stream=None) -> SummaryBuilder:
    """The keys of Table R6 and of the text of Appendix B.10 that the tree supports."""
    builder = SummaryBuilder("E6", "c3.analysis.rebuild.aggregate_e6", manifest, stream=stream,
                             extra={"results_root": source_path(results)})
    gate = ManifestGate(builder)
    read = set()
    for workflow, role, _title in POSITIONS:
        base = "E6.%s.%s.%s" % (workflow, MODEL, role)
        paths = {name: os.path.join(results, workflow, MODEL, role, name, BUCKET_FILE)
                 for name in ("seedA", "seedB", "reference")}
        if not os.path.isfile(paths["seedA"]):
            builder.note("skip %s: no %s" % (base, source_path(paths["seedA"])))
            continue
        read.add(workflow)
        src = {name: source_path(path) for name, path in paths.items()}
        seed_a = sh.load_buckets(paths["seedA"])
        continuations = sum(len(r) for bucket in seed_a for r in sh.candidate_returns(bucket))
        gate.add(base + ".n_points", len(seed_a), n=len(seed_a), source=src["seedA"], note="decision points measured")
        gate.add(base + ".continuations", continuations, n=len(seed_a), source=src["seedA"],
                 note="continuations of the cell, over all decision points and alternatives")

        cell = sh.cell_reliability(seed_a)
        for name, value in (("rel", cell.rel_evenodd), ("rel_ci_lo", cell.rel_ci_lo), ("rel_ci_hi", cell.rel_ci_hi)):
            gate.add("%s.%s" % (base, name), value, n=cell.n_groups, source=src["seedA"],
                     note="split-half reliability over %d of %d decision points" % (cell.n_groups, cell.n_total))

        if os.path.isfile(paths["seedB"]):
            noise = nl.cell_noise_ratio(seed_a, sh.load_buckets(paths["seedB"]))
            gate.add(base + ".noise_ratio", noise["ratio"], n=noise["n_groups"], source=[src["seedA"], src["seedB"]],
                     note="observed over predicted noise, over %d of %d decision points"
                          % (noise["n_groups"], noise["n_pairs"]))
        else:
            builder.note("skip %s.noise_ratio: no %s" % (base, src["seedB"]))

        if os.path.isfile(paths["reference"]):
            rho, points, held = reference_rank_correlation(seed_a, sh.load_buckets(paths["reference"]))
            gate.add(base + ".ref_rank_corr", rho, n=points, source=[src["seedA"], src["reference"]],
                     note="rank correlation with the reference, over %d of %d held-out decision points" % (points, held))
        elif base + ".ref_rank_corr" in manifest:
            builder.note("skip %s.ref_rank_corr: no %s" % (base, src["reference"]))
    for workflow in sorted(read):
        add_pool_counts(builder, "E6.pool.%s" % workflow, POOL_IDS[workflow])
    return builder


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser("E6")
    ap.prog = "python -m c3.analysis.rebuild.aggregate_e6"
    args = ap.parse_args(argv)
    try:
        builder = build_e6_summary(args.results, load_manifest(args.manifest))
    except ValueError as exc:
        print("[aggregate_e6] ERROR: %s" % exc, file=sys.stderr)
        return 2
    builder.write(args.out)

    def value(key: str) -> str:
        entry = builder.keys.get(key)
        return "%.2f" % entry["value"] if entry else "n/a"

    for workflow, role, title in POSITIONS:
        base = "E6.%s.%s.%s." % (workflow, MODEL, role)
        print("  %-20s reliability %s [%s, %s], noise ratio %s, rank correlation with the reference %s"
              % (title, *(value(base + name) for name in ("rel", "rel_ci_lo", "rel_ci_hi", "noise_ratio",
                                                          "ref_rank_corr"))))
    print("wrote %d key(s) to %s" % (len(builder.keys), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
