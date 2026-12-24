# c3/analysis/rebuild/aggregate_5seed.py
"""
The main setting of the paper: Tables 2, 8, 10, R1, R2, R5 and R7.

    python -m c3.analysis.rebuild.aggregate_5seed --results <records root> \
        --out summary.json [--table tables.md] [--manifest configs/results_keys.json]

The paper is "The Trace Is the State: Unbiased Credit Assignment for LLM Agent
Teams" (arXiv:2603.06859). Its main setting trains every method under 5 training
seeds (`scripts/40_train/paper_train.sh`) and evaluates every trained model once,
greedily, under a 512-token generation limit, on MATH500, AIME 2025, CMATH and
GSM8K (`scripts/70_rebuild/final_eval.py` with one sample per problem on every
suite).

Directory layout, the one `aggregate_e2` reads:

    <results>/<arm>/<method>/train_s<k>/eval_s<j>/final_eval_record.json

    arm           recipe           methods
    a2_4b         main             mappo, magrpo, c3
                  variants         c3_1x8, c3_4x2, c3_grpmean, c3_8x1
    a3_4b         a3               mappo, magrpo, c3
    a2_4b_scale   scale_matched    mappo_c3scale, c3

`method` is the method label of the recipe in lower case and `k` the training
seed. The protocol has one evaluation per training seed, `eval_s0`. A training
seed with more than one evaluation record is reduced to the mean of them first,
and the summary says so. Any part of the tree may be missing: a table is written
when the runs it is made of are there.

What is computed
----------------
- Tables 2 and 8: per method and benchmark, the mean and the sample standard
  deviation (one degree of freedom taken off) over the training seeds of the
  accuracy in percent. The accuracy of a suite is the `accuracy` of the record's
  suite entry times 100. AIME 2025 is the record's own `AIME25` suite, the 30
  problems of 2025, not the merged AIME entry. `Avg.` is the mean of MATH500,
  CMATH and GSM8K taken inside each training seed; AIME 2025 is reported beside
  the average, not inside it.
- Table R1: MATH500 on the 2-agent workflow, the mean with the lowest and the
  highest training seed, for C3, its four variants and the two baselines.
- Tables 10, R2, R5 and R7: differences between two methods, paired by training
  seed over the seeds both carry, with the 95 percent t interval of the mean
  difference and the two-sided paired t test against zero. The p values of one
  table are corrected together by the Holm step-down procedure
  (`aggregate_e2.holm`, `aggregate_e2.paired_stats`).
    - Table 10: C3 minus the strongest baseline, the one of MAPPO and MAGRPO with
      the higher MATH500 mean, on the 4 benchmarks.
    - Table R2: on MATH500, C3 minus every other row of Table R1, and every
      variant that continues from the prefix minus MAGRPO, 9 comparisons.
    - Table R5: C3 minus MAPPO with the advantage scaling of C3, on the 4
      benchmarks. The average is tested outside the family.
    - Table R7: on MATH500, the three comparisons that separate continuation from
      the leave-one-out baseline, with intervals and no test.

A model that solves no problem of any benchmark diverged in training. Its
training seed enters no mean and no comparison, and `problems` names it.

What is written
---------------
`--out` is a summary document in the shape every aggregation of this package
writes: keys named `E2main.<arm>.<bench>.<method>.mean`, and so on, each with
its value, n (the training seeds behind it), unit and sources. Only the keys the
`--manifest` defines are written; the default is `configs/results_keys.json`,
the keys of the paper with no values. Beside the keys, a `tables` block carries
every number unrounded with the per-seed values it came from, and `problems`
lists what does not match the protocol: a record at more than one sample per
problem or at a generation limit other than 512, a record of another method or
of another workflow than its directory says, a method without its 5 training
seeds or without one of the 4 benchmarks, a diverged model, and methods of one
arm that carry different training seeds.

`--table` writes the tables as Markdown at the printed precision: one decimal for
a mean, a standard deviation and a single training seed, two for a difference and
its interval, and the p value tiers of `summary.format_p`. A row whose number of
training seeds is not 5 says how many it has.

The training-token column of Table 8 is not aggregated, and the key table has no
key for it.

A damaged record (it does not parse, its schema is not `c3.final_eval.record/1`,
it lacks a required field, or it says `ok` is not true) stops the run: nothing
is written and the exit code is `aggregate_e2.EXIT_BROKEN_RECORDS`.

Only numpy, scipy and the standard library are imported (through this package).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .aggregate_e1 import SummaryBuilder
from .aggregate_e2 import (
    EXIT_BROKEN_RECORDS,
    ManifestGate,
    _read_record,
    _sample_std,
    _seed_of,
    _subdirs,
    holm,
    paired_stats,
)
from .summary import DEFAULT_MANIFEST, MANIFEST_HELP, format_p, load_manifest, source_path

__all__ = [
    "ARMS",
    "METHOD_NAMES",
    "BENCHES",
    "AVG_PARTS",
    "HOLM_BENCHES",
    "BASELINES",
    "VARIANTS",
    "PROTOCOL_K",
    "PROTOCOL_GENERATE_MAX_LEN",
    "scan_records",
    "seed_table",
    "comparison_plan",
    "build_tables",
    "build_summary_keys",
    "render_markdown",
    "main",
]

BASELINES = ("mappo", "magrpo")
#: The rows of Tables 2 and 8, in order.
TABLE_METHODS = BASELINES + ("c3",)
#: C3 with the 8 runs of a question arranged or credited differently (Table R1):
#: the variants that continue from the prefix, then the one that does not.
CONTINUING = ("c3_1x8", "c3_4x2", "c3_grpmean")
VARIANTS = CONTINUING + ("c3_8x1",)

METHOD_NAMES = {
    "mappo": "MAPPO",
    "magrpo": "MAGRPO",
    "c3": "C3",
    "c3_1x8": "1 x 8 tree",
    "c3_4x2": "4 x 2 tree",
    "c3_grpmean": "group-mean baseline",
    "c3_8x1": "no continuation",
    "mappo_c3scale": "MAPPO with the advantage scaling of C3",
}


class Arm(NamedTuple):
    """One arm directory: its workflow, its method directories, and the task its models are evaluated on."""

    workflow: str
    methods: Tuple[str, ...]
    task: str


MAIN_ARM = "a2_4b"
SCALE_ARM = "a2_4b_scale"
ARMS = OrderedDict([
    (MAIN_ARM, Arm("2-agent", TABLE_METHODS + VARIANTS, "math_final_eval")),
    ("a3_4b", Arm("3-agent", TABLE_METHODS, "math_final_eval_a3")),
    (SCALE_ARM, Arm("2-agent", ("mappo_c3scale", "c3"), "math_final_eval")),
])
#: The arms whose rows are a table of means, and the table.
MEAN_TABLES = OrderedDict([(MAIN_ARM, "Table 2"), ("a3_4b", "Table 8")])

#: Bench segment of a key -> (suite of the evaluation record, column title), in
#: the column order of Tables 2 and 8.
BENCHES = OrderedDict([
    ("math500", ("MATH500", "MATH500")),
    ("aime25", ("AIME25", "AIME 2025")),
    ("cmath", ("CMATH-test", "CMATH")),
    ("gsm8k", ("GSM8K-test", "GSM8K")),
])

#: The average column: MATH500, CMATH and GSM8K, taken inside each seed.
AVG_BENCH = "avg3"
AVG_PARTS = ("math500", "cmath", "gsm8k")

#: The four benchmarks one method is tested on against another as one family.
HOLM_BENCHES = ("math500", "aime25", "cmath", "gsm8k")

#: The evaluation of the main setting: one greedy sample per problem, 512 tokens.
PROTOCOL_K = 1
PROTOCOL_GENERATE_MAX_LEN = 512
PROTOCOL_TRAIN_SEEDS = 5

EXPERIMENT = "E2main"
SCRIPT = "c3.analysis.rebuild.aggregate_5seed"
RECORD_NAME = "final_eval_record.json"


class _Notes:
    """The `note` sink `aggregate_e2._read_record` writes its refusals to."""

    def __init__(self, stream) -> None:
        self.stream = stream

    def note(self, message: str) -> None:
        print(message, file=self.stream)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def scan_records(results_root: str, *, stream=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(runs, broken): every readable record under the tree, and the damaged ones.

    A run is {arm, method, train_seed, eval_seed, path, accuracy_pct, diverged, k,
    generate_max_len, record_method, record_task}; `accuracy_pct` maps a bench
    segment to percent and holds the benches the record carries, and the last two
    are what the record itself says it evaluated. Directories this layout does not
    define are passed over with one line on stderr.
    """
    out_stream = stream if stream is not None else sys.stderr
    notes = _Notes(out_stream)
    if not os.path.isdir(results_root):
        raise ValueError("results root %s is not a directory" % results_root)

    runs: List[Dict[str, Any]] = []
    broken: List[Dict[str, Any]] = []
    for arm in _subdirs(results_root):
        if arm not in ARMS:
            notes.note("ignored: %s is not an arm of the main setting" % source_path(os.path.join(results_root, arm)))
            continue
        for method in _subdirs(os.path.join(results_root, arm)):
            if method not in ARMS[arm].methods:
                notes.note("ignored: %s is not a method of the arm %s"
                           % (source_path(os.path.join(results_root, arm, method)), arm))
                continue
            method_dir = os.path.join(results_root, arm, method)
            for train_name in _subdirs(method_dir):
                train_seed = _seed_of(train_name, "train_s")
                if train_seed is None:
                    notes.note("ignored: %s is not a training seed directory"
                               % source_path(os.path.join(method_dir, train_name)))
                    continue
                for eval_name in _subdirs(os.path.join(method_dir, train_name)):
                    eval_seed = _seed_of(eval_name, "eval_s")
                    path = os.path.join(method_dir, train_name, eval_name, RECORD_NAME)
                    if eval_seed is None or not os.path.isfile(path):
                        notes.note("ignored: no %s in %s" % (RECORD_NAME, source_path(os.path.dirname(path))))
                        continue
                    damage: List[str] = []
                    record = _read_record(path, notes, damage)
                    if record is None:
                        for reason in damage:
                            broken.append({"path": source_path(path), "reason": reason})
                        continue
                    accuracy, ks = _accuracies(record)
                    if not accuracy:
                        broken.append({"path": source_path(path), "reason": "carries no suite accuracy"})
                        continue
                    runs.append({
                        "arm": arm,
                        "method": method,
                        "train_seed": int(train_seed),
                        "eval_seed": int(eval_seed),
                        "path": source_path(path),
                        "accuracy_pct": accuracy,
                        "diverged": not any(accuracy.values()),
                        "k": ks,
                        "generate_max_len": record.get("generate_max_len"),
                        "record_method": record.get("method"),
                        "record_task": record.get("task"),
                    })
    return runs, broken


def _accuracies(record: Mapping[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Bench segment -> accuracy in percent, and bench segment -> the record's k."""
    suites = record.get("suites")
    accuracy: Dict[str, float] = {}
    ks: Dict[str, Any] = {}
    if not isinstance(suites, Mapping):
        return accuracy, ks
    for bench, (suite, _title) in BENCHES.items():
        entry = suites.get(suite)
        if not isinstance(entry, Mapping):
            continue
        value = entry.get("accuracy")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            continue
        accuracy[bench] = float(value) * 100.0
        ks[bench] = entry.get("k")
    return accuracy, ks


def seed_table(runs: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str, str], Dict[int, float]]:
    """(arm, method, bench) -> {training seed: percent}, with `avg3` per seed.

    A training seed evaluated more than once is the mean of its evaluations, and a
    diverged model is left out.
    """
    by_eval: Dict[Tuple[str, str, str], Dict[int, List[float]]] = {}
    for run in runs:
        if run["diverged"]:
            continue
        for bench, value in run["accuracy_pct"].items():
            by_eval.setdefault((run["arm"], run["method"], bench), {}).setdefault(run["train_seed"], []).append(value)
    table: Dict[Tuple[str, str, str], Dict[int, float]] = {}
    for cell, by_seed in by_eval.items():
        table[cell] = {seed: sum(values) / len(values) for seed, values in by_seed.items()}

    for arm, method in sorted({(arm, method) for arm, method, _bench in table}):
        parts = [table.get((arm, method, bench), {}) for bench in AVG_PARTS]
        seeds = sorted(set.intersection(*[set(part) for part in parts]))
        if seeds:
            table[(arm, method, AVG_BENCH)] = {seed: sum(part[seed] for part in parts) / len(parts) for seed in seeds}
    return table


# ---------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------


def _cell(by_seed: Mapping[int, float]) -> Dict[str, Any]:
    values = [by_seed[seed] for seed in sorted(by_seed)]
    return {
        "mean": sum(values) / len(values),
        "std": _sample_std(values),
        "min": min(values),
        "max": max(values),
        "n": len(values),
        "per_seed": {str(seed): by_seed[seed] for seed in sorted(by_seed)},
    }


class Comparison(NamedTuple):
    """`left` minus `right` on one benchmark, and what is said about its p value.

    `test` is "holm" when the p value is corrected together with the others of its
    table, "raw" when it is reported as it is, and "none" when the table reports
    the interval only.
    """

    left: str
    right: str
    bench: str
    test: str = "holm"


def comparison_plan(best: Optional[str]) -> "OrderedDict[str, Tuple[str, List[Comparison]]]":
    """Table of the paper -> (its arm, its comparisons), in row order. `best` is the strongest baseline."""
    plan: "OrderedDict[str, Tuple[str, List[Comparison]]]" = OrderedDict()
    if best is not None:
        plan["Table 10"] = (MAIN_ARM, [Comparison("c3", best, bench) for bench in HOLM_BENCHES])
    plan["Table R2"] = (MAIN_ARM, [Comparison("c3", row, "math500") for row in VARIANTS + ("magrpo", "mappo")]
                        + [Comparison(row, "magrpo", "math500") for row in CONTINUING])
    plan["Table R5"] = (SCALE_ARM, [Comparison("c3", "mappo_c3scale", bench) for bench in HOLM_BENCHES]
                        + [Comparison("c3", "mappo_c3scale", AVG_BENCH, "raw")])
    plan["Table R7"] = (MAIN_ARM, [Comparison("c3_grpmean", "c3_8x1", "math500", "none"),
                                   Comparison("c3_1x8", "c3_8x1", "math500", "none"),
                                   Comparison("c3", "c3_grpmean", "math500", "none")])
    return plan


def _strongest_baseline(table: Mapping[Tuple[str, str, str], Mapping[int, float]]) -> Optional[str]:
    """The baseline of the main arm with the higher MATH500 mean, or None when there is none."""
    means = {}
    for method in BASELINES:
        cell = table.get((MAIN_ARM, method, "math500"))
        if cell:
            means[method] = sum(cell.values()) / len(cell)
    return max(means, key=lambda method: means[method]) if means else None


def _compare(table: Mapping[Tuple[str, str, str], Mapping[int, float]], arm: str,
             comparisons: Sequence[Comparison]) -> List[Dict[str, Any]]:
    """The rows of one table of paired differences. A pair with no training seed in common has no row."""
    rows = []
    for left, right, bench, test in comparisons:
        a, b = table.get((arm, left, bench), {}), table.get((arm, right, bench), {})
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        row = paired_stats([a[s] for s in seeds], [b[s] for s in seeds])
        if test == "none":
            row["p"] = None
        row.update(arm=arm, left=left, right=right, bench=bench, test=test, seeds=seeds, p_holm=None,
                   lowest_minus_highest=min(a[s] for s in seeds) - max(b[s] for s in seeds))
        rows.append(row)
    family = [row for row in rows if row["test"] == "holm" and row["p"] is not None]
    for row, corrected in zip(family, holm([row["p"] for row in family])):
        row.update(p_holm=corrected, holm_family_size=len(family))
    return rows


def build_tables(runs: Sequence[Mapping[str, Any]], *, stream=None) -> Dict[str, Any]:
    """Every number of the tables, unrounded, with what it was computed from.

    `rows` maps an arm to its methods and their cells, `comparisons` a table of the
    paper to its paired differences. A table of differences that lacks one of its
    methods is left out, with a line on stderr that names it.
    """
    table = seed_table(runs)
    rows: Dict[str, Any] = OrderedDict()
    for arm, spec in ARMS.items():
        for method in spec.methods:
            cells = OrderedDict((bench, _cell(table[(arm, method, bench)]))
                                for bench in [*BENCHES, AVG_BENCH] if table.get((arm, method, bench)))
            if cells:
                rows.setdefault(arm, OrderedDict())[method] = cells

    best = _strongest_baseline(table)
    comparisons: Dict[str, Any] = OrderedDict()
    for name, (arm, wanted) in comparison_plan(best).items():
        lacking = sorted({method for pair in wanted for method in pair[:2]} - set(rows.get(arm, ())))
        if lacking:
            print("[aggregate_5seed] %s is not written: %s has no record of %s" % (name, arm, ", ".join(lacking)),
                  file=stream if stream is not None else sys.stderr)
            continue
        comparisons[name] = _compare(table, arm, wanted)
    return {"rows": rows, "strongest_baseline": best, "comparisons": comparisons}


def protocol_problems(runs: Sequence[Mapping[str, Any]]) -> List[str]:
    """Where the records are not the main setting: one line per mismatch."""
    problems: List[str] = []
    seeds: Dict[Tuple[str, str], set] = {}
    benches: Dict[Tuple[str, str], set] = {}
    for run in runs:
        cell = (run["arm"], run["method"])
        seeds.setdefault(cell, set()).add(run["train_seed"])
        benches.setdefault(cell, set()).update(run["accuracy_pct"])
        if run["diverged"]:
            problems.append("%s: no problem of any benchmark is solved; the model diverged in training and "
                            "its seed is left out" % run["path"])
        said = str(run.get("record_method") or "")
        if said.lower() != run["method"]:
            problems.append("%s: the record says method %r, its directory says %s"
                            % (run["path"], said, run["method"]))
        task = Path(str(run.get("record_task") or "")).stem
        if task and task != ARMS[run["arm"]].task:
            problems.append("%s: the record was evaluated on the task %s, the %s arm uses %s"
                            % (run["path"], task, run["arm"], ARMS[run["arm"]].task))
        off_k = sorted(bench for bench, k in run["k"].items() if k != PROTOCOL_K)
        if off_k:
            problems.append("%s: %s evaluated at k != %d (greedy is one sample per problem)"
                            % (run["path"], ", ".join(off_k), PROTOCOL_K))
        if run.get("generate_max_len") != PROTOCOL_GENERATE_MAX_LEN:
            problems.append("%s: generation limit %r, the main setting uses %d"
                            % (run["path"], run.get("generate_max_len"), PROTOCOL_GENERATE_MAX_LEN))
    for (arm, method), have in sorted(seeds.items()):
        if len(have) != PROTOCOL_TRAIN_SEEDS:
            problems.append("%s/%s: %d training seed(s), the main setting has %d"
                            % (arm, method, len(have), PROTOCOL_TRAIN_SEEDS))
        lacking = [bench for bench in BENCHES if bench not in benches[(arm, method)]]
        if lacking:
            problems.append("%s/%s: no accuracy on %s" % (arm, method, ", ".join(lacking)))
    for arm in sorted({arm for arm, _method in seeds}):
        if len({tuple(sorted(have)) for (a, _m), have in seeds.items() if a == arm}) > 1:
            problems.append("%s: the methods do not carry the same training seeds, and a paired "
                            "difference uses the shared ones only" % arm)
    return problems


# ---------------------------------------------------------------------------
# the summary keys
# ---------------------------------------------------------------------------


def _sources(runs: Sequence[Mapping[str, Any]], arm: str, methods: Sequence[str]) -> List[str]:
    return sorted({run["path"] for run in runs
                   if run["arm"] == arm and run["method"] in methods and not run["diverged"]})


def _multi_eval_note(runs: Sequence[Mapping[str, Any]], arm: str, method: str) -> str:
    count: Dict[int, int] = {}
    for run in runs:
        if run["arm"] == arm and run["method"] == method:
            count[run["train_seed"]] = count.get(run["train_seed"], 0) + 1
    many = sorted(seed for seed, c in count.items() if c > 1)
    if not many:
        return ""
    return "; training seed(s) %s carry more than one evaluation and are the mean of them" % (
        ", ".join(str(s) for s in many))


def build_summary_keys(gate: ManifestGate, runs: Sequence[Mapping[str, Any]],
                       tables: Mapping[str, Any]) -> None:
    """Offer every number of `tables` to `gate`, which writes the ones the manifest has a key for."""
    for arm, rows in tables["rows"].items():
        for method, cells in rows.items():
            sources = _sources(runs, arm, [method])
            tail = _multi_eval_note(runs, arm, method)
            for bench, cell in cells.items():
                what = ("mean of MATH500, CMATH and GSM8K taken inside each seed"
                        if bench == AVG_BENCH else "greedy accuracy")
                base = "%s.%s.%s.%s" % (EXPERIMENT, arm, bench, method)
                for stat, said in (("mean", "mean over %d training seed(s)" % cell["n"]),
                                   ("std", "sample standard deviation over the training seeds"),
                                   ("min", "lowest training seed"), ("max", "highest training seed")):
                    if cell[stat] is not None:
                        gate.add("%s.%s" % (base, stat), cell[stat], n=cell["n"], source=sources,
                                 note="%s, %s workflow, %s%s" % (what, ARMS[arm].workflow, said, tail))

    best = tables["strongest_baseline"]
    if best is not None:
        gate.add("%s.%s.strongest_baseline.name" % (EXPERIMENT, MAIN_ARM), METHOD_NAMES[best],
                 n=tables["rows"][MAIN_ARM][best]["math500"]["n"], source=_sources(runs, MAIN_ARM, [best]),
                 note="the baseline with the higher MATH500 mean over the training seeds")

    for name, rows in tables["comparisons"].items():
        for row in rows:
            base = "%s.%s.%s.%s_minus_%s" % (EXPERIMENT, row["arm"], row["bench"], row["left"],
                                             "best" if name == "Table 10" else row["right"])
            if base + ".diff" in gate.builder.keys:
                continue  # Tables R2 and R7 share a comparison
            sources = _sources(runs, row["arm"], [row["left"], row["right"]])
            tail = "%s, %s, paired over training seeds %s" % (
                name, _pair_name(row), ", ".join(str(s) for s in row["seeds"]))
            values = [("diff", row["diff"], ""),
                      ("ci_lo", row["ci_lo"], "lower 95 percent t bound; "),
                      ("ci_hi", row["ci_hi"], "upper 95 percent t bound; "),
                      ("lowest_minus_highest", row["lowest_minus_highest"],
                       "the lowest training seed of the first minus the highest of the second; ")]
            if row["p"] is not None:
                values.append(("p", format_p(row["p"]), "two-sided paired t test, raw p = %.6g; " % row["p"]))
            if row["p_holm"] is not None:
                values.append(("p_holm", format_p(row["p_holm"]), "Holm over %d comparisons, corrected p = %.6g; "
                               % (row["holm_family_size"], row["p_holm"])))
            for stat, value, said in values:
                if value is not None:
                    gate.add("%s.%s" % (base, stat), value, n=int(row["n"]), source=sources, note=said + tail)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _pair_name(row: Mapping[str, Any]) -> str:
    return "%s minus %s" % (METHOD_NAMES[row["left"]], METHOD_NAMES[row["right"]])


def _bench_title(bench: str) -> str:
    return "Avg." if bench == AVG_BENCH else BENCHES[bench][1]


def _off_protocol(counts: Sequence[int]) -> str:
    """What a row whose number of training seeds is not the protocol's adds to its name."""
    counts = sorted(set(counts))
    return "" if counts == [PROTOCOL_TRAIN_SEEDS] else " (n = %s)" % ", ".join(str(c) for c in counts)


def _mean_std(cell: Optional[Mapping[str, Any]]) -> str:
    if not cell:
        return ""
    if cell["std"] is None:
        return "%.1f" % cell["mean"]
    return "%.1f \u00b1 %.1f" % (cell["mean"], cell["std"])


def _markdown(caption: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return [caption, "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|",
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def _difference_rows(rows: Sequence[Mapping[str, Any]], label) -> List[List[str]]:
    out = []
    for row in rows:
        interval = "%+.2f to %+.2f" % (row["ci_lo"], row["ci_hi"]) if row["ci_lo"] is not None else ""
        out.append([label(row) + _off_protocol([row["n"]]), "%+.2f" % row["diff"], interval,
                    *("p %s" % format_p(row[p]) if row[p] is not None else "" for p in ("p", "p_holm"))])
    return out


def render_markdown(tables: Mapping[str, Any]) -> str:
    """The tables at the precision the paper prints them."""
    lines: List[str] = []
    for arm, name in MEAN_TABLES.items():
        cells = {method: tables["rows"].get(arm, {}).get(method) for method in TABLE_METHODS}
        benches = [*BENCHES, AVG_BENCH]
        rows = [[METHOD_NAMES[method] + _off_protocol([cell["n"] for cell in row.values()]),
                 *(_mean_std(row.get(bench)) for bench in benches)] for method, row in cells.items() if row]
        if rows:
            lines += _markdown(
                "%s: the main setting on the %s workflow, greedy accuracy (%%), mean \u00b1 std over training "
                "seeds. Avg. is the mean of MATH500, CMATH and GSM8K." % (name, ARMS[arm].workflow),
                ["Method", *(_bench_title(bench) for bench in benches)], rows)

    main_rows = tables["rows"].get(MAIN_ARM, {})
    if any(method in main_rows for method in VARIANTS):
        rows = []
        for method in ("c3",) + VARIANTS + ("magrpo", "mappo"):
            cell = main_rows.get(method, {}).get("math500")
            if cell:
                name = METHOD_NAMES[method] if method in TABLE_METHODS else "C3, " + METHOD_NAMES[method]
                rows.append([name + _off_protocol([cell["n"]]),
                             "%.1f [%.1f, %.1f]" % (cell["mean"], cell["min"], cell["max"])])
        lines += _markdown("Table R1: the main setting on the 2-agent workflow, MATH500 greedy accuracy (%), mean "
                           "[lowest seed, highest seed].", ["Method", "MATH500"], rows)

    tested = ["Difference", "95% interval", "Raw", "Holm"]
    comparisons = tables["comparisons"]
    for name, what, first, label in (
            ("Table 10", "%s, on the 4 benchmarks", "Benchmark", lambda row: _bench_title(row["bench"])),
            ("Table R2", "MATH500", "Comparison", _pair_name),
            ("Table R5", "%s, on the 4 benchmarks, with the average outside the Holm family", "Benchmark",
             lambda row: _bench_title(row["bench"]))):
        rows = comparisons.get(name)
        if rows:
            what = what % _pair_name(rows[0]) if "%s" in what else what
            lines += _markdown("%s: the main setting on the 2-agent workflow, paired differences in points, %s, with "
                               "95%% intervals and raw and Holm-corrected p values over the training seeds."
                               % (name, what), [first, *tested], _difference_rows(rows, label))
    if comparisons.get("Table R7"):
        lines += _markdown("Table R7: the main setting on the 2-agent workflow, paired differences in points, MATH500, "
                           "with 95% intervals over the training seeds.",
                           ["Comparison", *tested[:2]],
                           [row[:3] for row in _difference_rows(comparisons["Table R7"], _pair_name)])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m c3.analysis.rebuild.aggregate_5seed",
        description="Aggregate the main setting into Tables 2, 8, 10, R1, R2, R5 and R7.",
    )
    ap.add_argument("--results", required=True, help="root of the evaluation records, <arm>/<method>/train_s<k>/eval_s<j>")
    ap.add_argument("--out", required=True, help="summary.json to write")
    ap.add_argument("--table", default="", help="optional Markdown file for the tables")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help=MANIFEST_HELP)
    args = ap.parse_args(argv)

    try:
        runs, broken = scan_records(args.results)
    except ValueError as exc:
        print("[aggregate_5seed] ERROR: %s" % exc, file=sys.stderr)
        return 2
    if broken:
        print("[aggregate_5seed] REFUSED: %d damaged evaluation record(s); nothing was written"
              % len(broken), file=sys.stderr)
        for item in broken:
            print("  %s: %s" % (item["path"], item["reason"]), file=sys.stderr)
        return EXIT_BROKEN_RECORDS

    manifest = load_manifest(args.manifest)
    tables = build_tables(runs)
    problems = protocol_problems(runs)
    for problem in problems:
        print("[aggregate_5seed] PROBLEM %s" % problem, file=sys.stderr)

    builder = SummaryBuilder(EXPERIMENT, SCRIPT, manifest,
                             extra={"results_root": source_path(args.results)})
    build_summary_keys(ManifestGate(builder), runs, tables)
    builder.extra["tables"] = tables
    builder.extra["problems"] = problems
    builder.write(args.out)
    print("wrote %d key(s) to %s" % (len(builder.keys), args.out))

    if args.table:
        parent = os.path.dirname(os.path.abspath(args.table))
        os.makedirs(parent, exist_ok=True)
        with open(args.table, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_markdown(tables))
        print("wrote %s" % args.table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
