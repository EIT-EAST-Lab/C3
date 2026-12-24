#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Emit, and optionally run, the bucket-generation cells of E6: C3's credit on code and on search.

Appendix B.10 of the paper (arXiv:2603.06859) repeats three measurements of the
math workflows on a coding team and on a search team, with the starting model as
it is: split-half reliability, observed over predicted noise, and rank
correlation with a reference of more continuations. Table R6 is read off these
cells, at 4 alternatives per decision point:

    workflow   measured role   next role     questions                   cells
    code       reasoner        actor         CODEPOOL, 73 of MBPP        seedA, seedB, reference
    search     searcher_a      searcher_b    SEARCHPOOL, 300 of HotpotQA seedA, seedB, reference
    search     searcher_b      answerer      SEARCHPOOL                  seedA, seedB

seedA draws the alternatives and 4 continuations of each, under seed 0. seedB
(seed 2002) and reference (seed 3003, 16 continuations) reuse the alternatives
seedA recorded, so what separates them from seedA is continuation noise only. A
continuation is seeded from the run seed, so the reference repeats none of
seedA's.

Layout of the products, which `c3.analysis.rebuild.aggregate_e6` reads:

    <results_root>/E6/<workflow>/<model>/<role>/{seedA,seedB,reference}/buckets.jsonl

The questions come from the prepared data: `scripts/10_data/prepare_code.py` and
`scripts/10_data/prepare_search.py` write the two pools from the id lists under
`configs/data/`. A coding cell executes the programs the model writes: run it in a
container, as a user without credentials (docs/30_data_sources.md).

The engine takes the two settings the paper's cells ran with, 256 sequences at a
time and, on search, whose prompts carry paragraphs, a context of 16384 tokens;
C3_VLLM_MAX_NUM_SEQS and C3_VLLM_MAX_MODEL_LEN in the environment win over them.

Examples:

    # Print the 8 commands.
    python scripts/70_rebuild/e6_cells.py --model_root /models --dry-run

    # Run the coding workflow.
    python scripts/70_rebuild/e6_cells.py --model_root /models \\
        --results_root /abs/path/results --only code

    # Aggregate.
    python -m c3.analysis.rebuild.aggregate_e6 --results /abs/path/results/E6 \\
        --out /abs/path/results/E6/summary.json
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from e1_cells import (  # noqa: E402
    POLICY_TAG,
    build_argv,
    build_meta,
    defaults_section_for,
    parse_models,
    posix_join,
    read_sampling_defaults,
)
from e1b_cells import run_cells  # noqa: E402

TREE = "E6"
DEFAULT_MODEL = "4b=Qwen3-4B-Instruct-2507"
DEFAULT_RESULTS_ROOT = "results"
DEFAULT_ANALYSIS_YAML = "configs/analysis.yaml"
DEFAULT_TIMEOUT_H = 6.0

ALTERNATIVES = 4
#: At or above the size of both pools, so a cell reads the whole pool.
LIMIT = 300
#: The decision points are the pool in pool order, whatever the continuation seed.
QUESTION_ORDER_SEED = 0

TASKS = {"code": "configs/tasks/code_pool.yaml", "search": "configs/tasks/search.yaml"}
SPLITS = {"code": "CODEPOOL", "search": "SEARCHPOOL"}
ENGINE_ENV = {
    "code": {"C3_VLLM_MAX_NUM_SEQS": "256"},
    "search": {"C3_VLLM_MAX_NUM_SEQS": "256", "C3_VLLM_MAX_MODEL_LEN": "16384"},
}


class Run(NamedTuple):
    """One bucket file of a decision point: its continuations per alternative and its seed."""

    name: str
    completions: int
    seed: int


SEED_A = Run("seedA", 4, 0)
SEED_B = Run("seedB", 4, 2002)
REFERENCE = Run("reference", 16, 3003)


class Position(NamedTuple):
    """One measured decision point."""

    workflow: str
    role: str
    next_role: str
    runs: Sequence[Run]


POSITIONS = (
    Position("code", "reasoner", "actor", (SEED_A, SEED_B, REFERENCE)),
    Position("search", "searcher_a", "searcher_b", (SEED_A, SEED_B, REFERENCE)),
    Position("search", "searcher_b", "answerer", (SEED_A, SEED_B)),
)


@dataclass(frozen=True)
class CreditCell:
    name: str
    out_path: str
    reuse_from: Optional[str]
    argv: List[str]

    def command_line(self) -> str:
        return " ".join(shlex.quote(a) for a in self.argv)


def build_cells(args: argparse.Namespace) -> List[CreditCell]:
    models = parse_models(args.model)
    if len(models) != 1:
        raise ValueError("--model must name exactly one model")
    (model, directory), = models.items()
    model_path = posix_join(args.model_root, directory)
    if args.only and args.only not in TASKS:
        raise ValueError(f"--only must be one of {', '.join(TASKS)}, got {args.only!r}")

    cells: List[CreditCell] = []
    for position in POSITIONS:
        if args.only and position.workflow != args.only:
            continue
        sampling = read_sampling_defaults(args.analysis_yaml, defaults_section_for(position.role))
        base = posix_join(args.results_root, TREE, position.workflow, model, position.role)
        seed_a = posix_join(base, SEED_A.name, "buckets.jsonl")
        for run in position.runs:
            out_path = posix_join(base, run.name, "buckets.jsonl")
            meta = build_meta(workflow=position.workflow, model=model, n=ALTERNATIVES, completions=run.completions,
                              seed=run.seed, split=SPLITS[position.workflow], sampling=sampling)
            meta.update(rule=f"e6_{position.role}_{run.name}", question_order_seed=QUESTION_ORDER_SEED, limit=LIMIT)
            argv = ["env", *(f"{name}={os.environ.get(name, value)}"
                             for name, value in ENGINE_ENV[position.workflow].items())]
            argv += build_argv(
                python_bin=args.python,
                workflow=position.workflow,
                model_path=model_path,
                target_role=position.role,
                next_role=position.next_role,
                n=ALTERNATIVES,
                completions=run.completions,
                limit=LIMIT,
                seed=run.seed,
                split=SPLITS[position.workflow],
                analysis_yaml=args.analysis_yaml,
                engine=args.engine,
                method=POLICY_TAG,
                tensor_parallel_size=args.tensor_parallel_size,
                out_path=out_path,
                meta=meta,
                overwrite=args.overwrite,
                task=TASKS[position.workflow],
            )
            reuse = None if run is SEED_A else seed_a
            if reuse is not None:
                argv += ["--reuse_candidates_from", reuse]
            cells.append(CreditCell(f"{position.workflow}/{model}/{position.role}/{run.name}", out_path, reuse, argv))
    return cells


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/70_rebuild/e6_cells.py",
        description="Emit or run the bucket-generation cells of Table R6 (credit on code and on search).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT,
                        help="Root of the results tree. Pass an absolute path when actually running cells.")
    parser.add_argument("--model_root", required=True, help="Directory that holds the base model directories.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="One name=directory pair.")
    parser.add_argument("--analysis_yaml", default=DEFAULT_ANALYSIS_YAML, help="Analysis defaults file.")
    parser.add_argument("--engine", default="auto", choices=["auto", "hf", "vllm"], help="Policy engine.")
    parser.add_argument("--tensor_parallel_size", "--tp", dest="tensor_parallel_size", type=int, default=0,
                        help="vLLM tensor parallel size. 0 leaves the flag out of the command.")
    parser.add_argument("--python", default="python", help="Python executable used in the emitted commands.")
    parser.add_argument("--timeout_h", type=float, default=DEFAULT_TIMEOUT_H, help="Per cell wall clock limit in hours.")
    parser.add_argument("--only", default="", help="Run one workflow, code or search.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rebuild cells whose bucket file already exists, and pass --overwrite through.")
    parser.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true", help="Print commands only.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout_h <= 0:
        print("[e6_cells] ERROR: --timeout_h must be positive", file=sys.stderr)
        return 2
    try:
        cells = build_cells(args)
    except (ValueError, OSError) as exc:
        print(f"[e6_cells] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        for cell in cells:
            print(cell.command_line())
        print(f"# cells: {len(cells)}")
        return 0

    if not Path(args.results_root).is_absolute():
        print(
            f"[e6_cells] WARNING: --results_root {args.results_root!r} is relative, so bucket files "
            f"land under the repository at {REPO_ROOT}. Pass an absolute path to write elsewhere.",
            file=sys.stderr,
        )
    failures = run_cells(cells, timeout_s=args.timeout_h * 3600.0, overwrite=args.overwrite, driver="e6_cells")
    print(f"# cells: {len(cells)}")
    print(f"# failed: {len(failures)}")
    for name, reason in failures:
        print(f"#   {name}: {reason}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
