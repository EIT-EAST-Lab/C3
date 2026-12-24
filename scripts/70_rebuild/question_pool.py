#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""question_pool.py: select the questions a measurement of the credit runs on.

A probe replays every question of an evaluation file a few times. A question
enters the pool when the rewards of its probe are not all equal: on the others
every continuation returned the same reward, so there is little credit to rank.
The pool is the first `--take` such questions, in the order of the question file.

The probe draws its own samples under its own seed, so the selection shares no
continuation with the cells measured later on the pool.

What the repository ships is the outcome, ids and not problem statements. These two
commands produce `configs/data/pool_informative_ids.json`, the math pool of
Section 3, the first of them on a GPU:

    python -m c3.analysis.analysis build-buckets \\
        --task configs/tasks/math_screen.yaml --split MATHTEST \\
        --policy_ckpt /models/Qwen3-4B-Instruct-2507 --method sft \\
        --target_role reasoner --next_role actor --limit 5000 \\
        --num_candidates 2 --num_completions 2 --seed 7 \\
        --analysis_yaml configs/analysis.yaml --engine vllm --batched \\
        --meta_json '{"workflow": "a2", "n_alternatives": 2, "replays_per_alt": 2, "seed": 7}' \\
        --out results/E1screen/a2/4b/n2c2/buckets.jsonl
    python scripts/70_rebuild/question_pool.py \\
        --buckets results/E1screen/a2/4b/n2c2/buckets.jsonl \\
        --questions data/MATH/test_full.jsonl --take 500 --out pool_ids.json

The two pools of Appendix B.10 come from the same probe on the other tasks:

    code    build-buckets --task configs/tasks/code_pool.yaml --split MBPP-test --target_role reasoner
            --next_role actor --limit 500, with "workflow": "code"; then --questions data/MBPP/test.jsonl
            --source MBPP-test --take 0, which keeps every problem that qualifies
    search  build-buckets --task configs/tasks/search.yaml --split HOTPOT-dev --target_role searcher_a
            --next_role searcher_b --limit 6000, with "workflow": "search"; then
            --questions data/HOTPOT/dev.jsonl --source HOTPOT-dev --take 300

Only the standard library is imported, through this repository's `row_id`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from c3.analysis.rebuild.pool_ids import row_id  # noqa: E402


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def question_key(text: Any) -> str:
    """A problem statement with its whitespace runs folded, to match a bucket to its row."""
    return re.sub(r"\s+", " ", str(text).strip())


def rewards_differ(bucket: Mapping[str, Any]) -> bool:
    """Whether the continuations of a probe bucket returned more than one reward value."""
    returns = {float(value) for cand in bucket["candidates"] for value in cand["returns"]}
    return len(returns) > 1


def _one(values: Sequence[Any], what: str) -> Any:
    """The single value every bucket carries, or a refusal: a pool has one probe."""
    distinct = sorted({json.dumps(value) for value in values})
    if len(distinct) != 1:
        raise ValueError("the probe buckets disagree on %s: %s" % (what, ", ".join(distinct)))
    return json.loads(distinct[0])


def _model_name(pretrain: str) -> str:
    """The model behind a checkpoint path, a Hugging Face cache snapshot included."""
    parts = [part for part in str(pretrain).replace("\\", "/").split("/") if part]
    for part in parts:
        if part.startswith("models--"):
            return part.split("--")[-1]
    return parts[-1] if parts else ""


def select(buckets: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], *, take: int,
           source: str) -> Dict[str, Any]:
    """The id-list document: the probe, its counts, and the ids of the pool."""
    if not buckets:
        raise ValueError("no probe bucket was read")
    differs = {question_key(b["restart"]["question"]): rewards_differ(b) for b in buckets}
    kept = [row_id(row) for row in rows if differs.get(question_key(row["input"]), False)]
    ids = kept[:take] if take else kept
    meta = [b["meta"] for b in buckets]
    return {
        "source": source,
        "screen": {
            "workflow": _one([m.get("workflow") for m in meta], "the workflow"),
            "model": _model_name(_one([m.get("pretrain") or m.get("policy_ckpt") for m in meta], "the model")),
            "n": _one([m.get("n_alternatives") for m in meta], "the number of alternatives"),
            "c": _one([m.get("replays_per_alt") for m in meta], "the continuations per alternative"),
            "seed": _one([m.get("seed") for m in meta], "the seed"),
            "screened": len(differs),
            "informative": len(kept),
            "taken": len(ids),
        },
        "unique_ids": ids,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Select the question pool from a probe's bucket file.")
    ap.add_argument("--buckets", required=True, help="the probe's buckets.jsonl")
    ap.add_argument("--questions", required=True, help="the prepared question file the probe read")
    ap.add_argument("--take", type=int, default=500,
                    help="how many questions the pool holds; 0 keeps every question that qualifies")
    ap.add_argument("--source", default="MATH-test", help="the manifest name of the question file")
    ap.add_argument("--out", required=True, help="the id list to write")
    args = ap.parse_args(argv)
    if args.take < 0:
        ap.error("--take must not be negative")

    buckets: List[Dict[str, Any]] = list(read_jsonl(args.buckets))
    try:
        document = select(buckets, list(read_jsonl(args.questions)), take=args.take, source=args.source)
    except (KeyError, ValueError) as exc:
        print("[question_pool] ERROR: %s" % exc, file=sys.stderr)
        return 2
    if document["screen"]["taken"] < args.take:
        print("[question_pool] ERROR: only %d of the %d questions qualify, fewer than --take %d"
              % (document["screen"]["informative"], document["screen"]["screened"], args.take),
              file=sys.stderr)
        return 1

    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(document, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("[question_pool] %(screened)d questions probed, %(informative)d qualify, %(taken)d taken"
          % document["screen"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
