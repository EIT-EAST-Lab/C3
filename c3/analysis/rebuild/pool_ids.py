# c3/analysis/rebuild/pool_ids.py
"""
The question pools of the measurements: their id lists, and the rows a list names.

A pool is the questions of an evaluation file on which a small probe returned
rewards that are not all equal; `scripts/70_rebuild/question_pool.py` selects it.
This repository does not redistribute dataset rows, so a pool ships as the ids of
its questions:

    configs/data/pool_informative_ids.json    math, 500 questions of MATH-test
    configs/data/pool_code_ids.json           code, 73 problems of MBPP-test
    configs/data/pool_search_ids.json         search, 300 questions of HOTPOT-dev

The preparation scripts turn a list back into a file by taking those rows out of
the prepared evaluation file (`pool_rows`). An id list only works if both sides
mean the same thing by "the id of this row", so both call `row_id`.

The id is the first of `unique_id`, `task_id` (MBPP) and `id` (HotpotQA) the
prepared row carries; a row without one is identified by the first 16
hexadecimal characters of the SHA256 of its `input` field. The fallback hashes
the stored string exactly as it stands, with no whitespace normalization and no
case folding, so a row read back from a prepared file always hashes to the id it
was written under. Both prepared MATH artifacts are written by
`_canon_math_row`, which strips the problem statement once before writing it, so
that stored form is what gets hashed.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

__all__ = ["ID_FIELDS", "ID_HASH_PREFIX_CHARS", "row_id", "load_pool_ids", "add_pool_counts", "pool_rows"]

REPO_ROOT = Path(__file__).resolve().parents[3]
ID_FIELDS = ("unique_id", "task_id", "id")

# How much of the SHA256 hexadecimal digest a fallback id keeps. Sixteen
# characters are 64 bits, which is far past the collision range of a pool of a
# few thousand problems, and short enough to read in a diff.
ID_HASH_PREFIX_CHARS = 16


def row_id(row: Mapping[str, Any]) -> str:
    """
    The id of one prepared row: its own id field, or a hash of its `input`.

    Raises ValueError for a row that has neither, because such a row cannot be
    named in an id list at all and a silent empty id would match every other
    row without one.
    """
    for field in ID_FIELDS:
        value = row.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()

    problem = str(row.get("input") or "")
    if not problem.strip():
        raise ValueError(
            "row_id needs one of %s or an input; this row carries none of them (keys: %s)."
            % (", ".join(ID_FIELDS), sorted(row.keys()))
        )
    return hashlib.sha256(problem.encode("utf-8")).hexdigest()[:ID_HASH_PREFIX_CHARS]


def load_pool_ids(path: Path) -> List[str]:
    """
    The `unique_ids` of an id list, in file order.

    ValueError when the file has no such list or an empty one, an id repeats or
    is blank, or `screen.taken` disagrees with the length of the list.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"id list not found: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    raw = document.get("unique_ids") if isinstance(document, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} lists no `unique_ids`")

    ids = [str(item).strip() for item in raw]
    if not all(ids):
        raise ValueError(f"{path} lists an empty id")
    if len(set(ids)) != len(ids):
        twice = next(value for value in ids if ids.count(value) > 1)
        raise ValueError(f"{path} lists the id {twice!r} twice")
    taken = (document.get("screen") or {}).get("taken")
    if taken is not None and int(taken) != len(ids):
        raise ValueError(f"{path} says screen.taken={taken} but lists {len(ids)} ids")
    return ids


def add_pool_counts(builder: Any, prefix: str, id_list: str) -> None:
    """
    Write the counts of a pool to a summary: the questions its probe screened, the
    informative ones among them, and those the pool takes.

    `builder` is an `aggregate_e1.SummaryBuilder`; a count its manifest has no key for
    is passed over. `prefix` is the head of the keys, and `id_list` is relative to the
    repository root.
    """
    load_pool_ids(REPO_ROOT / id_list)
    screen = json.loads((REPO_ROOT / id_list).read_text(encoding="utf-8"))["screen"]
    for name, what in (("screened", "questions the probe drew alternatives on"),
                       ("informative", "questions at which its returns are not all equal"),
                       ("taken", "of these, the first ones in the order of the file, which make the pool")):
        key = "%s.%s" % (prefix, name)
        if key in builder.manifest:
            builder.add(key, int(screen[name]), n=int(screen["screened"]), source=id_list, note=what)


def pool_rows(id_list: Path, parent: Path) -> List[Dict[str, Any]]:
    """
    The rows of the prepared file `parent` the id list names, in the list's order.

    ValueError for an id the file does not hold, and never a shorter pool: the
    pool is what a measurement is defined over, so a smaller one would change the
    measurement without saying so.
    """
    ids = load_pool_ids(id_list)
    parent = Path(parent)
    if not parent.is_file():
        raise ValueError(f"{parent} is not prepared yet; prepare it first, the pool is a subset of it")

    by_id: Dict[str, Dict[str, Any]] = {}
    with parent.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row_id(row)
            if key in by_id:
                raise ValueError(f"{parent} line {lineno} repeats the row id {key!r}")
            by_id[key] = row

    missing = [value for value in ids if value not in by_id]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(ids)} ids are not in {parent}, the first {missing[:5]}; the id list "
            "and the prepared file must come from the same revision"
        )
    return [by_id[value] for value in ids]
