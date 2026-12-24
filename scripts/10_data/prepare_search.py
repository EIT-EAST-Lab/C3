#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare the search task's data (configs/tasks/search.yaml): HotpotQA's validation questions of the distractor
setting, the paragraph library of their contexts, the library's BM25 index, and the question pool of Appendix B.10.

    python scripts/10_data/prepare_search.py --out_dir data

The source and the sha256 of every file written are the entries HOTPOT-dev and HOTPOT-pool of
configs/data_manifest.yaml: one parquet file of the Hugging Face dataset hotpotqa/hotpot_qa at a fixed revision,
downloaded into huggingface_hub's cache. It is the official hotpot_dev_distractor_v1.json as a table.

Writes under <out_dir>/HOTPOT/:
  dev.jsonl              one {"id", "input", "answer", "gold_titles"} per question (7,405), in the split's own order:
                         input is the question, gold_titles the titles of its supporting facts in order of first
                         appearance;
  library.jsonl          one {"id", "title", "text"} per paragraph (66,635): every question's context paragraphs
                         together, a paragraph's text its sentences joined as they are, deduplicated by
                         (title, text), sorted by (title, text) and numbered from 0;
  bm25s_index/           the library's BM25 index (c3/envs/search/retrieval.py build);
  pool_informative.jsonl the 300 questions of dev.jsonl that configs/data/pool_search_ids.json names, in its order.

Nothing here needs the network after the download: the search tool only reads the library and the index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from c3.analysis.rebuild.pool_ids import pool_rows  # noqa: E402
from c3.envs.search import retrieval  # noqa: E402

MANIFEST = REPO_ROOT / "configs" / "data_manifest.yaml"
COLUMNS = ["id", "question", "answer", "supporting_facts", "context"]


def questions_and_library(rows: Iterable[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The rows of dev.jsonl and of library.jsonl, from the dataset's own rows."""
    questions: List[Dict[str, Any]] = []
    paragraphs = set()
    for row in rows:
        questions.append({"id": row["id"], "input": row["question"], "answer": row["answer"],
                          "gold_titles": list(dict.fromkeys(row["supporting_facts"]["title"]))})
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            paragraphs.add((title, "".join(sentences)))
    library = [{"id": i, "title": title, "text": text} for i, (title, text) in enumerate(sorted(paragraphs))]
    return questions, library


def write_checked(path: Path, rows: Iterable[Mapping[str, Any]], sha256: str) -> None:
    """Write one row per line and stop when the file is not the one the manifest pins."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_bytes(text.encode("utf-8"))
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha256:
        raise SystemExit(f"[FAIL] {path}: sha256 {got}, the manifest pins {sha256}")
    print(f"[OK] {path} ({text.count(chr(10))} rows, sha256 {got})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data", help="the data directory; the files go to <out_dir>/HOTPOT/")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    entries = {entry["name"]: entry for entry in yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["outputs"]}
    dev, pool = entries["HOTPOT-dev"], entries["HOTPOT-pool"]
    source = dev["source"]
    parquet = hf_hub_download(source["id"], source["file"], repo_type="dataset", revision=source["revision"])
    questions, library = questions_and_library(pq.read_table(parquet, columns=COLUMNS).to_pylist())

    out = Path(args.out_dir) / "HOTPOT"
    write_checked(out / "dev.jsonl", questions, dev["sha256"])
    write_checked(out / "library.jsonl", library, source["library_sha256"])
    retrieval.build(str(out / "library.jsonl"), str(out / "bm25s_index"))
    print(f"[OK] {out / 'bm25s_index'} (BM25 index of the library)")
    write_checked(out / "pool_informative.jsonl",
                  pool_rows(REPO_ROOT / pool["source"]["id"], out / "dev.jsonl"), pool["sha256"])


if __name__ == "__main__":
    main()
