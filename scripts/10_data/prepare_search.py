#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare the search task's data (configs/tasks/search.yaml): HotpotQA's validation split of the distractor setting,
the paragraph library of its contexts and the library's BM25 index.

    python scripts/10_data/prepare_search.py --out_dir data

Source: the Hugging Face dataset hotpotqa/hotpot_qa at revision 1908d6afbbead072334abe2965f91bd2709910ab, its file
distractor/validation-00000-of-00001.parquet (config distractor, split validation: 7,405 questions), downloaded into
huggingface_hub's cache. It is the official hotpot_dev_distractor_v1.json as a table.

Writes under <out_dir>/HOTPOT/:
  dev.jsonl            one {"id", "input", "answer", "gold_titles"} per question, in the split's own order: input is
                       the question, gold_titles the titles of its supporting facts in order of first appearance;
  library.jsonl        one {"id", "title", "text"} per paragraph: every question's context paragraphs together, a
                       paragraph's text its sentences joined as they are, deduplicated by (title, text), sorted by
                       (title, text) and numbered from 0;
  bm25s_index/         the library's BM25 index (c3/envs/search/retrieval.py build), built in a process of its own;
  prepare_report.json  the source and its sha256, the counts, each file's sha256 and bytes, and the index: its
                       library and version, parameters, build seconds, the build process's peak resident memory and
                       its bytes.
Nothing here needs the network after the download: the search tool only reads the library and the index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from c3.envs.search import retrieval  # noqa: E402

DATASET = "hotpotqa/hotpot_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
FILE = "distractor/validation-00000-of-00001.parquet"
INDEX_DIR = "bm25s_index"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data", help="the data directory; the files go to <out_dir>/HOTPOT/")
    a = ap.parse_args()

    import bm25s
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    src = hf_hub_download(DATASET, FILE, repo_type="dataset", revision=REVISION)
    table = pq.read_table(src, columns=["id", "question", "answer", "supporting_facts", "context"])

    out = Path(a.out_dir) / "HOTPOT"
    out.mkdir(parents=True, exist_ok=True)
    dev, paragraphs, in_contexts = [], set(), 0
    for q in table.to_pylist():
        dev.append({"id": q["id"], "input": q["question"], "answer": q["answer"],
                    "gold_titles": list(dict.fromkeys(q["supporting_facts"]["title"]))})
        for title, sentences in zip(q["context"]["title"], q["context"]["sentences"]):
            paragraphs.add((title, "".join(sentences)))
            in_contexts += 1
    library = [{"id": i, "title": title, "text": text} for i, (title, text) in enumerate(sorted(paragraphs))]
    write_jsonl(out / "dev.jsonl", dev)
    write_jsonl(out / "library.jsonl", library)

    # the index in a process of its own, whose peak resident memory is its own (getrusage of the children)
    started = time.time()
    subprocess.run([sys.executable, "-m", "c3.envs.search.retrieval", "build", str(out / "library.jsonl"),
                    str(out / INDEX_DIR)], check=True)
    build_s = time.time() - started
    index_files = {p.name: p.stat().st_size for p in sorted((out / INDEX_DIR).iterdir())}

    report = {
        "source": {"dataset": DATASET, "revision": REVISION, "file": FILE, "sha256": sha256_file(src),
                   "bytes": os.path.getsize(src)},
        "questions": len(dev),
        "paragraphs_in_contexts": in_contexts,
        "library_paragraphs": len(library),
        "files": {name: {"sha256": sha256_file(out / name), "bytes": (out / name).stat().st_size}
                  for name in ("dev.jsonl", "library.jsonl")},
        "index": {
            "dir": INDEX_DIR,
            "library": "bm25s",
            "version": bm25s.__version__,
            "method": retrieval.METHOD,
            "k1": retrieval.K1,
            "b": retrieval.B,
            "tokens": retrieval.TOKEN.pattern + " on the lowercased string, no stop words, no stemming",
            "document": "title, one space, text",
            "build_s": build_s,
            # Linux reports ru_maxrss in kilobytes
            "build_peak_rss_kb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "bytes": sum(index_files.values()),
            "files": index_files,
        },
    }
    with open(out / "prepare_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
