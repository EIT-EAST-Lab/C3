# -*- coding: utf-8 -*-
"""SearchEnv's tool: BM25 over a fixed paragraph library (bm25s), a query to its three best paragraphs.

The library is one {"id", "title", "text"} per line, numbered from 0 in file order
(scripts/10_data/prepare_search.py writes data/HOTPOT/library.jsonl). A paragraph's document is its title, one space,
its text; a string's tokens are the matches of [a-z0-9]+ in the string lowercased, with no stop words and no stemming.
The index is bm25s's BM25, its "lucene" variant with k1 = 1.5 and b = 0.75, over the documents in library order: built
once by `build` and saved, then only read (Retriever), so retrieval needs no network.

A query's return is its three paragraphs of highest score by the library's own scores of every paragraph, a tie going
to the lower id (sorted here again, so that the order does not depend on the library's selection), as the block

    <results>
    [1] {title}: {text}
    [2] {title}: {text}
    [3] {title}: {text}
    </results>

so one query always returns the same bytes. A message's query is the text of its last <search>...</search> pair, or
the whole message when it has none (query_of says which), once the end-of-turn token's text is taken off its end.

    python -m c3.envs.search.retrieval build <library.jsonl> <index dir>
"""

from __future__ import annotations

import json
import re
import sys
from typing import List, Optional, Tuple

TOKEN = re.compile(r"[a-z0-9]+")
K1 = 1.5
B = 0.75
METHOD = "lucene"
TOP = 3
# The text of the model's two end-of-turn tokens. The generation path samples with skip_special_tokens off and
# include_stop_str_in_output on (c3/protocol/rollout_generator.py), so a message that stopped on one carries it at its
# end; the measurement path's engine leaves it out (c3/analysis/replay.py).
END_OF_TURN = ("<|im_end|>", "<|endoftext|>")
# record_output (c3/protocol/tools.py) appends a return to its message after one newline
RESULTS_START = "\n<results>\n"


def tokens(text: str) -> List[str]:
    return TOKEN.findall(text.lower())


def document(title: str, text: str) -> str:
    return title + " " + text


def without_end_of_turn(message: str) -> str:
    """The message without the end-of-turn token's text at its end."""
    for end in END_OF_TURN:
        if message.endswith(end):
            return message[: -len(end)]
    return message


def last_pair(text: str, open_tag: str, close_tag: str) -> Optional[str]:
    """The text inside the last open_tag ... close_tag pair of text (the last closing tag and the last opening tag
    before it), or None when text holds no pair."""
    end = text.rfind(close_tag)
    start = text.rfind(open_tag, 0, end) if end >= 0 else -1
    return None if start < 0 else text[start + len(open_tag):end]


def query_of(message: str) -> Tuple[str, bool]:
    """The query of a message, and whether it is the text of a <search> pair (else the whole message)."""
    text = without_end_of_turn(message)
    inside = last_pair(text, "<search>", "</search>")
    return (text, False) if inside is None else (inside, True)


def split_output(recorded: str) -> Tuple[str, Optional[str]]:
    """A tool role's recorded output as (its message, the <results> block appended to it), or (recorded, None) when
    no block was appended."""
    at = recorded.rfind(RESULTS_START)
    return (recorded, None) if at < 0 else (recorded[:at], recorded[at + 1:])


def build(library: str, index: str) -> None:
    """Index the library's documents in library order and save the index to the directory `index`. The vocabulary is
    numbered in sorted order, so that the saved files do not depend on the process's string hashing."""
    import bm25s

    docs = []
    with open(library, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(tokens(document(row["title"], row["text"])))
    vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
    retriever = bm25s.BM25(k1=K1, b=B, method=METHOD)
    retriever.index(([[vocab[t] for t in d] for d in docs], vocab), show_progress=False)
    retriever.save(index, show_progress=False)


class Retriever:
    """The library and its saved index, read once."""

    def __init__(self, library: str, index: str) -> None:
        import bm25s

        self.titles: List[str] = []
        self.texts: List[str] = []
        with open(library, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                self.titles.append(row["title"])
                self.texts.append(row["text"])
        self.bm25 = bm25s.BM25.load(index)

    def top(self, query: str) -> List[int]:
        """The ids of the query's three paragraphs of highest score, a tie going to the lower id."""
        import numpy as np

        scores = self.bm25.get_scores_from_ids(self.bm25.get_tokens_ids(tokens(query)))
        third = np.partition(scores, -TOP)[-TOP]
        ids = np.flatnonzero(scores >= third)
        return [int(i) for i in ids[np.lexsort((ids, -scores[ids]))][:TOP]]

    def results(self, query: str) -> str:
        """The tool's return for a query: the <results> block of its three paragraphs."""
        lines = ["[%d] %s: %s" % (k, self.titles[i], self.texts[i]) for k, i in enumerate(self.top(query), start=1)]
        return "\n".join(["<results>", *lines, "</results>"])


if __name__ == "__main__":
    {"build": build}[sys.argv[1]](*sys.argv[2:])
