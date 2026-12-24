# c3/analysis/rebuild/summary.py
"""The single writer of an experiment's summary.json.

Every aggregation of this package ends here: most go through
`aggregate_e1.SummaryBuilder` (a thin wrapper that collects keys one at a time)
and E3a calls `build_summary` / `write_summary` directly. The two paths
therefore produce the same document shape and the same three conventions:

- a git sha that cannot be read is written as null, not as a string,
- the timestamp ends in Z (``2026-09-15T04:05:06Z``),
- an empty note is left out of the entry instead of written as "".

The other package-level value conventions live here for the same reason: the
p-value string (`format_p`, plain text: the paper's macro generator refuses a
LaTeX control character in a value), reading the manifest
(`load_manifest`), the path shape of a summary `source` (`source_path`) and the
commit stamp (`git_sha`).

One caution about names: `aggregate_e1.source_path` has a different signature
(it joins a results root with the sub-path of a cell). It shapes the joined path
by calling the one here, so both families write the same `source` shape; the
signatures differ, which is why the two are not one function.

Refusals are mechanical and never fatal: a key
the manifest does not define, or a key whose unit is "verdict", is dropped with
one line on stderr and the aggregation keeps its exit code of 0, so a partly
collected result tree still produces the keys it can support.

Only the standard library is imported here.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import subprocess
import sys
from typing import Any, Dict, Mapping, Optional

__all__ = [
    "format_p",
    "load_manifest",
    "source_path",
    "git_sha",
    "key_refusal",
    "RESERVED_TOP_LEVEL",
    "RESULTS_KEYS_V3",
    "MANIFEST_HELP",
    "build_summary",
    "write_summary",
]


#: The keys the paper (arXiv:2603.06859) prints, one entry per key with its
#: unit and the tables, figures or sections it appears in, and no value. Its
#: shape is the manifest's (key -> entry with a `unit`), so it can be passed as
#: `--manifest` as it is: an aggregation then writes the keys of the paper and
#: refuses the rest.
RESULTS_KEYS_V3 = "configs/results_keys_v3.json"

#: The `--manifest` help text every aggregation shares.
MANIFEST_HELP = (
    "the results manifest: a JSON object of key -> entry with a unit, which decides the keys "
    "this script may write. No manifest ships with the repository; %s lists the keys of the "
    "paper with their units and tables, and no values, and is accepted here as it is"
    % RESULTS_KEYS_V3
)


# -----------------------------------------------------------------------------
# value conventions
# -----------------------------------------------------------------------------


def format_p(p: Optional[float]) -> Optional[str]:
    """The manifest's p-value string, or None when the p value is undefined.

    Three tiers: below 0.001 the string
    is ``< 0.001``; from 0.001 up to but not including 0.01 it is ``< 0.01``;
    otherwise it is two decimals, ``= 0.30``. The middle tier exists because
    ``= 0.00`` reads as "p equals zero". The fragment carries no letter p: the
    manifest's own text supplies it.

    Plain text, and that is a rule rather than a style: the value is typeset by
    the paper's own sources, so it must contain no LaTeX control character.

    None means "not computable"; the caller then leaves the key out of
    summary.json rather than writing null.
    """
    if p is None:
        return None
    try:
        value = float(p)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if value < 0.001:
        return "< 0.001"
    if value < 0.01:
        return "< 0.01"
    return "= %.2f" % value


def load_manifest(path: str) -> Dict[str, Dict[str, Any]]:
    """Load `configs/results_keys_v3.json`: a flat mapping key -> entry."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("manifest is not a JSON object: %s" % path)
    return data


def source_path(path: str) -> str:
    """Path as written into a summary's `source` and a bucket's `candidates_from`.

    It starts at the results tree, ``results/E3a/a3/4b/empty/buckets.jsonl``, so a
    record reads the same wherever the tree is kept and carries no machine path:
    the path is cut at its last ``results`` segment. A path without one is kept as
    given. Separators are forward slashes either way.
    """
    parts = os.path.abspath(path).replace("\\", "/").split("/")
    if "results" in parts:
        cut = len(parts) - 1 - parts[::-1].index("results")
        return "/".join(parts[cut:])
    return path.replace("\\", "/")


def git_sha(cwd: Optional[str] = None) -> Optional[str]:
    """HEAD of the repository holding this file, or None if git is unavailable.

    Read-only (`git rev-parse HEAD`). Any failure returns None instead of
    raising: a missing sha must not stop an aggregation, and null says "not
    recorded" where a string would claim a commit.
    """
    where = cwd or os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=where,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    sha = out.stdout.decode("utf-8", "replace").strip()
    return sha or None


# -----------------------------------------------------------------------------
# the document
# -----------------------------------------------------------------------------


def key_refusal(key: str, manifest: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    """Why this key must not be written, or None when it may be.

    The one place the two aggregation paths share their key-level rule, so they
    cannot drift apart.
    """
    entry = manifest.get(key)
    if entry is None:
        return "not a manifest key"
    if str(entry.get("unit")) == "verdict":
        return "a verdict key, which no script writes"
    return None


#: Top-level names of the document that `extra` may not overwrite.
RESERVED_TOP_LEVEL = ("experiment", "generated_by", "keys")


def build_summary(
    experiment: str,
    script: str,
    keys: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Mapping[str, Any]],
    *,
    stream=None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the summary document.

    `keys` maps a manifest key to {value, n, source, note}; the unit is taken
    from the manifest so the two cannot drift. Keys the manifest does not define
    and keys whose unit is "verdict" are refused: dropped from the document with
    one line on stderr (see `key_refusal`). The entries are written in sorted
    key order, and an empty note is omitted.

    `extra` adds top-level fields just after `experiment`, which is how the E1
    aggregation records which result tree it read and which key prefix it wrote
    (`results_root`, `key_prefix`). The three names of the document shape are
    reserved: passing one of them raises rather than silently rewriting the
    document.
    """
    out = stream if stream is not None else sys.stderr
    if extra:
        clash = [name for name in extra if name in RESERVED_TOP_LEVEL]
        if clash:
            raise ValueError("extra may not set the reserved top-level name(s): %s"
                             % ", ".join(sorted(clash)))
    out_keys: Dict[str, Any] = {}
    for key in sorted(keys):
        why = key_refusal(key, manifest)
        if why is not None:
            print("skip %s: %s" % (key, why), file=out)
            continue
        entry = keys[key]
        item: Dict[str, Any] = {
            "value": entry.get("value"),
            "n": entry.get("n"),
            "unit": manifest[key].get("unit"),
            "source": list(entry.get("source") or []),
        }
        note = entry.get("note")
        if note:
            item["note"] = note
        out_keys[key] = item

    doc: Dict[str, Any] = {"experiment": experiment}
    for name in (extra or {}):
        doc[name] = (extra or {})[name]
    doc["generated_by"] = {
        "script": script,
        "git_sha": git_sha(),
        "when": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    doc["keys"] = out_keys
    return doc


def write_summary(
    out_path: str,
    experiment: str,
    script: str,
    keys: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Mapping[str, Any]],
    *,
    stream=None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the summary document and write it as UTF-8 JSON with LF endings."""
    doc = build_summary(experiment, script, keys, manifest, stream=stream, extra=extra)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.write("\n")
    return doc
