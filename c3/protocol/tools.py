"""Tools a role calls once it has written its message: the `tool` field of a role in its roles file.

A role with a tool records as its output its message, one newline and what the tool returns for that message
(record_output). That recorded output is what the roles after it read (build_render_context in prompt_render.py) and
what every record keeps: the evaluation dump's traj_role_outputs, a bucket's restart prefix, candidates and
continuations. The generation path (rollout_generator.py) and the measurement path (c3/analysis/replay.py and
replay_batched.py) call record_output wherever a role has written a message, so a role's recorded output is one
function of its message on both, and a continuation that starts from a recorded prefix reads the returns in it from the
record without calling the tool again.

Tools, by the name a roles file gives them:
  search  SearchEnv's BM25 over the task's paragraph library (c3/envs/search/retrieval.py), the query taken from the
          message (query_of). The task file's environment names the library (search_library) and the index built from
          it (search_index), each relative to the repository root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from c3.envs.search.retrieval import Retriever, query_of

# one Retriever per (library, index) in a process, read on its first call
_RETRIEVERS: Dict[Tuple[str, str], Retriever] = {}


def retriever(task_spec: Any) -> Retriever:
    """The task's paragraph library and index (its environment's search_library and search_index)."""
    env = task_spec.environment
    root = Path(task_spec.repo_root)
    key = (str(root / env["search_library"]), str(root / env["search_index"]))
    if key not in _RETRIEVERS:
        _RETRIEVERS[key] = Retriever(*key)
    return _RETRIEVERS[key]


def _search(task_spec: Any, message: str) -> str:
    return retriever(task_spec).results(query_of(message)[0])


TOOLS = {"search": _search}


def record_output(task_spec: Any, role: str, message: str) -> str:
    """What `role` records as its output for its message: the message, or for a role with a tool the message, one
    newline and the tool's return. A task spec without roles (a name alone) has no tools."""
    tool = next((r.tool for r in getattr(task_spec, "roles", ()) if r.name == role), None)
    return message if not tool else message + "\n" + TOOLS[tool](task_spec, message)
