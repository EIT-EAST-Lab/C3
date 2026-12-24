"""Tests for the search workflow of Appendix B.10: its tool, its reward, its record and its data.

What is pinned here.

First, the tool. A query returns its three best paragraphs of the library, a tie going to
the lower id, in one fixed text form, so that a query always returns the same bytes. The
paragraphs are five hand-written ones, so every order below is read off by hand.

Second, the record. A role with a tool records its message with the tool's return; the
roles after it read that, an alternative stays the message alone, and a second run that
reuses the first one's alternatives also starts from the first one's recorded prefixes and
calls no tool for them.

Third, the reward, HotpotQA's exact match on the answer inside the last <answer> pair.

Fourth, the preparation script, run whole on a two-question parquet file in place of the
download.

The tests that build an index need bm25s and are skipped without it; no model and no GPU
is needed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest
import yaml

from c3.analysis import replay as replay_mod
from c3.analysis import replay_batched as batched_mod
from c3.analysis.buckets import write_buckets_jsonl
from c3.envs.registry import get_env_reward_fn
from c3.envs.search import retrieval
from c3.protocol import tools
from c3.task.config import load_task, topo_sort_roles

REPO_ROOT = Path(__file__).resolve().parents[2]
TASK = REPO_ROOT / "configs" / "tasks" / "search.yaml"

LIBRARY = [
    ("Alpha", "red fox jumps"),
    ("Beta", "blue whale sings"),
    ("Gamma", "red fox sleeps"),
    ("Delta", "green frog"),
    ("Epsilon", "a blue frog and a red whale"),
]


# ---------------------------------------------------------------------------
# 1. the tool
# ---------------------------------------------------------------------------


@pytest.fixture()
def built(tmp_path: Path) -> retrieval.Retriever:
    pytest.importorskip("bm25s")
    library = tmp_path / "library.jsonl"
    library.write_text("".join(json.dumps({"id": i, "title": title, "text": text}) + "\n"
                               for i, (title, text) in enumerate(LIBRARY)), encoding="utf-8")
    retrieval.build(str(library), str(tmp_path / "index"))
    return retrieval.Retriever(str(library), str(tmp_path / "index"))


@pytest.mark.parametrize("query, ids", [
    ("red fox", [0, 2, 4]),        # 0 and 2 have the same length and the same words: the lower id first
    ("Whale, sings!", [1, 4, 0]),  # case and punctuation are not part of a token; 0 leads the zero scores
    ("zebra", [0, 1, 2]),          # no word of the library: every score is zero
    ("", [0, 1, 2]),
])
def test_a_query_returns_its_three_best_paragraphs_and_a_tie_goes_to_the_lower_id(built, query, ids) -> None:
    assert built.top(query) == ids


def test_the_return_is_one_fixed_text(built) -> None:
    assert built.results("red fox") == (
        "<results>\n"
        "[1] Alpha: red fox jumps\n"
        "[2] Gamma: red fox sleeps\n"
        "[3] Epsilon: a blue frog and a red whale\n"
        "</results>"
    )


@pytest.mark.parametrize("message, query, tagged", [
    ("I need <search>red fox</search>", "red fox", True),
    ("<search>first</search> then <search>second</search><|im_end|>", "second", True),
    ("red fox<|im_end|>", "red fox", False),
    ("no closing tag <search>red fox", "no closing tag <search>red fox", False),
])
def test_the_query_is_the_last_search_pair_or_the_whole_message(message, query, tagged) -> None:
    assert retrieval.query_of(message) == (query, tagged)


# ---------------------------------------------------------------------------
# 2. what a role with a tool records
# ---------------------------------------------------------------------------


class _Policy:
    """A text that depends on the prompt and the seed; the prompts it was asked are kept."""

    def __init__(self) -> None:
        self.prompts: List[str] = []

    def _text(self, prompt: str, seed: Any, k: int) -> str:
        self.prompts.append(prompt)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        return f"<search>{digest} {seed} {k}</search>"

    def sample(self, prompt: str, n: int = 1, **decoding: Any) -> List[str]:
        return [self._text(prompt, decoding.get("seed"), k) for k in range(n)]

    def sample_many(self, prompts: Sequence[str], n: int = 1, seeds: Optional[Sequence[int]] = None,
                    **decoding: Any) -> List[List[str]]:
        return [[self._text(p, seeds[i] if seeds else None, k) for k in range(n)] for i, p in enumerate(prompts)]


class _Renderer:
    """Prompt = the question, then every earlier role's recorded output, then the role to speak."""

    def render_role_prompt(self, *, question: str, roles_topo: Sequence[str], role_outputs: Mapping[str, str],
                           target_role: str, meta: Optional[Mapping[str, Any]] = None) -> str:
        return "\n".join([question, *(f"{r}={role_outputs[r]}" for r in roles_topo if r in role_outputs),
                          f"ROLE:{target_role}"])


class _Evaluator:
    def evaluate(self, *, restart: Any, role_outputs: Mapping[str, str], meta: Any = None) -> float:
        return float(len(role_outputs["answerer"]) % 2)


@pytest.fixture()
def calls(monkeypatch) -> List[str]:
    """The search tool replaced by one that names its query, and the queries it was called with."""
    made: List[str] = []

    def search(_spec: Any, message: str) -> str:
        made.append(retrieval.query_of(message)[0])
        return f"<results>{made[-1]}</results>"

    monkeypatch.setitem(tools.TOOLS, "search", search)
    return made


def _runner(policy: _Policy) -> replay_mod.ReplayRunner:
    spec = load_task(str(TASK))
    return replay_mod.ReplayRunner(
        task_spec=spec, policy=policy, evaluator=_Evaluator(), prompt_renderer=_Renderer(),
        runner_meta={"task": "search", "split": "FAKE", "method": "sft", "seed": 0},
        dataset=[{"id": f"q{i}", "input": f"question {i}", "answer": "yes"} for i in range(2)],
        eval_suite_name="FAKE", roles_topo=[r.name for r in topo_sort_roles(spec.roles)],
    )


def _buckets(policy: _Policy, target: str, following: str, seed: int, reuse: Any = None) -> List[Any]:
    runner = _runner(policy)
    states = list(runner.iter_restart_states(task="search", split="FAKE", target_role=target, limit=2, seed=seed,
                                             prefixes=reuse.prefixes if reuse is not None else None))
    cfg = replay_mod.ReplayConfig(
        target_role=target, num_candidates=2, num_completions_per_candidate=2,
        decoding={"temperature": 0.7, "seed": seed}, next_role=following, record_next_teammate=True)
    return batched_mod.run_buckets_batched(runner, states, cfg, target_role=target, next_role=following, reuse=reuse)


def test_only_a_role_with_a_tool_records_a_return(calls) -> None:
    spec = load_task(str(TASK))
    assert [(r.name, r.tool) for r in topo_sort_roles(spec.roles)] == [
        ("searcher_a", "search"), ("searcher_b", "search"), ("answerer", None)]
    assert tools.record_output(spec, "searcher_a", "<search>x</search>") == "<search>x</search>\n<results>x</results>"
    assert tools.record_output(spec, "answerer", "<answer>x</answer>") == "<answer>x</answer>"
    assert tools.record_output("a task without roles", "searcher_a", "x") == "x"
    assert calls == ["x"]


def test_the_later_roles_read_the_return_and_the_alternative_is_the_message_alone(calls) -> None:
    policy = _Policy()
    for bucket in _buckets(policy, "searcher_a", "searcher_b", seed=0):
        for candidate in bucket.candidates:
            assert "<results>" not in candidate.action_text
            for continuation in candidate.continuations:
                query = retrieval.query_of(candidate.action_text)[0]
                assert continuation["searcher_a"] == f"{candidate.action_text}\n<results>{query}</results>"
                assert continuation["searcher_b"].count("<results>") == 1
                assert "<results>" not in continuation["answerer"]
    read_by_b = [p for p in policy.prompts if p.endswith("ROLE:searcher_b")]
    assert read_by_b and all(p.count("<results>") == 1 for p in read_by_b)
    read_by_answerer = [p for p in policy.prompts if p.endswith("ROLE:answerer")]
    assert read_by_answerer and all(p.count("<results>") == 2 for p in read_by_answerer)
    # two questions, two alternatives, two continuations, two searchers
    assert len(calls) == 2 * 2 * 2 * 2


def test_a_second_run_reads_the_first_return_from_the_record(calls, tmp_path: Path) -> None:
    first = _buckets(_Policy(), "searcher_b", "answerer", seed=0)
    assert all(b.restart.role_outputs_prefix["searcher_a"].count("<results>") == 1 for b in first)
    write_buckets_jsonl(str(tmp_path / "a.jsonl"), first)
    del calls[:]

    policy = _Policy()
    reuse = replay_mod.load_candidate_reuse(str(tmp_path / "a.jsonl"))
    second = _buckets(policy, "searcher_b", "answerer", seed=2002, reuse=reuse)

    assert [b.restart.role_outputs_prefix for b in second] == [b.restart.role_outputs_prefix for b in first]
    assert [[c.action_text for c in b.candidates] for b in second] == [[c.action_text for c in b.candidates] for b in first]
    assert {p.rsplit("ROLE:", 1)[1] for p in policy.prompts} == {"answerer"}
    # the measured searcher's own return, once per question, alternative and continuation, and none for the prefix
    assert len(calls) == 2 * 2 * 2


# ---------------------------------------------------------------------------
# 3. the reward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prediction, gold, reward", [
    ("<answer>The Red Fox.</answer>", "red fox", 1.0),
    ("<answer>blue</answer> no, <answer>red fox</answer><|im_end|>", "Red fox", 1.0),
    ("Let me think.\nred fox\n<|im_end|>", "red fox", 1.0),
    ("<answer>a red fox jumps</answer>", "red fox", 0.0),
    ("", "red fox", 0.0),
])
def test_the_reward_is_the_exact_match_of_hotpotqa(prediction, gold, reward) -> None:
    got, info = get_env_reward_fn("SearchEnv")(prediction=prediction, label=gold, meta={})
    assert got == reward
    assert info["answer_tag"] is ("<answer>" in prediction)


def test_the_reward_also_reports_the_f1_of_the_two_answers() -> None:
    _, info = get_env_reward_fn("SearchEnv")(prediction="<answer>red fox jumps</answer>", label="red fox", meta={})
    assert (info["precision"], info["recall"]) == pytest.approx((2 / 3, 1.0))
    assert info["f1"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# 4. the preparation script
# ---------------------------------------------------------------------------


def _script() -> Any:
    path = REPO_ROOT / "scripts" / "10_data" / "prepare_search.py"
    spec = importlib.util.spec_from_file_location("prepare_search", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROWS: List[Dict[str, Any]] = [
    {"id": "q1", "question": "Who?", "answer": "Ann",
     "supporting_facts": {"title": ["B", "A", "B"], "sent_id": [0, 1, 1]},
     "context": {"title": ["B", "A"], "sentences": [["b one.", " b two."], ["a one."]]}},
    {"id": "q2", "question": "What?", "answer": "yes",
     "supporting_facts": {"title": ["C"], "sent_id": [0]},
     "context": {"title": ["C", "A"], "sentences": [["c \u00e9."], ["a one."]]}},
]
DEV = ('{"id": "q1", "input": "Who?", "answer": "Ann", "gold_titles": ["B", "A"]}\n'
       '{"id": "q2", "input": "What?", "answer": "yes", "gold_titles": ["C"]}\n')
PARAGRAPHS = ('{"id": 0, "title": "A", "text": "a one."}\n'
              '{"id": 1, "title": "B", "text": "b one. b two."}\n'
              '{"id": 2, "title": "C", "text": "c \u00e9."}\n')
POOL = '{"id": "q2", "input": "What?", "answer": "yes", "gold_titles": ["C"]}\n'


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prepare(tmp_path: Path, monkeypatch, *, dev_sha: str = _sha(DEV)) -> Path:
    """Run the script's main on ROWS, with a manifest that pins the three files above."""
    pytest.importorskip("bm25s")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    hub = pytest.importorskip("huggingface_hub")

    parquet = tmp_path / "validation.parquet"
    pq.write_table(pa.Table.from_pylist(ROWS), str(parquet))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps({"unique_ids": ["q2"]}), encoding="utf-8")
    source = {"id": "hotpotqa/hotpot_qa", "file": "distractor/validation.parquet", "revision": "0" * 40,
              "library_sha256": _sha(PARAGRAPHS)}
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"outputs": [
        {"name": "HOTPOT-dev", "sha256": dev_sha, "source": source},
        {"name": "HOTPOT-pool", "sha256": _sha(POOL), "source": {"id": str(ids)}},
    ]}), encoding="utf-8")

    def download(repo_id: str, filename: str, *, repo_type: str, revision: str) -> str:
        assert (repo_id, filename, repo_type, revision) == (source["id"], source["file"], "dataset", source["revision"])
        return str(parquet)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    script = _script()
    monkeypatch.setattr(script, "MANIFEST", manifest)
    monkeypatch.setattr(sys, "argv", ["prepare_search.py", "--out_dir", str(tmp_path / "data")])
    script.main()
    return tmp_path / "data" / "HOTPOT"


def test_the_script_writes_the_questions_the_library_the_index_and_the_pool(tmp_path: Path, monkeypatch) -> None:
    out = _prepare(tmp_path, monkeypatch)
    assert (out / "dev.jsonl").read_bytes().decode("utf-8") == DEV
    assert (out / "library.jsonl").read_bytes().decode("utf-8") == PARAGRAPHS
    assert (out / "pool_informative.jsonl").read_bytes().decode("utf-8") == POOL
    found = retrieval.Retriever(str(out / "library.jsonl"), str(out / "bm25s_index"))
    assert found.top("b two") == [1, 0, 2]


def test_a_file_that_is_not_the_pinned_one_stops_the_script(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(SystemExit, match="the manifest pins"):
        _prepare(tmp_path, monkeypatch, dev_sha="0" * 64)
