"""The trainer's command line: what a task file can set, what it cannot misspell,
and that every option is read by something.

`openrlhf/cli/train_ppo_ray_tooling.py` imports ray for its launch helpers only,
so where ray is not installed an empty module stands in for it here.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any, List

import pytest
import yaml

from c3.utils.paper_train_contract import (
    PAPER_TRAIN_METHODS,
    PAPER_TRAIN_RECIPES,
    get_paper_train_recipe,
    paper_train_settings,
    render_paper_train_args,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HAVE_RAY = importlib.util.find_spec("ray") is not None


@pytest.fixture()
def tooling(monkeypatch: pytest.MonkeyPatch) -> Any:
    if not HAVE_RAY:
        monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))
        monkeypatch.delitem(sys.modules, "openrlhf.cli.train_ppo_ray_tooling", raising=False)
    yield importlib.import_module("openrlhf.cli.train_ppo_ray_tooling")
    if not HAVE_RAY:
        sys.modules.pop("openrlhf.cli.train_ppo_ray_tooling", None)


def _task(tmp_path: Path, **environment: Any) -> str:
    """The math task of the paper with extra trainer settings in its environment block."""
    spec = yaml.safe_load((REPO_ROOT / "configs" / "tasks" / "math_5seed.yaml").read_text(encoding="utf-8"))
    spec["environment"].update(environment)
    spec["mas"]["roles_path"] = str(REPO_ROOT / "configs" / "roles" / "math" / "roles_duo.json")
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return str(path)


def _normalized(tooling: Any, argv: List[str]) -> Any:
    args = tooling.build_parser().parse_args(argv)
    tooling.normalize_args(args)
    return args


def _c3_run(task: str, *extra: str) -> List[str]:
    return ["--c3_task", task, "--marl_algorithm", "c3", "--pretrain", "/models/m",
            "--n_samples_per_prompt", "8", "--c3_fanout", "2,4", *extra]


def test_a_task_file_sets_an_option_the_command_line_leaves_out(tooling: Any, tmp_path: Path) -> None:
    task = _task(tmp_path, c3_credit_variant="value_assisted", critic_ctx_limit=1024, critic_forward_bs=16,
                 q_critic_learning_rate=1e-4, q_critic_train_batch_size=32, c3_critic_loss_type="mse")
    args = _normalized(tooling, _c3_run(task))
    assert args.c3_credit_variant == "value_assisted"
    assert (args.critic_ctx_limit, args.critic_forward_bs) == (1024, 16)
    assert (float(args.q_critic_learning_rate), args.q_critic_train_batch_size) == (1e-4, 32)
    assert args.c3_critic_loss_type == "mse"


def test_the_command_line_wins_over_the_task_file(tooling: Any, tmp_path: Path) -> None:
    task = _task(tmp_path, c3_credit_variant="value_assisted", critic_ctx_limit=1024)
    args = _normalized(tooling, _c3_run(task, "--c3_credit_variant", "reward_only", "--critic_ctx_limit", "512"))
    assert args.c3_credit_variant == "reward_only"
    assert args.critic_ctx_limit == 512


def test_an_option_nobody_sets_keeps_its_default(tooling: Any, tmp_path: Path) -> None:
    args = _normalized(tooling, _c3_run(_task(tmp_path)))
    assert args.c3_credit_variant == "reward_only"
    assert args.c3_baseline_mode == "loo"
    assert args.c3_adv_norm_scope == "question"
    for name, value in tooling._HARD_DEFAULTS.items():
        assert getattr(args, name) == value, name


@pytest.mark.parametrize("name", ["c3_credit_variant", "c3_baseline_mode", "c3_adv_norm_scope",
                                  "magrpo_baseline", "magrpo_adv_unit", "mappo_normalize_scope"])
def test_a_misspelled_option_in_a_task_file_stops_the_run(tooling: Any, tmp_path: Path, name: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _normalized(tooling, _c3_run(_task(tmp_path, **{name: "no_such_choice"})))
    assert "no_such_choice" in str(excinfo.value)
    assert "the choices are" in str(excinfo.value)


def test_the_evaluation_at_the_start_can_be_switched_off(tooling: Any) -> None:
    parser = tooling.build_parser()
    assert parser.parse_args([]).eval_at_start is True
    assert parser.parse_args(["--no-eval_at_start"]).eval_at_start is False


@pytest.mark.parametrize("recipe", list(PAPER_TRAIN_RECIPES))
@pytest.mark.parametrize("method", PAPER_TRAIN_METHODS)
def test_a_paper_run_keeps_the_values_of_its_recipe(tooling: Any, recipe: str, method: str) -> None:
    """Normalization does not rewrite a setting the recipe of the paper passes."""
    task = str(REPO_ROOT / get_paper_train_recipe(recipe).task_yaml)
    argv = ["--c3_task", task, "--marl_algorithm", method.lower(), "--pretrain", "/models/m",
            *render_paper_train_args(recipe, method).split()]
    args = _normalized(tooling, argv)
    assert args.marl_algorithm == method.lower()
    for flag, setting in paper_train_settings(recipe, method).items():
        got = getattr(args, flag[2:])
        if setting.value is None:
            assert got is True, flag
        elif isinstance(got, (int, float)):
            assert float(got) == float(setting.value), flag
        else:
            assert str(got) == setting.value, flag
    if method == "C3":
        assert args.c3_credit_variant == "reward_only"
        assert args.q_critic_pretrain is None


def test_every_option_is_read_by_something(tooling: Any) -> None:
    """An option that no code reads looks like a setting and is none."""
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for package in ("openrlhf", "c3")
        for path in sorted((REPO_ROOT / package).rglob("*.py"))
    )
    sources = re.sub(r"dest=\"[a-z0-9_]+\"", "", sources)
    unread = [
        action.dest
        for action in tooling.build_parser()._actions
        if action.dest != "help"
        and not re.search(r"\.%s\b|[\"']%s[\"']" % (re.escape(action.dest), re.escape(action.dest)), sources)
    ]
    assert unread == []
