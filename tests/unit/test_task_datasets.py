from __future__ import annotations

from pathlib import Path

import pytest

from c3.task.config import load_task
from c3.task.datasets import load_task_datasets


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_task_exposes_dataset_specs_from_environment() -> None:
    spec = load_task(str(REPO_ROOT / 'configs' / 'tasks' / 'math.yaml'))
    assert spec.train_datasets[0]['name'] == 'MATH-train'
    assert spec.eval_suites[0]['name'] == 'MATH500'
    assert spec.repo_root == str(REPO_ROOT)


def test_load_task_datasets_uses_repo_relative_paths_and_eval_names(monkeypatch, tmp_path) -> None:
    spec = load_task(str(REPO_ROOT / 'tests' / 'fixtures' / 'tasks' / 'mini_math.yaml'))
    monkeypatch.chdir(tmp_path)
    td = load_task_datasets(spec)
    assert list(td.evals.keys()) == ['MATH500']
    row = td.train[0]
    assert row['datasource'] == 'fixture-math-train'
    assert row['input'] == 'What is 1 + 1?'
    assert row['answer'] == '2'


@pytest.mark.parametrize("cap", [0, -1, "all", ""])
def test_a_row_cap_that_is_not_a_positive_integer_is_refused(cap, monkeypatch, tmp_path) -> None:
    """`limit: 0` used to mean "no limit": the whole file was read where none of it was asked for."""
    spec = load_task(str(REPO_ROOT / 'tests' / 'fixtures' / 'tasks' / 'mini_math.yaml'))
    monkeypatch.chdir(tmp_path)
    spec.train_datasets[0]['limit'] = cap
    with pytest.raises(ValueError, match="positive integer"):
        load_task_datasets(spec)


def test_a_row_cap_keeps_that_many_rows(monkeypatch, tmp_path) -> None:
    spec = load_task(str(REPO_ROOT / 'tests' / 'fixtures' / 'tasks' / 'mini_math.yaml'))
    monkeypatch.chdir(tmp_path)
    assert len(load_task_datasets(spec).train) > 1
    spec.train_datasets[0]['limit'] = 1
    assert len(load_task_datasets(spec).train) == 1


def test_load_task_datasets_supports_code_fixture(monkeypatch, tmp_path) -> None:
    spec = load_task(str(REPO_ROOT / 'tests' / 'fixtures' / 'tasks' / 'mini_code.yaml'))
    monkeypatch.chdir(tmp_path)
    td = load_task_datasets(spec)
    assert list(td.evals.keys()) == ['MBPP-test', 'MBPP+']
    row = td.train[0]
    assert row['datasource'] == 'fixture-code-train'
    assert row['input'].startswith('Write a function add')
