from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from c3.utils.budget_ledger import append_ledger, make_budget_record
from c3.utils.context_key import fingerprint, hash63
from c3.utils.paper_train_contract import (
    PAPER_TRAIN_BUDGET_B,
    PAPER_TRAIN_DEFAULT_RECIPE,
    PAPER_TRAIN_RECIPES,
    get_paper_train_recipe,
    paper_train_settings,
    render_paper_train_args,
)
from c3.utils.paper_train_contract import main as contract_main


REPO_ROOT = Path(__file__).resolve().parents[2]

#: Every (recipe, method) run of the paper, and the ones of the main setting.
RUNS = [(name, method) for name, recipe in PAPER_TRAIN_RECIPES.items() for method in recipe.methods]
LONG_RECIPES = ('long', 'long_seeds')
MAIN_RECIPES = tuple(name for name in PAPER_TRAIN_RECIPES if name not in LONG_RECIPES)


def _load_module(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Could not load module from {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _paper_train_script_text() -> str:
    return (REPO_ROOT / 'scripts' / '40_train' / 'paper_train.sh').read_text(encoding='utf-8')


def test_hash63_is_stable_and_non_negative() -> None:
    text = 'reasoner -> actor'
    assert hash63(text) == hash63(text)
    assert 0 <= hash63(text) < (1 << 63)
    assert len(fingerprint(text)) >= 8


def test_budget_ledger_appends_jsonl_and_stringifies_unknowns(tmp_path) -> None:
    run_dir = tmp_path / 'run'
    record = make_budget_record(
        global_step=3,
        epoch_idx=1,
        iter_in_epoch=2,
        marl_algorithm='c3',
        n_questions_in_batch=2,
        n_samples_per_prompt=8,
        roles_topo=['reasoner', 'actor'],
        fanout=[2, 4],
    )
    record['opaque'] = object()
    append_ledger(str(run_dir), record)
    payload = json.loads((run_dir / 'budget_ledger.jsonl').read_text(encoding='utf-8').splitlines()[0])
    assert payload['total_eval_calls'] == 16
    assert payload['roles_topo'] == ['reasoner', 'actor']
    assert isinstance(payload['opaque'], str)


def test_every_paper_run_spends_the_budget_of_8() -> None:
    assert PAPER_TRAIN_BUDGET_B == 8
    for recipe, method in RUNS:
        assert paper_train_settings(recipe, method)['--n_samples_per_prompt'].value == '8'


def test_there_is_one_recipe_per_trained_table() -> None:
    duo, trio, long = (f'configs/tasks/{name}.yaml' for name in ('math_5seed', 'math_5seed_a3', 'math'))
    five = (0, 1, 2, 3, 4)
    assert {name: (r.table, r.task_yaml, r.train_seeds, r.methods) for name, r in PAPER_TRAIN_RECIPES.items()} == {
        'main': ('Table 2', duo, five, ('MAPPO', 'MAGRPO', 'C3')),
        'variants': ('Table R1', duo, five, ('C3_1X8', 'C3_4X2', 'C3_GRPMEAN', 'C3_8X1')),
        'scale_matched': ('Table R5', duo, five, ('MAPPO_C3SCALE', 'C3')),
        'a3': ('Table 8', trio, five, ('MAPPO', 'MAGRPO', 'C3')),
        'long': ('Table 7', long, (0,), ('MAPPO', 'MAGRPO', 'C3')),
        'long_seeds': ('Table R4', long, five, ('MAPPO', 'C3')),
    }
    assert PAPER_TRAIN_DEFAULT_RECIPE == 'main'
    assert get_paper_train_recipe(None).name == 'main'
    for recipe in PAPER_TRAIN_RECIPES.values():
        assert (REPO_ROOT / recipe.task_yaml).is_file(), recipe.task_yaml
    with pytest.raises(KeyError):
        get_paper_train_recipe('code')
    with pytest.raises(KeyError):
        paper_train_settings('long_seeds', 'MAGRPO')


def test_a_method_label_starts_with_its_algorithm() -> None:
    for recipe, method in RUNS:
        assert _value(recipe, method, '--marl_algorithm') == method.split('_')[0].lower()


def test_a_variant_differs_from_its_method_only_where_its_table_says() -> None:
    """What each variant of Tables R1 and R5 changes about its method's run of Table 2."""
    changes = {
        ('variants', 'C3_1X8'): {'--c3_fanout': '1,8'},
        ('variants', 'C3_4X2'): {'--c3_fanout': '4,2'},
        ('variants', 'C3_GRPMEAN'): {'--c3_baseline_mode': 'full_mean'},
        ('variants', 'C3_8X1'): {'--c3_fanout': '8,1'},
        ('scale_matched', 'MAPPO_C3SCALE'): {
            '--vllm_generate_batch_size': '32',
            '--mappo_normalize_scope': 'group',
            '--mappo_no_token_normalize': None,
        },
    }
    assert set(changes) == {(recipe, method) for recipe, method in RUNS if '_' in method}
    for (recipe, method), change in changes.items():
        base = {f: s.value for f, s in paper_train_settings('main', method.split('_')[0]).items()}
        variant = {f: s.value for f, s in paper_train_settings(recipe, method).items()}
        if method == 'MAPPO_C3SCALE':
            del base['--mappo_token_normalize']
        assert variant == {**base, **change}, method


def test_a_method_keeps_its_settings_across_the_recipes_of_a_setting() -> None:
    main, beside_mappo = (paper_train_settings(recipe, 'C3') for recipe in ('main', 'scale_matched'))
    assert list(main) == list(beside_mappo)
    # Table 5: the runs of Table R5 take 32 problems per iteration.
    assert [flag for flag in main if main[flag] != beside_mappo[flag]] == ['--vllm_generate_batch_size']
    for method in get_paper_train_recipe('long_seeds').methods:
        assert paper_train_settings('long_seeds', method) == paper_train_settings('long', method)


def _value(recipe: str, method: str, flag: str):
    return paper_train_settings(recipe, method)[flag].value


def test_paper_train_recipes_carry_the_tables_values() -> None:
    # Table 5, the rows every run shares.
    for recipe, method in RUNS:
        assert _value(recipe, method, '--actor_learning_rate') == '1e-6'
        assert _value(recipe, method, '--lr_warmup_ratio') == '0.03'
        assert _value(recipe, method, '--train_batch_size') == '256'
        assert _value(recipe, method, '--rollout_batch_size') == '128'
        assert _value(recipe, method, '--max_epochs') == '1'
        assert _value(recipe, method, '--eps_clip') == '0.2'
        assert _value(recipe, method, '--init_kl_coef') == '0.01'
        assert _value(recipe, method, '--kl_target') == '0.1'
        assert _value(recipe, method, '--kl_estimator') == 'k3'
        assert _value(recipe, method, '--prompt_max_len') == '2560'
        assert _value(recipe, method, '--l2') == '0.0'
        assert _value(recipe, method, '--max_norm') == '1.0'
        assert paper_train_settings(recipe, method)['--bf16'].value is None
    # Table 5, the rows that differ between the main and the long-generation setting.
    for recipe, method in RUNS:
        if recipe in MAIN_RECIPES:
            assert _value(recipe, method, '--vllm_generate_batch_size') == ('32' if recipe == 'scale_matched' else '128')
            assert _value(recipe, method, '--generate_max_len') == '512'
            assert _value(recipe, method, '--train_epochs') == '5'
            assert _value(recipe, method, '--micro_train_batch_size') == '64'
            assert _value(recipe, method, '--micro_rollout_batch_size') == '32'
            assert _value(recipe, method, '--eval_every_ratio') == '0.05'
            assert '--max_samples' not in paper_train_settings(recipe, method)
        else:
            assert _value(recipe, method, '--vllm_generate_batch_size') == '32'
            assert _value(recipe, method, '--generate_max_len') == '2048'
            assert _value(recipe, method, '--train_epochs') == '2'
            assert _value(recipe, method, '--max_samples') == '5000'
            assert _value(recipe, method, '--micro_train_batch_size') == '4'
            assert _value(recipe, method, '--micro_rollout_batch_size') == '8'
            assert _value(recipe, method, '--eval_every_ratio') == '0.25'
    # Table 6 and Appendix B.2, per method.
    for recipe, method in RUNS:
        settings = paper_train_settings(recipe, method)
        assert ('--critic_pretrain' in settings) == method.startswith('MAPPO')
        # Only MAPPO divides its advantages by the message length.
        assert ('--mappo_token_normalize' in settings) == (method == 'MAPPO')
        assert '--magrpo_token_normalize' not in settings
        if method == 'C3':
            assert settings['--c3_credit_variant'].value == 'reward_only'
            assert settings['--c3_baseline_mode'].value == 'loo'
            assert settings['--c3_adv_norm_scope'].value == 'question'
            assert settings['--c3_fanout'].value == ('2,2,2' if recipe == 'a3' else '2,4')
        elif method == 'MAPPO':
            assert settings['--critic_pretrain'].value == 'jhu-clsp/mmBERT-base'
            assert settings['--critic_learning_rate'].value == '5e-5'
            assert settings['--critic_warmup_steps'].value == '64'
            assert settings['--mappo_normalize_scope'].value == 'global'
            assert settings['--mappo_state_max_len'].value == '2560'
        elif method == 'MAGRPO':
            assert settings['--magrpo_baseline'].value == 'group_mean'
            assert settings['--magrpo_adv_unit'].value == 'joint_action'


def test_the_main_setting_carries_the_run_memory_layout_and_c3_estimator() -> None:
    layout = ('--packing_samples', '--use_dynamic_batch', '--train_max_tokens_per_gpu', '--rollout_max_tokens_per_gpu')
    for recipe, method in RUNS:
        settings = paper_train_settings(recipe, method)
        if recipe in LONG_RECIPES:
            assert not set(settings) & {*layout, '--advantage_estimator'}
            continue
        assert [settings[flag].value for flag in layout] == [None, None, '32768', '32768']
        assert {settings[flag].source for flag in layout} == {'run configuration'}
        if method.startswith('C3'):
            assert settings['--advantage_estimator'] == ('reinforce', 'run configuration')
        else:
            assert '--advantage_estimator' not in settings


def test_the_long_recipe_keeps_the_step_250_checkpoint_to_the_end() -> None:
    """Replays the trainer's save and rotation rules on the long recipe's schedule.

    Saves: the evaluation at the start, one after every evaluation (every
    round(0.25 x max_steps) steps), one every --save_steps steps, and one after a
    final evaluation when max_steps is not a multiple of the interval. Before each
    save the oldest checkpoints are deleted while --max_ckpt_num or more are on
    disk (openrlhf/utils/deepspeed/deepspeed.py, save_ckpt).
    """
    for method in get_paper_train_recipe('long').methods:
        settings = paper_train_settings('long', method)
        save_steps = int(settings['--save_steps'].value)
        keep = int(settings['--max_ckpt_num'].value)
        ratio = float(settings['--eval_every_ratio'].value)
        per_pass = int(settings['--max_samples'].value) // int(settings['--vllm_generate_batch_size'].value)
        max_steps = per_pass * int(settings['--train_epochs'].value)
        assert max_steps == 312
        eval_steps = max(1, min(max_steps, int(round(max_steps * ratio))))
        saves = ['eval_start_step0']
        for step in range(1, max_steps + 1):
            if step % eval_steps == 0:
                saves.append('eval_step%d' % step)
            if step % save_steps == 0:
                saves.append('global_step%d' % step)
        if max_steps % eval_steps:
            saves.append('eval_step%d_final' % max_steps)
        on_disk = []
        for tag in saves:
            while len(on_disk) >= keep:
                on_disk.pop(0)
            on_disk.append(tag)
        assert 'global_step250' in on_disk, (method, on_disk)
        assert settings['--save_steps'].source.startswith('Table 7')


def test_paper_train_script_passes_extra_args_through() -> None:
    text = _paper_train_script_text()
    assert '#   EXTRA_ARGS' in text
    assert 'EXTRA_ARGS="${EXTRA_ARGS:-}"' in text
    assert 'read -r -a EXTRA <<< "$EXTRA_ARGS"' in text
    assert '${EXTRA[@]+"${EXTRA[@]}"}' in text


def _dry_run_commands(recipe: str) -> list[list[str]]:
    import os
    import shlex
    import shutil
    import subprocess
    import sys

    bash = shutil.which('bash')
    if not bash:
        pytest.skip('no bash on this machine')
    env = dict(os.environ, DRY_RUN='1', RECIPE=recipe, PRETRAIN='Qwen/Qwen3-4B-Instruct-2507',
               PYTHON_BIN=Path(sys.executable).as_posix(), EXTRA_ARGS='')
    out = subprocess.run([bash, 'scripts/40_train/paper_train.sh'], cwd=REPO_ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout
    return [shlex.split(line) for line in out.splitlines() if line.strip() and not line.startswith('#')]


def _flag(cmd: list[str], flag: str) -> str:
    assert cmd.count(flag) == 1, (flag, cmd)
    return cmd[cmd.index(flag) + 1]


def test_paper_train_script_gives_every_run_its_own_checkpoint_directory() -> None:
    text = _paper_train_script_text()
    assert '--ckpt_path "$run_dir"' in text
    assert '--ckpt_path "$CKPT_ROOT"' not in text
    seen: dict[str, str] = {}
    for name, recipe in PAPER_TRAIN_RECIPES.items():
        cmds = _dry_run_commands(name)
        assert len(cmds) == len(recipe.methods) * len(recipe.train_seeds), name
        for cmd in cmds:
            ckpt = _flag(cmd, '--ckpt_path')
            assert ckpt == _flag(cmd, '--run_dir'), cmd
            assert ckpt == 'ckpt/_runs/' + _flag(cmd, '--run_id'), cmd
            assert ckpt not in seen, (ckpt, seen.get(ckpt), _flag(cmd, '--marl_algorithm'))
            seen[ckpt] = '%s/%s' % (name, _flag(cmd, '--marl_algorithm'))
    assert len(seen) == 15 + 20 + 10 + 15 + 3 + 10


def test_every_c3_fanout_spends_the_budget() -> None:
    for recipe, method in RUNS:
        if method.startswith('C3'):
            fanout = [int(x) for x in _value(recipe, method, '--c3_fanout').split(',')]
            assert math.prod(fanout) == PAPER_TRAIN_BUDGET_B, (recipe, method)


def test_every_setting_names_its_source() -> None:
    for recipe, method in RUNS:
        for flag, setting in paper_train_settings(recipe, method).items():
            assert setting.source.startswith(('Table ', 'Appendix ', 'run configuration')), (
                recipe, method, flag, setting.source)


def test_paper_train_script_uses_the_contract_command_line() -> None:
    text = _paper_train_script_text()
    assert '"$PYTHON_BIN" -m c3.utils.paper_train_contract "$@"' in text
    assert 'TASK_YAML="$(_contract task --recipe "$RECIPE")"' in text
    assert 'SEEDS_LINE="$(_contract seeds --recipe "$RECIPE")"' in text
    assert 'METHODS_LINE="$(_contract methods --recipe "$RECIPE")"' in text
    assert 'recipe_args_line="$(_contract args --recipe "$RECIPE" --method "$method")"' in text
    assert 'read -r -a recipe_args <<< "$recipe_args_line"' in text
    assert '"${recipe_args[@]}"' in text
    assert 'RECIPE="${RECIPE:-main}"' in text


def test_the_rendered_string_splits_into_exactly_the_settings() -> None:
    for recipe, method in RUNS:
        expected = []
        for flag, setting in paper_train_settings(recipe, method).items():
            expected.append(flag)
            if setting.value is not None:
                expected.append(setting.value)
        assert render_paper_train_args(recipe, method).split() == expected


def test_the_contract_command_line_prints_each_piece(capsys) -> None:
    assert contract_main(['task', '--recipe', 'a3']) == 0
    assert capsys.readouterr().out.strip() == 'configs/tasks/math_5seed_a3.yaml'
    assert contract_main(['seeds', '--recipe', 'long']) == 0
    assert capsys.readouterr().out.strip() == '0'
    assert contract_main(['methods', '--recipe', 'long_seeds']) == 0
    assert capsys.readouterr().out.strip() == 'MAPPO C3'
    assert contract_main(['args', '--recipe', 'main', '--method', 'c3']) == 0
    assert capsys.readouterr().out.strip() == render_paper_train_args('main', 'C3')
    assert contract_main(['args', '--recipe', 'nope', '--method', 'C3']) == 2
    assert contract_main(['args', '--recipe', 'main', '--method', 'GRPO']) == 2


def test_every_contract_flag_exists_in_the_trainer_parser() -> None:
    # Read the parser as text on purpose: importing it would pull in torch, which
    # the CPU tier does not install.
    text = (REPO_ROOT / 'openrlhf' / 'cli' / 'train_ppo_ray_tooling.py').read_text(encoding='utf-8')
    flags = {flag for run in RUNS for flag in paper_train_settings(*run)}
    missing = sorted(
        flag
        for flag in flags
        if not re.search(r'add_argument\(\s*[\'"]' + re.escape(flag) + r'[\'"]', text)
    )
    assert missing == [], f'flags the trainer parser does not define: {missing}'


def test_paper_train_script_does_not_repeat_recipe_flags() -> None:
    text = _paper_train_script_text()
    flags = {flag for run in RUNS for flag in paper_train_settings(*run)}
    repeated = sorted(flag for flag in flags if re.search(re.escape(flag) + r'(?![a-z_])', text))
    assert repeated == [], f'flags written in the script as well as in the recipe: {repeated}'


def test_paper_train_script_trains_math_only() -> None:
    text = _paper_train_script_text()
    assert 'code.yaml' not in text
    assert 'TASKS=' not in text


def test_the_trainer_default_credit_variant_is_reward_only() -> None:
    text = (REPO_ROOT / 'openrlhf' / 'cli' / 'train_ppo_ray_tooling.py').read_text(encoding='utf-8')
    block = text[text.index('_HARD_DEFAULTS: Dict'):]
    assert '"c3_credit_variant": "reward_only"' in block[:block.index('}')]


def test_experience_maker_no_longer_forces_mappo_to_single_sample() -> None:
    text = (REPO_ROOT / 'openrlhf' / 'trainer' / 'ppo_utils' / 'experience_maker.py').read_text(encoding='utf-8')
    assert 'n_samples_per_prompt must be 1 for MAS/C3 tasks' not in text


def test_no_data_check_flags_non_empty_generated_dirs(tmp_path) -> None:
    mod = _load_module('scripts/90_audit/no_data_check.py', 'no_data_check')
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'mini.jsonl').write_text('{}\n', encoding='utf-8')
    (tmp_path / 'artifacts').mkdir()
    (tmp_path / 'artifacts' / 'report.json').write_text('{}\n', encoding='utf-8')
    hits = mod._scan_files(tmp_path, max_bytes=1024 * 1024)
    reasons = [reason for _, reason in hits]
    assert 'Generated datasets must not be committed' in reasons
    assert 'Generated reports/plots must not be committed' in reasons
