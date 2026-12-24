# Implementation Checklist

Use this checklist when changing protocol, data loading, credit assignment, evaluation, or paper-facing scripts.

## Task and dataset contracts

- `load_task()` exposes `train_datasets` and `eval_suites` in a form directly consumable by `load_task_datasets()`.
- Local dataset paths resolve correctly even when the current working directory is not the repo root.
- Eval suite names propagate unchanged into dataset `datasource` names.
- Fixture tasks under `tests/fixtures/tasks/` still load successfully.

## MAS protocol contracts

- `RoleGraph` still rejects duplicate names, missing dependencies, and cycles.
- Prompt rendering still supports `{question}`, `{context}`, and prior role outputs without raising on missing keys.
- The paper-default `Reasoner -> Actor` path remains intact in `configs/tasks/*.yaml` and `configs/roles/**/*.json`.

## Algorithm and credit contracts

- The paper-facing C3 path remains centered on `openrlhf/trainer/ppo_utils/experience_maker.py` plus `c3/credit/*`.
- Changes to `marl_algorithm=auto` behavior are intentional and documented.
- `pytest -q tests/mechanism/test_credit_mechanism.py` passes (LOO and full-mean advantages match the hand-derived values on the paper's fanout).

## Evaluation and aggregation contracts

- The reward entrypoints of `MathEnv`, `CodeEnv` and `SearchEnv` remain compatible with the rollout metadata contract.
- The evaluation suites keep their names, which the aggregations read:
  - math: `MATH500`, `Minerva-Math`, `AMC23`, `AIME24`, `AIME25`, `GSM8K-test`, `CMATH-test`
  - code: `MBPP-test`, `MBPP+`
  - the `AIME` column of Table 7 is `AIME24` and `AIME25` merged, the entry
    `scripts/70_rebuild/final_eval.py` writes; the tables of the main setting report `AIME25`
- Bucket metadata remains compatible with `c3/analysis/rebuild/`, which reads it.

## Tests and release gate

- `pytest -q tests` passes.
- Fixture-based smoke passes for both math and code tasks.
- `pytest -q tests/contract/test_release_surface.py` passes.
- `bash scripts/90_audit/pre_release.sh` passes.
- `bash scripts/90_audit/release_gate.sh` passes on a CPU machine.

## Documentation sync

- If the implementation path changed, update `docs/10_code_map.md`.
- If the paper-facing mapping changed, update `docs/20_implementation_audit.md`.
- If release behavior changed, update `README.md`, `docs/00_getting_started.md`, and `docs/50_release_policy.md`.
