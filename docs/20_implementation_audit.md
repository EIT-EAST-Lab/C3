# Implementation Audit

This document maps the C3 paper to the implementation in this repository and records the main execution contracts that should remain stable across releases.

## Scope

- paper target: C3, credit assignment by counterfactual continuation, for LLM agent teams that communicate through a shared trace: the 2-agent `Reasoner -> Actor` and 3-agent `Reasoner -> Actor -> Verifier` workflows in training, and workflows of 2 to 10 decision points in the measurements,
- repository target: public release of the reference implementation,
- audit goal: make the paper-facing path, compatibility path, and reproducibility path explicit.

## Core execution graph

```mermaid
flowchart TD
PaperSpec["PaperSpec"] --> TaskConfigs["configs/tasks/*.yaml"]
TaskConfigs --> RoleConfigs["configs/roles/**/*.json"]
TaskConfigs --> TaskLoader["c3/task/config.py"]
TaskLoader --> DatasetLoader["c3/task/datasets.py"]
RoleConfigs --> RoleGraph["c3/protocol/role_graph.py"]
RoleGraph --> PromptRender["c3/protocol/prompt_render.py"]
DatasetLoader --> RolloutGen["c3/protocol/rollout_generator.py"]
PromptRender --> RolloutGen
RolloutGen --> ExperienceMaker["openrlhf/trainer/ppo_utils/experience_maker.py"]
ExperienceMaker --> CreditProvider["c3/credit/*"]
ExperienceMaker --> EnvReward["c3/envs/math/* + c3/envs/code/*"]
CreditProvider --> Trainer["openrlhf/trainer/ppo_trainer.py"]
EnvReward --> Trainer
Trainer --> Evaluation["scripts/70_rebuild/final_eval.py"]
Evaluation --> Tables["c3/analysis/rebuild/*"]
```

## Paper-to-code matrix

| Paper area | Primary implementation | Role in repo | Key contract |
| --- | --- | --- | --- |
| Protocol and roles | `configs/tasks/math.yaml`, `configs/tasks/code.yaml`, `configs/roles/math/roles_duo.json`, `configs/roles/code/roles_duo.json` | Declares the paper-facing tasks and `Reasoner -> Actor` protocol | Task files are the paper defaults; role files define prompt text, dependencies, and `with_answer` |
| Task loading | `c3/task/config.py` | Canonical loader for task and role configs | `TaskSpec` must expose environment, role graph, and dataset specs in a stable shape |
| Dataset loading | `c3/task/datasets.py` | Converts task configs into HF datasets | Local dataset paths must resolve independent of cwd; eval suite names must remain stable |
| Multi-agent execution | `c3/protocol/role_graph.py`, `c3/protocol/prompt_render.py`, `c3/protocol/rollout_generator.py` | Builds topo order, renders prompts, materializes MAS rollouts | Topology must remain acyclic; prompt rendering must be deterministic; rollout metadata feeds downstream credit/reward |
| C3 credit path | `openrlhf/trainer/ppo_utils/experience_maker.py`, `c3/credit/provider.py`, `c3/credit/materialize.py`, `c3/credit/role_dag.py`, `c3/credit/q_prompt.py` | Computes per-node credit and broadcasts token-level advantages | This is the real C3 path used by training. The credit is standardized within each question, across roles (`--c3_adv_norm_scope question`, the default), as the advantages of MAGRPO are |
| MAPPO baseline | `c3/baselines/mappo.py` | Step-level GAE baseline | Consumes step-ordered episode tensors and returns scalar advantages/returns |
| MAGRPO baseline | `c3/baselines/magrpo.py` | Group-based baseline | Computes group-centered advantages, then broadcasts them over action tokens |
| Training entry | `openrlhf/cli/train_ppo_ray_tooling.py`, `openrlhf/cli/train_ppo_ray.py`, `openrlhf/trainer/ppo_trainer.py` | Normalizes args, creates the models a method needs, drives PPO training | `marl_algorithm=auto` does not imply `c3`; C3 builds no critic unless `--c3_credit_variant` asks for one |
| Math evaluation | `c3/envs/math/reward.py`, `c3/envs/math/backends/marft/*` | Math reward and answer checking | Current paper path scores only the final actor output |
| Code evaluation | `c3/envs/code/reward.py`, `c3/envs/code/executor.py` | Code reward; runs a program and its tests in a child process with resource limits | Reward is the share of the tests that pass. The child process is not a security boundary ([30_data_sources.md](30_data_sources.md)) |
| Paper training recipes | `c3/utils/paper_train_contract.py`, `scripts/40_train/paper_train.sh` | The trained tables of the paper: `main` (Table 2), `variants` (R1), `scale_matched` (R5) and `a3` (Table 8) in the main setting, `long` (Table 7) and `long_seeds` (R4) in the long-generation setting | Every hyperparameter comes from the recipe, which names its source in Tables 5 and 6 or Appendix B.2 |
| Final evaluation | `scripts/70_rebuild/final_eval.py`, `c3/analysis/rebuild/aggregate_5seed.py`, `c3/analysis/rebuild/aggregate_e2.py` | Evaluates each trained model after training and aggregates Tables 2, 7, 8, 10, R1, R2, R4, R5 and R7 | One evaluation run has one k; the aggregations write only the keys their `--manifest` defines, by default the paper's, `configs/results_keys.json` |
| Search workflow (Appendix B.10) | `c3/protocol/tools.py`, `c3/envs/search/*`, `configs/tasks/search.yaml`, `configs/roles/search/roles_trio.json` | Two searchers with a BM25 tool and an answerer on HotpotQA | A role's recorded output is its message with the tool's return, so a continuation reads the returns of its prefix from the record |
| Measurements (Sections 3 and 4, Appendix B.10) | `scripts/70_rebuild/` drivers, `c3/analysis/rebuild/*` | Reliability, noise law, ablation bias, the critic comparison, and credit on code and on search, on a policy held fixed | `scripts/70_rebuild/README.md` maps each driver to its table and section |

## Primary paper-facing defaults

### Tasks

- `math`: `configs/tasks/math.yaml`
- `code`: `configs/tasks/code.yaml`
- `search`: `configs/tasks/search.yaml` (Appendix B.10)

### Roles

- math duo: `configs/roles/math/roles_duo.json`
- code duo: `configs/roles/code/roles_duo.json`
- search trio: `configs/roles/search/roles_trio.json`

### Main-results entrypoints

- training: `scripts/40_train/paper_train.sh` (`RECIPE=main|variants|scale_matched|a3|long|long_seeds`)
- final evaluation: `scripts/70_rebuild/final_eval.py`, aggregated by `c3.analysis.rebuild.aggregate_5seed` and `c3.analysis.rebuild.aggregate_e2`
- measurements of Sections 3 and 4 and of Appendix B.10: `scripts/70_rebuild/` (see its README)
- fast wiring check: `scripts/30_smoke/smoke.sh`

## Core-path vs compatibility-path

### Paper core path

The paper’s C3 path is:

1. `train_ppo_ray_tooling.py` normalizes the run configuration,
2. `c3/protocol/rollout_generator.py` runs each question as a tree: the alternatives of one decision point share their input, and each is continued to a graded answer,
3. `experience_maker.py` materializes the tree groups and requests node-level C3 credit,
4. `c3/credit/provider.py` computes the credit from the returns of the continuations, with the leave-one-out baseline and no critic,
5. the credit is standardized within each question and broadcast to the tokens of its message as the PPO advantage.

In `MathEnv` a message passes `c3/utils/text_sanitize.py` before it enters the
next role's input: code blocks, the output of code and lines that name an error
(`Traceback`, `Exception`, `Error`) are dropped, wrappers such as `\text{}` are
removed, and a leading `Answer:` is stripped. The next role reads the cleaned
message, the alternatives at one decision point go through the same step, and so
does the last message before it is scored.

### Compatibility or fallback paths

- The Q-critic of `--c3_credit_variant value_assisted` and `value_only` (`QCriticModelActor` in `openrlhf/trainer/ray/ppo_critic.py`, `c3/credit/scoring.py`, `c3/credit/q_prompt.py`, `configs/roles/critic_preamble.json`) is optional, and no table of the paper uses it.
- `env_smoke.py` contains compatibility bridging for task loading and should not be used as proof that the training path is correct.

## Release-critical invariants

1. `TaskSpec` must expose `train_datasets` and `eval_suites` in a shape directly consumable by `load_task_datasets()`.
2. Eval suite names in task YAML must propagate into dataset `datasource` names unchanged, because `final_eval.py` and the aggregations read the results by suite name.
3. Local dataset paths such as `data/MATH/train.jsonl` must resolve from any working directory, not only when the process runs from repo root.
4. The C3 credit path is `experience_maker.py` plus `c3/credit/*`.
5. The public release must keep generated directories (`data/`, `artifacts/`, `results/`, `ckpt/`, `runs/`, `wandb/`, `models/`) out of the shipped repository surface.

## Known interpretation notes

- `marl_algorithm=auto` for MAS tasks resolves to `magrpo` when `K > 1`; users must explicitly request `c3` for the paper method.
- The math paper path scores the final actor output. Multi-answer aggregation settings in `MathEnv` should be interpreted with that default in mind.
- The code path relies on tests embedded in dataset metadata; it is not symmetric with the math path’s `answer` field.
- `smoke.sh` is a wiring smoke test, not a performance regression test.

## Minimum verification targets

- task and role loading,
- dataset loading and benchmark naming,
- cwd-independent local path resolution,
- `RoleGraph` validity checks,
- prompt rendering contract,
- smoke-level math/code evaluator wiring,
- main-results aggregation on synthetic artifacts,
- analysis bucket parsing and metric aggregation.
