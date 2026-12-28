# Code Map

This document is a quick navigation guide to the repository. It is intentionally shorter than [20_implementation_audit.md](20_implementation_audit.md): the goal here is to help readers find the right entrypoint quickly.

## Top-level layout

- `c3/`: project-native code: the core C3 implementation, including multi-agent protocol handling, environments, credit assignment logic, and analysis tools
- `openrlhf/`: vendored upstream training stack with C3 integrations
- `configs/`: task, role, analysis, and data-manifest config
- `requirements/`: lock files for the CPU tier, the GPU tier, and the paper environment
- `scripts/`: entrypoints, numbered in the order a new user runs them
- `docs/`: documentation, numbered in reading order
- `tests/`: `mechanism/` for the credit-assignment arithmetic, `contract/` for the release surface and the data contracts, `unit/` for everything else, plus `fixtures/`
- `project-page/`: static companion site for the paper, deployed via GitHub Pages

## The numbered stages

| Directory | Stage | Needs a GPU |
|---|---|---|
| [scripts/10_data/](../scripts/10_data) | dataset download, canonicalization, SHA256 verification | no |
| [scripts/20_models/](../scripts/20_models) | base model pre-download | no |
| [scripts/30_smoke/](../scripts/30_smoke) | wiring smoke test and reproduction preflight | no |
| [scripts/40_train/](../scripts/40_train) | the paper's training recipes (`RECIPE` is `main`, `variants`, `scale_matched`, `a3`, `long` or `long_seeds`) | yes |
| [scripts/50_eval/](../scripts/50_eval) | the evaluation runner that `final_eval.py` and `eval_probe.py` call | yes |
| [scripts/70_rebuild/](../scripts/70_rebuild) | the experiments of the paper: the measurement cells of Sections 3 and 4 (E1, E1b, E3a) and of Appendix B.10 (E6), the critic comparison (E4), the start-accuracy probe, and the final evaluation; its README maps each code name to the paper's tables | yes |
| [scripts/90_audit/](../scripts/90_audit) | release audit and local release gate | no |
| [scripts/_lib/](../scripts/_lib) | shared shell helpers, sourced rather than executed | no |

## Where to look first

### I want to understand the paper path

1. [configs/tasks/math.yaml](../configs/tasks/math.yaml)
2. [configs/tasks/code.yaml](../configs/tasks/code.yaml)
3. [c3/task/config.py](../c3/task/config.py)
4. [c3/task/datasets.py](../c3/task/datasets.py)
5. [c3/protocol/rollout_generator.py](../c3/protocol/rollout_generator.py)
6. [openrlhf/trainer/ppo_utils/experience_maker.py](../openrlhf/trainer/ppo_utils/experience_maker.py)
7. [c3/credit/](../c3/credit)

### I want to use C3 in my own code

- the estimator in one file, standard library only: [c3/estimator.py](../c3/estimator.py)
- what a comparison against C3 has to keep, with test vectors: [docs/22_c3_as_a_baseline.md](22_c3_as_a_baseline.md)

### I want to run the repository

- fast smoke: [scripts/30_smoke/smoke.sh](../scripts/30_smoke/smoke.sh)
- data prep: [scripts/10_data/prepare_all.sh](../scripts/10_data/prepare_all.sh)
- data contamination gate: [scripts/10_data/check_overlap.py](../scripts/10_data/check_overlap.py), which fails when an evaluation problem also occurs in a training file
- model prep: [scripts/20_models/download_models.sh](../scripts/20_models/download_models.sh)
- training recipes: [scripts/40_train/paper_train.sh](../scripts/40_train/paper_train.sh)
- final evaluation: [scripts/70_rebuild/final_eval.py](../scripts/70_rebuild/final_eval.py)
- experiments of the paper: [scripts/70_rebuild/README.md](../scripts/70_rebuild/README.md)
- release audit: [scripts/90_audit/pre_release.sh](../scripts/90_audit/pre_release.sh)
- release gate: [scripts/90_audit/release_gate.sh](../scripts/90_audit/release_gate.sh)

### I want to understand the environments

- math reward entry: [c3/envs/math/reward.py](../c3/envs/math/reward.py)
- code reward entry: [c3/envs/code/reward.py](../c3/envs/code/reward.py)
- code executor: [c3/envs/code/executor.py](../c3/envs/code/executor.py)
- search reward entry: [c3/envs/search/reward.py](../c3/envs/search/reward.py), HotpotQA's exact match
- search tool: [c3/envs/search/retrieval.py](../c3/envs/search/retrieval.py), BM25 over a fixed paragraph library
- tools a role of a team can call: [c3/protocol/tools.py](../c3/protocol/tools.py)
- environment dispatch: [c3/envs/registry.py](../c3/envs/registry.py)

### I want to understand the baselines

- MAPPO baseline: [c3/baselines/mappo.py](../c3/baselines/mappo.py)
- MAGRPO baseline: [c3/baselines/magrpo.py](../c3/baselines/magrpo.py)
- the names `--marl_algorithm` accepts: [c3/baselines/registry.py](../c3/baselines/registry.py)
- the row chunking that keeps the log-probability pass over one whole question group from materialising a single `[group, tokens, vocabulary]` logits tensor: [openrlhf/trainer/ray/logprob_chunking.py](../openrlhf/trainer/ray/logprob_chunking.py)

### I want to understand evaluation and paper tables

- evaluation of a trained model: [scripts/70_rebuild/final_eval.py](../scripts/70_rebuild/final_eval.py), which calls [scripts/50_eval/paper_main_results.sh](../scripts/50_eval/paper_main_results.sh)
- aggregation into the paper's tables: [c3/analysis/rebuild/](../c3/analysis/rebuild)
- which driver and which aggregation belong to which table: [scripts/70_rebuild/README.md](../scripts/70_rebuild/README.md)
- the command that builds replay buckets: [c3/analysis/analysis.py](../c3/analysis/analysis.py)

## Core path vs fallback path

### Core C3 path

```mermaid
flowchart TD
Tasks["configs/tasks/*.yaml"] --> Loader["c3/task/config.py"]
Loader --> Data["c3/task/datasets.py"]
Loader --> MAS["c3/protocol/rollout_generator.py"]
MAS --> Experience["openrlhf/trainer/ppo_utils/experience_maker.py"]
Experience --> Credit["c3/credit/*"]
Credit --> PPO["openrlhf/trainer/ppo_trainer.py"]
```

### Important note

The paper-facing C3 implementation is the node-level credit path:

- [openrlhf/trainer/ppo_utils/experience_maker.py](../openrlhf/trainer/ppo_utils/experience_maker.py)
- [c3/credit/provider.py](../c3/credit/provider.py)
- [c3/credit/materialize.py](../c3/credit/materialize.py)

The paper's C3 has no critic: `--c3_credit_variant reward_only`, the default,
reads the credit off the returns of the continuations. The two other variants,
`value_assisted` and `value_only`, add a learned Q-critic; they are optional and
no table of the paper uses them.

## The measurements of the paper

These files measure the credit estimator itself, with the policy held fixed;
none of them is on the training path, and none of them changes it.

The drivers write, and the aggregations read, one results tree, `results/` by
default. Pass `--results_root` (or `--results`) to keep it elsewhere: a summary
records a source file by its path from the last `results` directory, so the
`source` entries do not depend on the machine.

### Drivers

| File | What it does | Needs a GPU |
|---|---|---|
| [scripts/70_rebuild/README.md](../scripts/70_rebuild/README.md) | The code names of the drivers against the tables and sections of the paper, and the commands of each experiment | |
| [scripts/70_rebuild/question_pool.py](../scripts/70_rebuild/question_pool.py) | Select the questions a measurement runs on from the bucket file of a probe, and write their id list (`configs/data/pool_*_ids.json`) | no |
| [scripts/70_rebuild/e1_cells.py](../scripts/70_rebuild/e1_cells.py) | Emit, and optionally run, the bucket-generation cells of the E1 depth study | yes, except `--dry-run` |
| [scripts/70_rebuild/e1b_cells.py](../scripts/70_rebuild/e1b_cells.py) | Emit, and optionally run, the cells of the E1b noise-law grid: two continuation seeds per grid point, the second reusing the alternatives of the first | yes, except `--dry-run` |
| [scripts/70_rebuild/e3a_cells.py](../scripts/70_rebuild/e3a_cells.py) | Emit, and optionally run, the bucket-generation cells of the E3a bias map | yes, except `--dry-run` |
| [scripts/70_rebuild/e4_critic.py](../scripts/70_rebuild/e4_critic.py) | E4, the learned-critic comparison: held-out split, reference preparation, critic sweep and refit, scoring, and the rank-correlation evaluation | `train` and `score` only |
| [scripts/70_rebuild/e4_reference_cells.py](../scripts/70_rebuild/e4_reference_cells.py) | Emit, and optionally run, the 16-continuation reference cells E4 is scored against | yes, except `--dry-run` |
| [scripts/70_rebuild/e6_cells.py](../scripts/70_rebuild/e6_cells.py) | Emit, and optionally run, the cells of E6, credit on the coding and the search workflow: two continuation seeds and a 16-continuation reference per measured role | yes, except `--dry-run` |
| [scripts/70_rebuild/export_tag_hf.py](../scripts/70_rebuild/export_tag_hf.py) | Write one DeepSpeed checkpoint tag out as a Hugging Face model directory, so an earlier step can be evaluated like a final model | no, it runs on the CPU |
| [scripts/70_rebuild/eval_probe.py](../scripts/70_rebuild/eval_probe.py) | Measure the start accuracy of a base model on the candidate benchmarks | yes, except `--dry-run` and `--summarize_only` |
| [scripts/70_rebuild/final_eval.py](../scripts/70_rebuild/final_eval.py) | The final evaluation of a trained model, which every trained table is read off: avg@k with k fixed per suite | yes, except `--dry-run` and `--summarize_only` |

### Replay and analysis modules

| Module | What it does |
|---|---|
| [c3/analysis/replay_batched.py](../c3/analysis/replay_batched.py) | How a bucket is generated: alternatives, replays, returns and the seed of every generation. All buckets of a call that need a generation at the same stage reach the policy in one `sample_many` call; `ReplayRunner.run_bucket` is the same code with one bucket |
| [c3/analysis/rebuild/\_\_init\_\_.py](../c3/analysis/rebuild/__init__.py) | Empty package marker; the file has no docstring |
| [c3/analysis/rebuild/pool_ids.py](../c3/analysis/rebuild/pool_ids.py) | The question pools: the id of a prepared row (the id it carries, or the first 16 hexadecimal characters of the SHA256 of its `input`), the id lists, the counts of the probe behind a list, and the rows a list names. The preparation scripts, `question_pool.py` and the aggregations call it |
| [c3/analysis/rebuild/splithalf.py](../c3/analysis/rebuild/splithalf.py) | Split-half reliability of within-group credit, per group and per cell |
| [c3/analysis/rebuild/noise_law.py](../c3/analysis/rebuild/noise_law.py) | E1b: measured against predicted estimator noise of the leave-one-out advantage |
| [c3/analysis/rebuild/e1_signal_noise.py](../c3/analysis/rebuild/e1_signal_noise.py) | E1: the signal and noise behind split-half reliability, the reliability S / (S + 2N) they imply, and the same reading with Pearson |
| [c3/analysis/rebuild/influence.py](../c3/analysis/rebuild/influence.py) | Answer-level plug-in mutual information `I(J; Y \| h)`, the influence estimator of E3a |
| [c3/analysis/rebuild/bias_map.py](../c3/analysis/rebuild/bias_map.py) | E3a: the ablation bias map, decision point by decision point |
| [c3/analysis/rebuild/summary.py](../c3/analysis/rebuild/summary.py) | The single writer of an experiment's `summary.json` |
| [c3/analysis/rebuild/aggregate_e1.py](../c3/analysis/rebuild/aggregate_e1.py) | E1 aggregation: scan the reliability cells, write the E1 `summary.json` |
| [c3/analysis/rebuild/aggregate_e1b.py](../c3/analysis/rebuild/aggregate_e1b.py) | E1b aggregation: the noise-law grid |
| [c3/analysis/rebuild/e1b_budget.py](../c3/analysis/rebuild/e1b_budget.py) | E1b: the noise law across budgets, Table R3 and the budgets of Section 3 |
| [c3/analysis/rebuild/aggregate_e2.py](../c3/analysis/rebuild/aggregate_e2.py) | E2 aggregation: the long-generation setting, under one training seed (Table 7) or five (Table R4) |
| [c3/analysis/rebuild/e2_tokens.py](../c3/analysis/rebuild/e2_tokens.py) | E2: the training-token account of a run, read from its trainer log and budget ledger |
| [c3/analysis/rebuild/e2_curves.py](../c3/analysis/rebuild/e2_curves.py) | E2: the monitoring curve of a run, from the in-training evaluation |
| [c3/analysis/rebuild/aggregate_5seed.py](../c3/analysis/rebuild/aggregate_5seed.py) | The main setting: the means over training seeds of Tables 2, 8 and R1, and the paired differences of Tables 10, R2, R5 and R7 |
| [c3/analysis/rebuild/aggregate_e6.py](../c3/analysis/rebuild/aggregate_e6.py) | E6 aggregation: credit on the coding and the search workflow, Table R6 |
| [configs/results_keys.json](../configs/results_keys.json) | The result keys the paper prints, with unit and table, no values; the default `--manifest` of every aggregation |
| [c3/analysis/rebuild/aggregate_e3a.py](../c3/analysis/rebuild/aggregate_e3a.py) | Command line aggregation for E3a, the ablation bias map |
| [c3/analysis/rebuild/e3a_strata.py](../c3/analysis/rebuild/e3a_strata.py) | E3a: the bias of the two high-influence strata, checked a second time with plain numpy |

### Workflow configs

The task files declare the same data as [configs/tasks/math.yaml](../configs/tasks/math.yaml)
unless the row says otherwise. The role graph column is read off the role file's
`role` and `depends_on` fields.

| Task file | Role file | Role graph |
|---|---|---|
| [configs/tasks/math_a2.yaml](../configs/tasks/math_a2.yaml), two-agent workflow, `configs/tasks/math.yaml` with the `MATHPOOL` suite appended and nothing else changed | [roles_duo.json](../configs/roles/math/roles_duo.json) | reasoner, actor |
| [configs/tasks/math_a3.yaml](../configs/tasks/math_a3.yaml), three-agent workflow | [roles_trio.json](../configs/roles/math/roles_trio.json) | reasoner, actor, verifier |
| [configs/tasks/math_mt4.yaml](../configs/tasks/math_mt4.yaml), four-turn workflow | [roles_mt4.json](../configs/roles/math/roles_mt4.json) | reasoner_1, actor_1, reasoner_2, actor_2 |
| [configs/tasks/math_branch.yaml](../configs/tasks/math_branch.yaml), branching workflow | [roles_branch.json](../configs/roles/math/roles_branch.json) | planner, then solver_a and solver_b in parallel, then integrator |
| [configs/tasks/math_c5.yaml](../configs/tasks/math_c5.yaml), five-agent chain | [roles_c5.json](../configs/roles/math/roles_c5.json) | planner, solver, critic, reviser, verifier |
| [configs/tasks/math_c10.yaml](../configs/tasks/math_c10.yaml), ten-agent chain | [roles_c10.json](../configs/roles/math/roles_c10.json) | reader, planner, decomposer, solver_a, solver_b, integrator, critic, reviser, checker, verifier |
| [configs/tasks/math_screen.yaml](../configs/tasks/math_screen.yaml), the probe over MATH-test that selects the question pool | [roles_duo.json](../configs/roles/math/roles_duo.json) | reasoner, actor |
| [configs/tasks/code_pool.yaml](../configs/tasks/code_pool.yaml), the coding workflow of Appendix B.10: [code.yaml](../configs/tasks/code.yaml) with `MBPP-test` and its question pool as the suites | [roles_duo.json](../configs/roles/code/roles_duo.json) | reasoner, actor |
| [configs/tasks/search.yaml](../configs/tasks/search.yaml), the search workflow of Appendix B.10 on HotpotQA; the two searchers call the search tool | [roles_trio.json](../configs/roles/search/roles_trio.json) | searcher_a, searcher_b, answerer |
| [configs/tasks/math_eval_probe.yaml](../configs/tasks/math_eval_probe.yaml), start-accuracy probe over the candidate benchmarks, evaluation only | [roles_duo.json](../configs/roles/math/roles_duo.json) | reasoner, actor |
| [configs/tasks/math_final_eval.yaml](../configs/tasks/math_final_eval.yaml), the final evaluation after training, evaluation only | [roles_duo.json](../configs/roles/math/roles_duo.json) | reasoner, actor |
| [configs/tasks/math_5seed.yaml](../configs/tasks/math_5seed.yaml), training task of the main setting on the 2-agent workflow, MATH-train only | [roles_duo.json](../configs/roles/math/roles_duo.json) | reasoner, actor |
| [configs/tasks/math_5seed_a3.yaml](../configs/tasks/math_5seed_a3.yaml), training task of the main setting on the 3-agent workflow (`RECIPE=a3`), MATH-train only | [roles_trio.json](../configs/roles/math/roles_trio.json) | reasoner, actor, verifier |
| [configs/tasks/math_final_eval_a3.yaml](../configs/tasks/math_final_eval_a3.yaml), evaluation of the 3-agent models on the four benchmarks of Table 8, evaluation only | [roles_trio.json](../configs/roles/math/roles_trio.json) | reasoner, actor, verifier |

### The test suite

Every test file, in path order. `tests/mechanism/` holds the credit-assignment
arithmetic, `tests/contract/` the release surface and the data contracts, `tests/unit/`
everything else. `tests/contract/test_release_surface.py` fails if a test file is
missing from this table.

| Test file | What it pins |
|---|---|
| [tests/contract/test_data_overlap.py](../tests/contract/test_data_overlap.py) | The data contamination gate and the split rules it depends on |
| [tests/contract/test_prepare_code_subtract.py](../tests/contract/test_prepare_code_subtract.py) | MBPP-train is written minus the problems that also occur in an evaluation file |
| [tests/contract/test_prepare_data_gates.py](../tests/contract/test_prepare_data_gates.py) | The write door of both preparation scripts, the MBPP+ differential row, and MATH-train's two reductions |
| [tests/contract/test_prepare_math_gate.py](../tests/contract/test_prepare_math_gate.py) | The data-prep write door refuses rows without an answer, and CMATH's `golden` column is read |
| [tests/contract/test_prepare_math_pool.py](../tests/contract/test_prepare_math_pool.py) | The MATH test-split builder, the row-id rule, the id lists, and the three question pools as the preparation scripts write them |
| [tests/contract/test_release_contracts.py](../tests/contract/test_release_contracts.py) | The paper training recipes in executable form, the budget ledger and the context-key hash |
| [tests/contract/test_release_surface.py](../tests/contract/test_release_surface.py) | The public release surface: tracked scripts, documentation links, prose, workflows, and every intra-repository import |
| [tests/mechanism/test_credit_mechanism.py](../tests/mechanism/test_credit_mechanism.py) | The paper's counterfactual credit assignment on CPU (skipped without torch) |
| [tests/mechanism/test_credit_standardization.py](../tests/mechanism/test_credit_standardization.py) | How the advantages of C3 are standardized before the policy loss, within each question as in the paper or within each decision point |
| [tests/mechanism/test_mappo_step_gae.py](../tests/mechanism/test_mappo_step_gae.py) | The MAPPO step-level GAE over multi-episode batches, and the step ids it refuses |
| [tests/unit/test_bucket_guard.py](../tests/unit/test_bucket_guard.py) | The context-key collision guard of the bucket validator |
| [tests/unit/test_chat_template_thinking.py](../tests/unit/test_chat_template_thinking.py) | Thinking stays off on hybrid-thinking chat templates |
| [tests/unit/test_code_executor_limits.py](../tests/unit/test_code_executor_limits.py) | The code executor: its resource limits land on the worker child only, a long failure message is not a timeout, a worker that never reaches the program is an error and not a 0, a set has the same order in every worker, and the program is read out of its code block |
| [tests/unit/test_ds_config_offload.py](../tests/unit/test_ds_config_offload.py) | The DeepSpeed training config under an optimizer offload: the key that lets a non-DeepSpeed CPU optimizer offload, and the switch that puts the optimizer states on the CPU |
| [tests/unit/test_e2_curves.py](../tests/unit/test_e2_curves.py) | The E2 monitoring curve: a point in percent, the problem count recovered from the per-problem dump, and the two absences it reports instead of filling |
| [tests/unit/test_e2_tokens.py](../tests/unit/test_e2_tokens.py) | The E2 token account: one status line taken apart, the totals as products of the two recorded means, and the steps left out rather than guessed |
| [tests/unit/test_estimator.py](../tests/unit/test_estimator.py) | The one-file estimator against the trainer's credit and standardization and against the analysis of Table 1, and that the file runs when copied out of the package |
| [tests/unit/test_eval_method_labels.py](../tests/unit/test_eval_method_labels.py) | What a method label may be along the evaluation path: the label of a variant or of a checkpoint is evaluated as the algorithm it starts with, and a label that names none still falls through |
| [tests/unit/test_logprob_chunking.py](../tests/unit/test_logprob_chunking.py) | The row chunking of the experience-phase log-probability forwards: the switch both forwards read, the packed-sequence guard, the batch-layer weight move, and that a chunked pass returns what one call returns |
| [tests/unit/test_math_answer_scoring.py](../tests/unit/test_math_answer_scoring.py) | Scoring a math answer: the answer text is parsed and never executed, what the parser accepts, the numeric tolerance, and the refusal to score without the packages the task asks for |
| [tests/unit/test_prompt_render.py](../tests/unit/test_prompt_render.py) | The role prompt renderer, including an unmatched brace left as it stands |
| [tests/unit/test_rebuild_5seed_tasks.py](../tests/unit/test_rebuild_5seed_tasks.py) | The task files of the main setting, and a 3-agent model evaluated by `final_eval.py` and read into Table 8 |
| [tests/unit/test_rebuild_aggregate_5seed.py](../tests/unit/test_rebuild_aggregate_5seed.py) | The aggregation of the main setting on synthetic records: means, the average column, every table of paired differences against scipy, Holm by hand, a diverged model, and the keys of the paper it writes |
| [tests/unit/test_rebuild_aggregate_e2.py](../tests/unit/test_rebuild_aggregate_e2.py) | The E2 aggregation and the two replication units it has to tell apart |
| [tests/unit/test_rebuild_bias_map.py](../tests/unit/test_rebuild_bias_map.py) | The influence estimator and the E3a bias map |
| [tests/unit/test_rebuild_context_scope.py](../tests/unit/test_rebuild_context_scope.py) | The generation-time context scope |
| [tests/unit/test_rebuild_e1_cells.py](../tests/unit/test_rebuild_e1_cells.py) | The E1 cell driver and the bucket meta injection |
| [tests/unit/test_rebuild_e1_signal_noise.py](../tests/unit/test_rebuild_e1_signal_noise.py) | The signal and noise decomposition of the E1 cells, the reliability it implies, and the measured one in its Spearman and Pearson readings |
| [tests/unit/test_rebuild_e1b_budget.py](../tests/unit/test_rebuild_e1b_budget.py) | The noise law across budgets: its formulas by hand, the agreement of two seeds against numpy and against the law on synthetic data, and the keys of Table R3 |
| [tests/unit/test_rebuild_e1b_cells.py](../tests/unit/test_rebuild_e1b_cells.py) | The E1b grid driver: grid size, seeds, the reuse of seed A's alternatives by seed B, and the layout the aggregation reads |
| [tests/unit/test_rebuild_e1b_reuse.py](../tests/unit/test_rebuild_e1b_reuse.py) | Reusing the alternatives of an earlier run |
| [tests/unit/test_rebuild_e3a.py](../tests/unit/test_rebuild_e3a.py) | The E3a null action injection |
| [tests/unit/test_rebuild_e3a_strata.py](../tests/unit/test_rebuild_e3a_strata.py) | The stratified E3a bias and its numpy recheck |
| [tests/unit/test_rebuild_e4_critic.py](../tests/unit/test_rebuild_e4_critic.py) | The E4 critic comparison on synthetic cells: the held-out split, the reference preparation, the training orchestration with the model parts faked, and the evaluation |
| [tests/unit/test_rebuild_e4_reference_cells.py](../tests/unit/test_rebuild_e4_reference_cells.py) | The E4 reference cell driver: replay count, replay seeds, the refusal of the cell's own seed, and the output layout |
| [tests/unit/test_rebuild_e6.py](../tests/unit/test_rebuild_e6.py) | Credit on code and on search: the eight cells of Table R6 the driver emits, and their aggregation, the held-out rule and the reference correlation included |
| [tests/unit/test_rebuild_eval_probe.py](../tests/unit/test_rebuild_eval_probe.py) | The start-accuracy probe and the candidate benchmark builders |
| [tests/unit/test_rebuild_export_tag_hf.py](../tests/unit/test_rebuild_export_tag_hf.py) | One checkpoint tag written out as a model directory: which key prefix the saved actor carries, what counts as a clean load, and the distance from the base snapshot that says the trained weights really landed |
| [tests/unit/test_rebuild_final_eval.py](../tests/unit/test_rebuild_final_eval.py) | The final evaluation: grouping by sample count, the generated per-group task file, avg@k, the boxed rate, the AIME merge, and what keeps a record from being `ok` |
| [tests/unit/test_rebuild_question_pool.py](../tests/unit/test_rebuild_question_pool.py) | The selection of the question pool: which question qualifies, the order, the ids, and the probes it refuses |
| [tests/unit/test_rebuild_reliability.py](../tests/unit/test_rebuild_reliability.py) | The reliability family: `c3.analysis.rebuild.{splithalf, noise_law, aggregate_e1, aggregate_e1b}` |
| [tests/unit/test_rebuild_replay_batched.py](../tests/unit/test_rebuild_replay_batched.py) | Bucket generation: one bucket at a time and a whole cell at once give the same bytes, every replay is its own draw |
| [tests/unit/test_rebuild_summary.py](../tests/unit/test_rebuild_summary.py) | One `summary.json` implementation for the whole of `c3/analysis/rebuild/` |
| [tests/unit/test_rebuild_workflows.py](../tests/unit/test_rebuild_workflows.py) | The task configurations of the depth study: the five deeper workflows plus the two-agent copy |
| [tests/unit/test_results_keys.py](../tests/unit/test_results_keys.py) | The key table of the paper: names, units and places only, the cells of every table it covers, and that it is the default manifest of every aggregation |
| [tests/unit/test_role_graph.py](../tests/unit/test_role_graph.py) | The role graph topological order, and the missing dependencies and cycles it refuses |
| [tests/unit/test_train_args.py](../tests/unit/test_train_args.py) | The trainer's command line: a task file sets what the command line leaves out, a misspelled option stops the run, the paper's runs keep the values of their recipes, and every option is read by something |
| [tests/unit/test_search_env.py](../tests/unit/test_search_env.py) | The search workflow: what a query returns, what a role with a tool records and a second run reads back, the reward, and the preparation script run whole on a two-question file |
| [tests/unit/test_task_datasets.py](../tests/unit/test_task_datasets.py) | The task loader: dataset specs from the task file, repository-relative paths and evaluation suite names |
| [tests/unit/test_task_datasets_align.py](../tests/unit/test_task_datasets_align.py) | Schema alignment before concatenating evaluation suites or training sources |
| [tests/unit/test_value_head_models.py](../tests/unit/test_value_head_models.py) | A critic and a reward model built from a saved one-layer model, which is where a new Transformers release shows |

The fixtures these use are [tests/fixtures/data/](../tests/fixtures/data):
`overlap_manifest.yaml`, `overlap_train.jsonl`, `overlap_eval_clean.jsonl` and
`overlap_eval_leak.jsonl`.

## Configuration single sources of truth

- dataset provenance and SHA pins: [configs/data_manifest.yaml](../configs/data_manifest.yaml)
- analysis defaults: [configs/analysis.yaml](../configs/analysis.yaml)
- task configs: [configs/tasks/](../configs/tasks)
- role configs: [configs/roles/](../configs/roles)

## Related docs

- paper-to-code mapping: [20_implementation_audit.md](20_implementation_audit.md)
- release surface rules: [50_release_policy.md](50_release_policy.md)
- data provenance and strict verification: [30_data_sources.md](30_data_sources.md)
- evaluation protocol: [32_evaluation_protocol.md](32_evaluation_protocol.md)
- network mirrors: [31_network_mirrors.md](31_network_mirrors.md)
- upstream provenance: [40_upstream.md](40_upstream.md)
