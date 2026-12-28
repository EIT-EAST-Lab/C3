# Changelog

All notable changes to this repository are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Version numbers do not signal breaking changes; an entry that has any names them
in its first paragraph.

## [Unreleased]

### Fixed

- MAPPO, and any other method with a critic or a reward model, starts under Transformers 5.
  Before this, building the critic stopped with `'CriticModel' object has no attribute
  'all_tied_weights_keys'`, also in the environment of `requirements/gpu.lock.txt`. The fix is
  upstream OpenRLHF's (`c0e2ee247`), and a CPU test now builds both kinds of model.

### Changed

- `requirements/gpu.lock.txt` is resolved again (vLLM 0.35.0, torch 2.14.0, Transformers
  5.25.1, DeepSpeed 0.20.3), and C3 and MAPPO have trained with it on four A100 GPUs, from the
  base model to the final checkpoint. The old file had 15 packages with published advisories;
  two are left, both without a fixed release so far.
- The installation guide says how to build flash-attn against torch 2.14, that the training
  machine needs `nvcc`, and how to make a first short run, with the flags for four 80 GB GPUs
  and the time it takes.

## [0.3.4] - 2026-12-28

**C3 without the training stack.** The estimator is now one file that can be copied into
another project, with a page on what a comparison against C3 has to keep. Nothing that
trains, evaluates or aggregates has changed.

### Added

- `c3/estimator.py`: the credit of Equation 4, credits on a tree of runs, the
  standardization of Appendix B.2, a `measure` for any workflow that can be replayed, and
  the signal, noise, reliability and continuation counts of Section 3. Standard library
  only. `python -m c3.estimator records.jsonl` prints the reliability of measured decision
  points in the terms of Table 1. The tests hold it to the trainer's credit and to the
  analysis behind Table 1, value for value.
- `docs/22_c3_as_a_baseline.md`: six conditions a comparison against C3 has to keep, test
  vectors for another implementation, and how to describe the method.

### Changed

- README and the abstract on the project page say what C3 does in words that cannot be read
  as an ablation: it samples several messages at one decision point and runs the downstream
  agents from each. The abstract is that of the ICLR 2027 final version.
- Both describe the critic of Section 4 as trained on C3's rollouts at other decision
  points, which is how Appendix B.7 trains it.
- README and project page link the first author's page.

## [0.3.3] - 2026-12-25

**This release covers the seven tables the ICLR 2027 version of the paper adds (R1 to
R7), and renames things on the way.** A prepared `data/` directory needs
`python scripts/10_data/prepare_code.py --out_dir data --overwrite 1` once, because the
MBPP rows change. `configs/results_keys_v3.json` is now `configs/results_keys.json`, the
`tables` block of `aggregate_5seed` has another shape, and three names of
`c3.utils.paper_train_contract` are gone; each is below.

### Added

- Training recipes for the variants of C3 (`RECIPE=variants`, Table R1), for MAPPO with
  C3's advantage scaling (`scale_matched`, Table R5, at 32 problems per iteration) and
  for the long-generation setting under five training seeds (`long_seeds`, Table R4). A
  recipe names its methods by label, an algorithm alone or with a variant (`C3_1X8`,
  `MAPPO_C3SCALE`), and the evaluation takes the same labels.
- `aggregate_5seed` writes Tables R1, R2, R5 and R7 beside Tables 2, 8 and 10, and leaves
  out, by name, a model that diverged in training. `aggregate_e2` writes Table R4 from
  the arm `a2_4b_seeds`.
- `c3/analysis/rebuild/e1b_budget.py`: the noise law at 16 times the budget (Table R3)
  and the budgets of Section 3.
- `scripts/70_rebuild/e6_cells.py` and `c3/analysis/rebuild/aggregate_e6.py`: credit on a
  coding and on a search workflow (Appendix B.10, Table R6).
- A search workflow: `configs/tasks/search.yaml`, two searchers and an answerer on
  HotpotQA. A role of a roles file may name a tool (`"tool": "search"`); its recorded
  output is its message with the tool's return, so a continuation reads the returns of
  its prefix from the record. `scripts/10_data/prepare_search.py` prepares the data, and
  the `cpu` and `train` extras install `bm25s`.
- The question pools of the coding and the search measurement ship as id lists,
  `configs/data/pool_code_ids.json` and `pool_search_ids.json`, like the math pool, and
  the summaries carry the counts of the probe behind each pool.

### Changed

- The key table has 475 keys, those of the seven new tables included, and is the default
  `--manifest` of every aggregation, so their commands no longer name it.
- `aggregate_5seed`: `tables` holds `rows` (arm, method, benchmark), `strongest_baseline`
  and `comparisons` (one list per table of the paper). It held one block per arm and a
  `significance` block.
- `python -m c3.utils.paper_train_contract args` prints `--marl_algorithm` with the
  method's flags, and `methods` prints the labels of a recipe.
- An MBPP problem shows its three tests after the statement, in the wording of the MBPP
  paper, and an MBPP+ problem the assertion EvalPlus shows: the statement alone does not
  name the function the tests call. A row keeps the statement in `text`.
- The documentation calls the runs of Tables 2 and 8 the main setting, as the paper does.
- `requirements/cpu.lock.txt` raises seven pins to releases without a published
  security advisory: aiohttp, certifi, filelock, multidict, pyasn1, urllib3 and
  yarl. Its header says why transformers stays. `requirements/gpu-paper.lock.txt`
  remains the untouched record of the paper's environment, and now says that some of
  its versions have such advisories.
- The README and the project page name the venue, ICLR 2027, at the top, and the
  package description in `pyproject.toml` names it too.
- The repository carries the title of the accepted paper, "The Trace Is the State:
  Unbiased Credit Assignment for LLM Agent Teams" (arXiv:2603.06859v5): the README,
  the project page and its abstract, the citation files, the social card and the
  headers that name the paper. The BibTeX entry notes the publication at ICLR 2027.

### Fixed

- The code scorer takes the text of the end-of-turn token off a message before it reads
  the program. A program written without a code fence used to fail on it as a syntax
  error.
- The code scorer raises an error when its worker process ends before it reaches the
  program. It used to score the program 0, so a machine on which no worker starts scored
  every program 0 without a word.
- The code scorer fixes the string hashing of its workers. A program whose answer follows
  the order of a set used to pass in one run and fail in the next.
- An empty or damaged id list of a question pool stops the preparation. It used to be
  skipped.

### Removed

- `PAPER_TRAIN_METHODS`, `PAPER_TRAIN_METHOD_N_SAMPLES` and `get_paper_train_n_samples`
  of `c3.utils.paper_train_contract`: a recipe carries its own `methods`, and every
  method spends `PAPER_TRAIN_BUDGET_B` runs per question.
- The arms and suites of `aggregate_e2` the paper does not report: `a3_4b`, `a2_m2`,
  `a3_m2`, `a2_code`, `MBPP+` and `MBPP-test`.

## [0.3.2] - 2026-12-24

**This release removes modules, commands and options, and changes a training
default.** C3's credit is now standardized within each question, as the paper
describes. The evaluation and figure code of the paper's first two versions, the
preparation of HumanEval and APPS, and the aggregations of experiments the paper
does not report are gone; every name is under Removed. A prepared `data/` directory
needs `bash scripts/10_data/prepare_all.sh --out_dir data --overwrite 1` once,
because OlympiadBench keeps fewer rows.

### Changed

- C3's credit is standardized within each question, across roles, as Appendix B.2
  of the ICLR 2027 version of the paper describes and as MAGRPO's advantages are:
  `--c3_adv_norm_scope question`, the default. Earlier releases standardized it
  within the alternatives of one decision point, which `--c3_adv_norm_scope sibling`
  still selects. `tests/mechanism/test_credit_standardization.py` checks both
  against values worked out by hand.
- The `main` and `a3` recipes sample 128 problems per iteration
  (`--vllm_generate_batch_size 128`), the rollout batch size of Table 5. Releases
  0.3.0 and 0.3.1 left the flag out and ran at the trainer's default of 32. The
  `long` recipe now states its 32, and all three state `--mappo_token_normalize`.
  `--magrpo_token_normalize` is no longer passed: it is read only under
  `--magrpo_adv_unit per_role`, and the recipes use `joint_action`.
- `scripts/70_rebuild/final_eval.py` checks more before it calls a record `ok`: a
  suite has as many problems as its file, every generation has a reward, and the
  accuracy equals the one the trainer logged. The record gains
  `n_questions_in_file`, `n_exact_match` (answers the scorer could not compare and
  scored by exact match), `extra_args` and `summarize_only`.
- `c3.analysis.rebuild.aggregate_5seed` lists what does not match the 5-seed
  protocol: a method without its 5 training seeds or one of its 4 benchmarks, a
  record of another method or workflow than its directory says, methods that do not
  share their seeds. A row with another number of seeds prints it.
- The results tree is `results/` by default for every driver and aggregation. A
  summary records its sources from the last `results` directory of their path.
- `aggregate_e1 --key_prefix E1full` is the prefix of the MATH500 sweep, which was
  `E1app`.
- `configs/data_manifest.yaml` names the license of every source, or says that its
  card states none. `THIRD_PARTY_NOTICES.md` credits MARFT and the projects its
  answer checker comes from, and the files under
  `c3/envs/math/backends/marft/` carry their origin.
- `requirements/cpu.lock.txt` drops matplotlib and the packages only it needed.
  `math-verify` is in the `train` extra as well, because the math task scores with
  it, and the core no longer asks for `regex` and `word2number`.
- One switch decides whether a run stops Ray when it ends: `OPENRLHF_RAY_STOP_ON_EXIT`,
  which `scripts/40_train/paper_train.sh` and `scripts/50_eval/paper_main_results.sh`
  set to 1 unless it is already set. `ray stop --force` stops every Ray job of the same
  user on the machine, and neither script had a way to turn it off.
- The CPU workflow runs with read-only repository permissions.
- The documentation is shorter and says one thing in one place.
  `docs/32_evaluation_protocol.md` explains how an answer is scored,
  `docs/30_data_sources.md` how the question pool was selected and what the code
  scorer does not guard against, and `docs/41_changes_from_openrlhf.md` lists the
  numerical differences from upstream.

### Added

- `scripts/70_rebuild/question_pool.py`: the selection of the 500 questions E1 and
  E1b are measured on, from the bucket file of a probe to
  `configs/data/pool_informative_ids.json`.
- `scripts/70_rebuild/e4_critic.py evaluate --second-reference`: how far two
  16-continuation references agree with each other, and the bootstrap intervals of
  C3 and of the three critics (Section 4, Appendix B.7).
- `e1_signal_noise` writes the largest gap between the implied and the measured
  reliability, and the same reading with Pearson in place of Spearman
  (Appendix B.5).
- `--no-eval_at_start` skips the evaluation before the first update.
- Tests for the credit standardization, the math answer scorer, the question pool,
  the training command line and the executor's limits.

### Fixed

- A math answer can no longer run as Python. SymPy's parser evaluates the string it
  is given; `c3/envs/math/backends/marft/safe_parse.py` admits numbers, names,
  operators and a fixed list of functions, and bounds the size of a number, before
  SymPy sees it.
- A task that asks for the `marft` scorer in an environment without SymPy,
  pylatexenc or math-verify stops with the install command. It used to score by
  exact match.
- When scoring raises on every answer of a batch, the run stops. A single answer
  that raises still counts as 0, and is logged.
- The code scorer reads fenced blocks marked `python3` and `py`, and a program whose
  error message is very long is reported as failed instead of as a timeout.
- An error while a batch enters the replay buffer stops the run. It used to be
  retried item by item, which added part of the batch a second time.
- The critic options of C3's `value_assisted` and `value_only` variants can be set
  in a task file; their command-line defaults used to win over the file. An unknown
  value of such an option stops the run.
- The optional Q-critic clips its gradients at `--max_norm`. It read an option that
  does not exist and clipped at 0.5.
- OlympiadBench is prepared without the problems that have several answers or a
  unit, which a scorer that compares one answer string cannot grade: 573 of 674
  rows. The filter counted the entries of a list that always holds one string, so 92
  rows with several answers stayed in.
- A row cap of 0 or below (`limit` in a task file, `--max_samples`) is an error. It
  used to mean no cap.
- `scripts/30_smoke/preflight_repro.sh` sets `results/` aside like the other
  generated directories before it audits the tree.

### Removed

- The evaluation and figure code of the paper's first two versions:
  `c3/reporting/` (`main_results`, `analysis_results`, `plot_paper_figures`),
  `c3/analysis/metrics.py`, the `credit`, `influence` and `latex` subcommands of
  `python -m c3.analysis.analysis`, `scripts/60_analysis/`,
  `configs/main_results_registry.yaml`, the `sweep` command and the registry
  options of `scripts/50_eval/paper_main_results.sh`, and the registry options of
  `scripts/20_models/download_models.sh`. The suites of the task files had changed
  since those versions, so this code no longer reproduced them.
- Aggregations of experiments the paper does not report:
  `c3/analysis/rebuild/{coupling,duplicates,aggregate_e1c_temp,aggregate_e5}.py` and
  `scripts/70_rebuild/replay_tokens.py`.
- HumanEval and APPS: `--prepare_humaneval` and `--prepare_apps`. No task trained or
  evaluated on them. `--prepare_eval_probe_sets`, the former name of
  `--prepare_candidate_benchmarks`, is gone too.
- Unused code: `c3/baselines/group_baseline.py`, `c3/credit/prompts.py`, and
  `grader.py` and `parse_utils_qwen.py` of `c3/envs/math/backends/marft/`.
- Training options no code read: `--actor_init_on_gpu`, `--ptx_coef`, `--perf`,
  `--dump_rollouts_max_experiences` and `--dump_c3_batch_data_max_rows`; and the
  `c3/credit_tag/*` metrics, which were always 0.

## [0.3.1] - 2026-10-03

### Changed

- New logo: three runs leave one decision point and open into the letter C,
  the mark drawn from counterfactual continuation itself. Light and dark
  variants, the standalone mark, a favicon for the project page and a new
  social card are generated from one drawing, with all text set as outlines.
- The README now carries what a reader of the paper needs first: overview,
  method, results, a quickstart, how to reproduce the paper, repository
  layout and citation. Installation tiers, data preparation, the GPU path,
  workflows and the release gate moved to `docs/`, mostly
  `docs/00_getting_started.md`; nothing was dropped.
- The project page uses the new favicon and social card.

## [0.3.0] - 2026-10-03

**The training recipes, the trainer defaults and the experiment drivers follow
version 3 of the paper** (arXiv:2603.06859v3, "The Trace Is the State: Exact
Credit Assignment for LLM Agent Teams"). `scripts/70_rebuild/README.md` maps
every driver to the table and section of the paper it produces. The README, the
project page, the citation metadata and the logo carry the paper's version 3
title, authors and reading of the name: C3, credit assignment by counterfactual
continuation.

### Changed

- `c3/utils/paper_train_contract.py` holds three training recipes by name, one
  per trained table of the paper: `main` (Table 2, the 5-seed run of the 2-agent
  workflow), `long` (Table 7, the long-generation run) and `a3` (Table 8, the
  5-seed run of the 3-agent workflow). Every value is taken from Table 5,
  Table 6 or Appendix B.2 and names its source beside it; a setting the paper
  does not state is taken from the configuration of the reported run and says
  so. The 5-seed recipes generate up to 512 tokens, train 5 passes at micro
  batches 64 and 32 and evaluate every 5 percent of the run; the long recipe
  generates up to 2048 tokens, trains 2 passes of 5,000 problems at micro
  batches 4 and 8 and evaluates every 25 percent. Every recipe runs one PPO
  epoch per batch and 8 rollouts per instance for every method. C3 runs the
  reward-only credit with the leave-one-out baseline, fanout `2,4` on the
  2-agent workflow and `2,2,2` on the 3-agent one. MAPPO's critic is
  `jhu-clsp/mmBERT-base` with a 64-step warmup. `PAPER_TRAIN_RECIPE`,
  `PAPER_TRAIN_STORE_TRUE_FLAGS` and `PAPER_TRAIN_DEPARTURES` are replaced by
  `PAPER_TRAIN_RECIPES`, and the module has a command line,
  `python -m c3.utils.paper_train_contract {recipes,task,seeds,args}`.
- The 5-seed recipes train on the MATH training split alone
  (`configs/tasks/math_5seed.yaml` for `main`, `configs/tasks/math_5seed_a3.yaml`
  for `a3`), as Table 5 states; the long recipe keeps `configs/tasks/math.yaml`.
  They also pack sequences into micro-batches under a per-GPU token budget
  (`--packing_samples --use_dynamic_batch --train_max_tokens_per_gpu 32768
  --rollout_max_tokens_per_gpu 32768`), and C3 passes
  `--advantage_estimator reinforce`, both from the configuration of the
  reported run. The long recipe saves a checkpoint every 250 steps and keeps 3
  (`--save_steps 250 --max_ckpt_num 3`), so the step-250 checkpoint of Table 7
  is on disk when the run ends.
- `scripts/40_train/paper_train.sh` takes `RECIPE=main|long|a3` (default
  `main`) and trains the math task of that recipe for MAPPO, MAGRPO and C3 over
  the recipe's training seeds: 0 to 4 for `main` and `a3`, 0 for `long`. The
  code task is no longer part of the matrix. Every flag comes from the contract,
  including `--c3_credit_variant`, `--critic_pretrain`, `--critic_warmup_steps`,
  `--max_epochs` and `--train_epochs`. `DRY_RUN=1` prints the final command line
  of every run and starts none. `EXTRA_ARGS` is appended to every run, for the
  flags of the machine's hardware layout. Run ids are now
  `paper_<recipe>_<method>_math_seed<k>`. Every run keeps its checkpoints under
  its own run directory (`--ckpt_path ckpt/_runs/<run_id>`).
- `scripts/20_models/download_models.sh` downloads the models of the paper,
  `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B` and `jhu-clsp/mmBERT-base`,
  beside the registry's two Qwen2.5 models, which belong to the evaluation
  protocol of the earlier versions. `--models paper|early|all` (default `all`)
  picks the set.
- The `--manifest` help of every aggregation points at
  `configs/results_keys_v3.json`.
- `--c3_credit_variant` defaults to `reward_only`, which is C3 as the paper
  defines it, with no critic. `value_assisted` and `value_only` remain
  available. The fallbacks that read the variant off the arguments use the same
  default.
- `scripts/70_rebuild/e3a_cells.py` draws its decision points from `MATH500` by
  default, the first 150 questions of the suite. `--split MATHPOOL` selects the
  screened pool.
- `configs/main_results_registry.yaml`, `scripts/50_eval/paper_main_results.sh`
  in its `sweep` mode, `scripts/60_analysis/paper_analysis_figs.sh`,
  `c3/reporting/main_results.py` and `c3/reporting/plot_paper_figures.py` say in
  their headers that they implement the evaluation protocol of the paper's
  earlier versions, v1 and v2. The final evaluation of v3 is
  `scripts/70_rebuild/final_eval.py`, aggregated by
  `c3.analysis.rebuild.aggregate_5seed` for the 5-seed runs and
  `c3.analysis.rebuild.aggregate_e2` for the long-generation run.
- The package version is 0.3.0, and its description reads "Official
  implementation of C3, credit assignment by counterfactual continuation for LLM
  agent teams."
- `README.md` is rewritten for version 3 of the paper: its title and status,
  the TL;DR, Figure 1 of version 3 with its caption, the key results with
  Table 2 (the 5-seed run of the 2-agent workflow), how each experiment is
  reproduced, and the BibTeX entry. The two figures of version 1 (the token
  Pareto plot and the learning dynamics), the 3-agent table with its MBPP
  columns and the CORY comparison are removed. The workflow sections name the
  training recipes, the final evaluation of each trained table, and the
  registry sweep and analysis figures as the protocol of the earlier versions.
- `project-page/index.html` is rewritten for version 3: title and description,
  the eight authors and three affiliations, the abstract, three sections with
  Figure 1, Figure 2 and Table 2, four headline numbers, the reproduction
  commands and the BibTeX entry. `project-page/assets/C3.bib` carries the same
  entry, and `project-page/styles.css` gains the styles of the table.
- `CITATION.cff`: the software title is "C3: Credit assignment by
  counterfactual continuation", the preferred citation is the version 3 title,
  and both author lists have the eight authors of version 3, with Jinghan Wang
  added. Version 0.3.0.
- `figs/c3-logo-light.svg` and `figs/c3-logo-dark.svg` read "credit assignment
  by counterfactual continuation", with the line pinned to its box by
  `textLength`; `figs/c3-social.png` is redrawn from the new logo with the
  version 3 title. `figs/fig1_overview.png` is Figure 1 of version 3, and
  `figs/fig2_prediction.png` (Figure 2 of version 3) is added;
  `figs/fig_learning_dynamics_4b.png` and `figs/fig_pareto_tokens_4b.png` are
  removed, and `.github/workflows/project-page.yml` copies the new set.
- `docs/00_getting_started.md`, `docs/10_code_map.md`,
  `docs/20_implementation_audit.md`, `docs/32_evaluation_protocol.md` and
  `docs/51_release_checklist.md` point at the training recipes, the final
  evaluation and the experiment drivers of version 3, and name the registry
  sweep and the analysis figures as the protocol of the earlier versions.
  `docs/32_evaluation_protocol.md` says which run each part of the protocol
  belongs to: avg@k at 2048 tokens for the long-generation run (Table 7), and
  greedy decoding at 512 tokens with the paired tests of Table 10 for the
  5-seed runs.

### Added

- `c3/analysis/rebuild/e1_signal_noise.py`: the signal and the noise behind
  split-half reliability on the E1 cells, and the reliability S / (S + 2N) they
  imply (Table 1, Implied column; Table 3, lower block).
- `scripts/70_rebuild/e1b_cells.py`: the cells of the noise-law grid (Table 3,
  upper block), n and c in {2, 4, 8}, 500 decision points, continuation seeds
  1001 and 2002, the second reusing the alternatives the first recorded.
- `c3/analysis/rebuild/e3a_strata.py`: the bias of the two high-influence strata
  of E3a (Table 9), through the aggregation's own code and checked a second time
  with plain numpy.
- `scripts/70_rebuild/e4_critic.py` and `scripts/70_rebuild/e4_reference_cells.py`:
  the learned-critic comparison (Section 4, Appendix B.7), from the held-out
  split through the 16-continuation reference cells, the mmBERT-base critic
  sweep and refit, scoring, and the rank-correlation evaluation.
- `c3/analysis/rebuild/e2_tokens.py` and `c3/analysis/rebuild/e2_curves.py`: the
  training-token account and the monitoring curve of a run, read from what its
  run directory records. `aggregate_e2` writes the token account into the
  compute keys, reports a resumed run's repeated steps apart from unreadable
  lines, and stops with exit code 3 on a damaged evaluation record unless
  `--allow-broken-records` is given.
- `scripts/70_rebuild/export_tag_hf.py`: one DeepSpeed checkpoint tag written out
  as a Hugging Face model directory, so an earlier step (the step-250 row of
  Table 7) is evaluated like a final model. It loads the model on the CPU
  without `accelerate`, which the CPU tier does not install. A method label of
  the form `<method>_s<step>` is evaluated under its method's algorithm, and
  `aggregate_e2` reports such a row as supplementary and in no comparison.
- `--logprob_micro_batch_size`: splits the experience-phase log-probability pass
  of the policy and the reference model into row chunks, which return the same
  numbers and lower the peak memory of one question group. The long recipe sets
  it to 4 for MAPPO and MAGRPO.
- `scripts/70_rebuild/README.md`: the code names of the drivers against the
  paper's tables and sections, and the commands of each experiment.
- `c3/analysis/rebuild/aggregate_5seed.py`: the 5-seed runs. Tables 2 and 8 as
  the mean and standard deviation over training seeds of MATH500, AIME 2025,
  CMATH, GSM8K and their average, and the paired test of Table 10 (C3 minus the
  baseline with the higher MATH500 mean, paired by training seed, two-sided t
  test with its 95 percent interval, Holm over the four benchmarks). `--table`
  writes the three tables as Markdown.
- `configs/tasks/math_final_eval_a3.yaml`: the evaluation of the 3-agent 5-seed
  run with `final_eval.py`, on the four benchmarks of Table 8 with the 3-agent
  team.
- `configs/results_keys_v3.json`: the result keys the paper prints, with their
  unit and the table, figure or section they appear in, and no value. It has
  the manifest's shape, so the aggregations accept it as `--manifest`. The keys
  of the 5-seed runs are named `E2main.<arm>.*`; the training-token column of
  Table 8 has no key and is not aggregated.

### Fixed

- `--ref_reward_offload` moves the reference model's weights to the CPU between
  batches; it used to set a ZeRO-3 key that ZeRO-2 ignores.
- With `--adam_offload`, the DeepSpeed configuration carries
  `zero_force_ds_cpu_optimizer: false`, so torch's AdamW may update the
  offloaded optimizer states.
- `scripts/40_train/paper_train.sh` passed one `--ckpt_path` to every run of a
  recipe, so the runs shared `ckpt/_actor/`: a later run rotated out or
  overwrote the checkpoints of an earlier one, the step-250 checkpoint of the
  long recipe's MAGRPO run among them. Each run now has its own.

## [0.2.4] - 2026-09-19

**This release removes import paths.** Five aliases kept since 0.2.0 are gone,
and four subpackages are renamed. The full mapping is below; nothing else about
the installed package changed. `tests/contract/test_release_surface.py` now
fails if any withdrawn path still resolves, so the old spellings cannot come
back by accident.

### Changed

- Every `c3` subpackage is now named for what it holds. `c3.algorithms` became
  `c3.baselines`, because it holds the comparison methods and not this paper's
  own; `c3.mas` became `c3.protocol`; `c3.tools` became `c3.reporting`, and the
  environment probe that shared it moved to `c3.utils.env_smoke`;
  `c3.integration` became `c3.task`, whose two modules are now `c3.task.config`
  and `c3.task.datasets`; and `c3.credit.counterfactual` flattened into
  `c3.credit`. One file under it was named for the one thing it does not do, so
  its role graph builder is now `c3.credit.role_dag` and its critic input
  formatter is `c3.credit.q_prompt`.

  | Old import path | New import path |
  |---|---|
  | `c3.algorithms.*` | `c3.baselines.*` |
  | `c3.mas.*` | `c3.protocol.*` |
  | `c3.tools.main_results` | `c3.reporting.main_results` |
  | `c3.tools.analysis_results` | `c3.reporting.analysis_results` |
  | `c3.tools.plot_paper_figures` | `c3.reporting.plot_paper_figures` |
  | `c3.tools.env_smoke` | `c3.utils.env_smoke` |
  | `c3.integration.marl_specs` | `c3.task.config` |
  | `c3.integration.task_datasets` | `c3.task.datasets` |
  | `c3.credit.counterfactual.baselines` | `c3.credit.role_dag` and `c3.credit.q_prompt` |
  | `c3.credit.counterfactual.*` (the rest) | `c3.credit.*` |

- The test suite says what kind of test each file is: `tests/mechanism/` for the
  credit-assignment arithmetic, `tests/contract/` for the release surface and
  the data contracts, `tests/unit/` for everything else. `pytest -q tests` is
  unchanged.

### Fixed

- `data/MBPP_PLUS/test.jsonl` was 378 empty rows, and the manifest pinned the
  `sha256` of exactly that file, so `--strict 1` waved it through and the MBPP+
  evaluation suite scored nothing on every run. The row builder read the MBPP
  column names `text`, `code`, `test_list` and `test_setup_code` out of an
  EvalPlus 0.3.1 task, which carries `prompt`, `canonical_solution`, `assertion`,
  `contract`, `entry_point`, `atol`, `base_input`, `plus_input` and `task_id`.
  Reported as issue 2, with the diagnosis.

  The artifact is now the whole benchmark: 378 tasks and 41,015 tests, one for
  each of the 1,174 base inputs and 39,841 plus inputs. Each row carries the
  statement taken out of the EvalPlus docstring prompt, the reference solution,
  every input as a Python literal, and a `test_setup_code` that computes the
  expected value by running the reference and compares with EvalPlus's own rules,
  including its set comparison, its output-is-not-None rule and its float
  tolerance. The expected values are not stored because writing them out comes to
  1.3 GB; 4.9 MB of inputs and code carries the same information. What keeps a
  candidate from writing its own verdict is the order the evaluator runs things
  in: the generated setup opens by capturing the entry point and deleting the
  name, which raises `NameError` until a candidate has run, and the evaluator
  then runs the whole block after the candidate instead. `cmath` is on the
  sandbox import whitelist for the three complex-number problems, and the row
  asks for 120 seconds, which is twice the 60 EvalPlus allows one task because
  every input here runs twice, once by the reference and once by the candidate.
  One problem needs that: its reference alone runs for about 30 seconds and both
  sides together measured 57.6, against an `RLIMIT_CPU` of timeout plus one.
  `Mbpp/596` needs `sys`,
  which is not on that whitelist, so it scores 0 for every candidate; that is
  stated in `docs/30_data_sources.md` rather than worked around.

  `--mbpp_plus_seed` and `--mbpp_plus_max_tests` are gone with the builder they
  belonged to, and with them the `int("Mbpp/100")` that failed and left every row
  of the file sharing one sampling seed. An EvalPlus task id that does not parse
  is now a failure rather than a silent `0`.

- `data/MBPP/train.jsonl` held 54 problems that also occur in MBPP+. MBPP+ is
  drawn from the sanitized MBPP, which spans the whole id range, so 108 of its
  378 task ids are MBPP train-split ids. Nothing could see this while the MBPP+
  artifact had no problem statement in it. The training artifact is now written
  minus every problem that occurs in either evaluation file, which is 3 from
  MBPP-test and 54 from MBPP+, so 374 upstream rows become 317 and the `sha256`
  pin moves with them.

- A p value in a summary was written as a LaTeX math fragment, `$<\!0.001$`,
  which the paper's macro generator refuses: its escaper turns a dollar sign
  into a literal one and rejects a backslash or a brace, so the first real p
  value to reach it stopped the generator rather than the build. The three
  tiers are unchanged and are now plain text, `< 0.001`,
  `< 0.01` and `= 0.30`. Typography belongs to the `.tex`, which writes
  `$p$ \res{...}`, and a value in a summary carries no LaTeX control character.

- The sandbox resource limits landed on whatever process asked for them. `setrlimit`
  applies to the caller, and `c3/envs/code/executor.py:_apply_rlimits` is written for
  the child that runs one untrusted sample, where a CPU budget and a 4 GB address
  space are the point. A caller in a main process capped itself instead: that is how
  a test reaching `_exec_all` directly gave the pytest process a 4 GB address space
  and ended a Linux CI run with an INTERNALERROR inside pathlib rather than with a
  failing test, while the same commit passed on Windows, where `import resource`
  fails and the whole function is a silent no-op. It now returns without doing
  anything when `multiprocessing.parent_process()` is `None`, so the worker keeps its
  limits and nothing else acquires any.

- `data/MATH/train.jsonl` still shared one problem with `data/MATH/test_full.jsonl`,
  which the overlap gate reported as a `MATH-train x MATH-test` failure, and held
  one problem twice. `EleutherAI/hendrycks_math` at the pinned revision ships the
  equilateral triangle problem whose answer is 315 as Level 5 Geometry in the train
  split and as Level 3 Precalculus in the test split, and ships one Level 5 algebra
  problem twice with two different solution texts. `MATH-train` is now written minus
  the repeated statements and minus every problem that also occurs in the test split,
  which is the rule `CMATH-train` and `MBPP-train` already follow, keyed on the
  normalized problem statement that the gate itself compares. 7,498 rows become
  7,496 and the `sha256` pin moves with them. Reported as issue 2.

### Removed

- The five import aliases introduced in 0.2.0 (`c3.algorithms.c3`,
  `c3.analysis.c3_analysis`, `c3.credit.c3`, `c3.text_sanitize`,
  `c3.tools.c3_env_smoke`). `docs/50_release_policy.md` now states when a shim
  is created, which release removes it, and which test enforces that.

- The MBPP+ fallback source. `fallback_mbpp@<HF_COMMIT_SHA>` was a second
  provenance form that wrote the MBPP test problems, with the three original MBPP
  assertions, under the MBPP+ name whenever EvalPlus was unavailable. That is
  MBPP and not MBPP+, and a file that quietly holds another benchmark is worse
  than a file that is missing. EvalPlus is the only source now, and preparation
  fails with the mirror instructions when it cannot be loaded.

### Added

- A write door in both data preparation scripts. A prepared row now has to carry a
  problem statement under one of the keys `c3/task/datasets.py` reads, and an
  evaluation row has to carry tests the evaluator can run; the first row that does
  not stops the run, and no file is written. The check also runs against an artifact
  that is being verified rather than written, which is the state the empty MBPP+ file
  was in on every rerun after the first. A `sha256` pin says that a file is the one we
  produced, never that it is usable, and this is the difference that let 378 empty
  rows pass as a benchmark.

- `c3/analysis/rebuild/aggregate_e2.py`, the aggregation of the training arms.
  It reads every `final_eval_record.json` under
  `<results>/<arm>/<method>/train_s<k>/eval_s<j>/` and writes the `E2.*` keys of
  the results manifest through the package's one summary writer. Which
  replication unit an arm has is an explicit decision rather than an inference
  from the shape of the data: one training seed means the spread reported is
  between evaluation runs of one model and no paired interval or p value is
  written at all, while more than one means each seed is first reduced to the
  mean of its evaluation runs and the mean, the spread and the paired reading
  are taken over the seeds, with Holm across the four mathematics benchmarks.
  The summary records the mode it used, per arm and overall.

- `docs/10_code_map.md` lists every test file rather than 17 of the 27, and
  `tests/contract/test_release_surface.py` fails when a test file is missing from
  it.

- The E1 aggregation reads a noise measurement out of every sweep cell without a
  second run: the even and the odd replays of one group are two independent
  estimates of the same advantage vector, so their disagreement measures the
  noise and the derived law predicts it at the half's own budget. One estimator
  serves both readings, called with two continuation seeds or with two halves.
  The summary carries the ratio per cell, its median, and its rank correlation
  with the branching factor.

## [0.2.3] - 2026-09-15

### Fixed

- `scripts/40_train/paper_train.sh` passed none of the paper's batch
  configuration and several of its optimization settings, so a run launched from
  it silently fell back to the trainer's library defaults: instance batch 128
  where the paper's Table 3 (numbering and values of version 2) says 256, rollout
  batch 512 where it says 128, micro batches 4 and 8 where it says 64 and 32, one
  PPO epoch per batch where it says five, no KL target where it says 0.1, the k1
  KL estimator where it says k3, and no bf16. This is the second half of issue #1.
  The table's recipe now lives in `c3/utils/paper_train_contract.py`, the
  launcher renders its flags from there rather than spelling them out, and
  `tests/test_release_contracts.py` checks that every flag in the recipe exists
  in the trainer's parser, that the launcher does not write any of them a second
  time, and that the two deliberate departures from the table are declared with
  their reasons and actually passed. Those two are the generation cap of 2048
  and the evaluation every tenth of the run, both argued in
  `docs/32_evaluation_protocol.md`.

### Added

- The E1 aggregation writes the two counts behind every sweep reliability
  number: the groups it is read on, and the share of the collected groups that
  the exclusion rule dropped. The derived rows already carried them; the
  exclusion rate moves with the branching factor, so a reliability read on a
  tenth of the pool is a different claim from one read on most of it.

## [0.2.2] - 2026-09-15

### Fixed

- The `scipy` pin added in 0.2.1 was the then-current release, 1.18.1, which
  requires CPython 3.12 and publishes no wheels for 3.11. This repository
  supports 3.11 (`requires-python = ">=3.11"`), both lock files were resolved on
  3.11, and CI installs on 3.11, so the CPU tier could no longer be installed
  from `requirements/cpu.lock.txt` at all. Both locks now pin `scipy==1.17.1`,
  the last release that ships 3.11 wheels, and the header of each lock records
  why that one pin is held by hand rather than taken from a fresh freeze.
  Verified on CPython 3.11.15 in a virtual environment built from the lock alone:
  the install completes, `pip check` is clean, the 627 unit tests pass, both
  fixture smokes pass, and the pre-release audit passes. The same suite passes
  with this pin on 3.12, so the downgrade costs nothing at the other end of the
  supported range.

## [0.2.1] - 2026-09-15

### Fixed

- `scipy` is a dependency of the `c3` package (the rebuild analysis package
  imports it) and is pinned in both lock files. It was missing from
  `pyproject.toml`, `requirements/cpu.lock.txt` and `requirements/gpu.lock.txt`,
  so the `cpu-tier` job of the 0.2.0 release could not collect four test
  modules. With the pin the suite passes on the locked CPU tier (627 tests, none
  skipped).

## [0.2.0] - 2026-09-15

The first release after the maintenance pass of September 2026. The entries under
"Prepared on 2026-09-08" further down belong to this same release; nothing between
0.1.0 and this tag was published.

### Added

- Six workflow configurations for the depth study, all on the same data as
  `configs/tasks/math.yaml`: `math_a3.yaml` (three agents), `math_mt4.yaml`
  (four turns), `math_branch.yaml` (branching), `math_c5.yaml` (five-agent
  chain), `math_c10.yaml` (ten-agent chain), and `math_screen.yaml` for the E1
  screening pass. The role files are
  `configs/roles/math/roles_{trio,mt4,branch,c5,c10}.json`.
- `scripts/70_rebuild/e1_cells.py` and `scripts/70_rebuild/e3a_cells.py`, which
  emit and optionally run the bucket-generation cells of the E1 depth study and
  of the E3a bias map. `--dry-run` prints the commands and the cell count, and
  needs neither a GPU nor a model.
- `scripts/70_rebuild/eval_probe.py`, which measures the start accuracy of a
  base model on the candidate benchmarks. It drives the existing evaluation
  path in two decodings (greedy, and four samples at temperature 0.7) and writes
  a `probe_summary.json` with Wilson intervals per suite.
  `EVAL_PROBE_EXTRA_ARGS` is appended to the trainer flags, which is where the
  attention backend and the GPU counts of the host go.
- `c3/analysis/replay_batched.py`, cross bucket batched counterfactual replay. It
  keeps the semantics of `ReplayRunner.run_bucket` and only changes when the
  calls are issued: every bucket that needs a generation at the same stage is
  handed to the policy in one `sample_many` call.
  `c3.analysis.analysis build-buckets --batched` selects it.
- `build-buckets --meta_json`, which merges experiment meta into every written
  bucket, and `--inject_literal_candidate` with `--null_form`, which put a null
  arm at `j=0` in both the sequential and the batched path and record it in the
  bucket meta.
- `build-buckets --reuse_candidates_from <buckets.jsonl>`, which replays the
  alternatives an earlier run recorded instead of sampling its own. The two runs
  of a noise cell have to share the alternatives and differ only in the replays,
  otherwise the paired difference of their two advantage vectors also carries
  the difference between two different actions. Decision points are matched on
  `question_id` and `ctx_hash`; one the source does not cover is an error naming
  it, not a resampled bucket. The flag is refused together with
  `--inject_literal_candidate`, and refused against a source built for a
  different number of alternatives per bucket; a source bucket that came up
  short of its own request is reused at the count it has. The sequential path
  and the batched path both support it, and every reused bucket records
  `candidate_reuse`, `candidates_from` and `n_alternatives_effective` in its
  meta.
- `build-buckets --batch_prompts` (default 4096), the prompts per engine call of
  the batched path. It does nothing without `--batched`.
- A `Reliability and Ablation Drivers` section in `README.md` and a `Rebuild
  study: reliability and ablation` section in `docs/10_code_map.md`, covering the
  drivers, the analysis modules, the task configurations and the tests this
  release adds.
- `c3/analysis/rebuild/`, the analysis package of the rebuild study: split-half
  reliability with a group bootstrap (`splithalf.py`), the duplicate rate
  (`duplicates.py`), the estimator noise law (`noise_law.py`), answer-level
  plug-in influence with the Miller-Madow correction, in nats (`influence.py`),
  the ablation bias map (`bias_map.py`), the paired coupling contrast
  (`coupling.py`), one `summary.json` writer (`summary.py`), and the aggregators
  `aggregate_e1.py`, `aggregate_e1b.py`, `aggregate_e1c_temp.py`,
  `aggregate_e3a.py` and `aggregate_e5.py`.
- `scripts/10_data/check_overlap.py`, the contamination gate. It fails when an
  evaluation problem also occurs in a training file, `prepare_all.sh --strict 1`
  runs it last, and it imports the standard library only.
- Five candidate evaluation benchmarks in the manifest: Minerva Math,
  OlympiadBench (the English, text-only, open-ended maths subset), AMC23, AIME24
  and AIME25. They are evaluation only; `configs/tasks/math.yaml` evaluates on
  four of them; nothing trains on them.
  `prepare_math.py --prepare_candidate_benchmarks` defaults to `1`, and
  `--prepare_eval_probe_sets`, the former name of that flag, stays as an alias
  for one release.
- `configs/tasks/math_eval_probe.yaml`, the probe task. Its evaluation suites are
  MATH500, the five candidate benchmarks and the two ceiling controls, eight
  suites, each capped at 100 problems.
- Fifteen test files for the above: the two cell drivers and the probe, the
  analysis package, the workflow configurations, the batched replay path,
  the context scope, the bucket guard, the overlap gate, the data-preparation
  gates and the schema alignment. Four fixtures under `tests/fixtures/data/`
  come with them.
- `MATH-test`, the canonical MATH test split, as a manifest entry and as
  `data/MATH/test_full.jsonl`. It is the union of the seven subject `test`
  configs of `EleutherAI/hendrycks_math` at the revision `MATH-train` already
  reads, written by the same builder, so the row format and the deduplication
  rule are shared and cannot drift apart. It is the set MATH500 is drawn from,
  it is an evaluation artifact under the naming contract, and the overlap gate
  checks it against every training file. `prepare_math.py --prepare_math_test`
  defaults to `1`.
- `MATH-pool`, the informative-question pool of the E1 screening pass, as an
  optional manifest entry and as `data/MATH/pool_informative.jsonl`. The
  repository ships the selection as an id list,
  `configs/data/pool_informative_ids.json`, rather than as problem statements, so
  no dataset row is redistributed; `prepare_math.py --prepare_math_pool`
  (default `1`) takes the rows that list names out of `MATH-test`, in that order,
  and fails when one of the ids is not there. While the list is empty the builder
  prints a skip line and writes nothing.
- `c3/analysis/rebuild/pool_ids.py`, the one definition of the id of a prepared
  math row: its `unique_id`, or the first 16 hexadecimal characters of the
  SHA256 of its problem statement. The pool builder and the screening pass that
  writes the id list both call it, so they cannot disagree about what a row is
  called.
- `tests/test_prepare_math_pool.py`, covering the test-split builder, the id
  rule, the id list and the pool builder.
- A contract test that every role prompt states the size of its own team, so a
  prompt copied from a smaller workflow cannot keep the smaller number.
- Attribution entries in `THIRD_PARTY_NOTICES.md` for the five candidate
  evaluation benchmarks, and the two new MATH artifacts under the existing MATH
  entry.
- `aggregate_e1 --key_prefix` names the leading segment of the keys written, so
  the full-suite appendix tree `E1_math500all` writes `E1app.*` instead of
  colliding with the question-pool tree's `E1.*`. Aggregating the appendix tree
  under the default prefix is refused with the flag to pass. Every E1 summary now
  records the tree it read and the prefix it wrote at the top level
  (`results_root`, `key_prefix`).
- The E3a bias map reports a stratum thinner than ten decision points, on stderr
  and in the note of every key read off it. The median split is
  unchanged and no key is dropped: this only makes a degenerate split visible in
  the summary instead of leaving it to be noticed in the stderr of the run.
- `scripts/70_rebuild/replay_tokens.py` counts what one replay of the deep chain
  regenerates downstream, for `E1.c10.median_prefix_tokens`, which needs a
  tokenizer and the model files and so cannot come from the aggregation. Its
  `--dry-run` reports what the bucket files carry without either.
- `scripts/70_rebuild/final_eval.py` and `configs/tasks/math_final_eval.yaml`,
  the final evaluation: the one evaluation per trained model the reported table
  is read off. The estimator is avg@k with k fixed per suite (4 for MATH500,
  Minerva-Math and the two saturation controls; 16 for AMC23 and the two AIME
  files). One evaluation run has exactly one
  `--eval_n_samples_per_prompt`, so the driver groups the suites by k, writes one
  generated task file per group that is the source task with its suites narrowed,
  and runs one evaluation per group through `paper_main_results.sh one`. It
  writes an evaluation record carrying, per suite, the avg@k accuracy, k, the
  problem count, the boxed rate, a Wilson interval and the k rewards of every
  problem, plus the merged 60-problem `AIME` entry. `--dry-run` prints the
  commands and needs neither a GPU nor a model; `FINAL_EVAL_EXTRA_ARGS` carries
  the machine details.
- `docs/32_evaluation_protocol.md` states the protocol: the benchmarks, the
  decoding, the arithmetic that fixes k per suite, the definition of the boxed
  rate and what the evaluation record holds. The README points at it.
- `tests/test_rebuild_final_eval.py`, covering the grouping by sample count, the
  generated per-group task file, avg@k, the boxed rate and its denominator, the
  AIME merge on parts of unequal size, and the suites of the new task file.

### Changed

- `configs/tasks/math.yaml` and the six workflow task files sample by `concat`,
  so every problem appears once per epoch. `merge_epoch`, the previous setting,
  oversamples the smaller source.
- Generation-time context is the transitive ancestors of a role rather than the
  topological prefix, so the two parallel solvers of the branching workflow no
  longer see each other. The chain workflows are unaffected, because prefix and
  ancestors coincide there. E1 cell meta records `context_scope=ancestors`.
- `openrlhf/trainer/ppo_trainer.py` declares `prefix_scope: "ancestors_only"` in
  its Q-critic view configuration. The declaration has no effect yet: the critic
  actor reads its own module constant, `_Q_PREFIX_SCOPE` in
  `openrlhf/trainer/ray/ppo_critic.py`, which is still `topo_prefix`, so the
  critic's view of a prefix is unchanged and SolverB's critic view still shows
  SolverA. The gap is deliberate and pinned by `tests/test_rebuild_workflows.py`
  so that it stays visible until the two constants move together.
- The forms of the E3a null arm are `empty` and `placeholder`, and `deleted`
  stays an alias of `empty`. In this code base an empty message and a deleted
  paragraph reach the downstream roles as the same prompt, so the second form is
  a fixed placeholder message that keeps the role present.
- Estimator conventions for the rebuild study are fixed in code: the noise law
  uses `mean(d^2)/2` and the per-alternative return variance, a cell with two
  alternatives reports direction agreement, p-values are rendered in three
  tiers, and the summary document has a single writer.
- `swap_space` is no longer passed in the vLLM engine arguments, because vLLM
  0.28 rejects it.
- `MATHPOOL` is an evaluation suite of the six task files the depth study reads
  (`math_a2`, `math_a3`, `math_mt4`, `math_branch`, `math_c5`, `math_c10`) and
  not of `configs/tasks/math.yaml`. The pool is what the depth study measures
  on, and both cell drivers now default to `--split MATHPOOL`; nothing trains on
  it, and the task file a reader of the paper runs should not name a file that
  exists only after the screening pass. `configs/tasks/math_a2.yaml` is new and
  exists for that last reason: the two-agent arm used to read the paper's own
  task file, which has no `MATHPOOL` suite, so the two-agent cells could not be
  measured on the pool at all. It is `math.yaml` with the pool suite appended
  and nothing else changed, including the role file. The full-suite appendix
  comparison is the same sweep at `--split MATH500 --results_root
  <root>/E1_math500all`.
- `configs/tasks/math_screen.yaml` describes its `MATHTEST` suite as the
  canonical MATH test split prepared by the manifest, and no longer as a subset
  of the `qwedsacf/competition_math` mirror, which manifest v2 dropped as the
  contaminated source it was.
- `THIRD_PARTY_NOTICES.md` attributes the MATH artifacts to
  `EleutherAI/hendrycks_math`. It still named `qwedsacf/competition_math`, the
  mirror the manifest no longer uses, in a file that states it summarizes the
  manifest exactly.
- The comments of `configs/tasks/math_eval_probe.yaml` count eight evaluation
  suites and name them, which is what the file has declared since AIME 2025 was
  added.
- `docs/30_data_sources.md` describes the candidate benchmarks as benchmarks the
  start accuracy of a base model is measured on before any of them is
  adopted. The previous wording asserted that the current benchmarks have no
  headroom left, which is one of the things the probe is there to measure.
- The manifest pins the `EleutherAI/hendrycks_math` and `weitianwen/cmath`
  revisions, and OlympiadBench ships `multi_answer_policy: drop` and
  `unit_policy: drop`, so its multi-answer and unit rows are not prepared.
- The probe task declares eight evaluation suites, AIME 2025 among them, and the
  manifest test expects pinned revisions.
- The E3a answer extractor counts an answer only where the downstream output
  states one: a `#### ...` line, a `\boxed{...}`, or a `Final answer: ...` style
  anchor. The repository parser's last resort is the last non-empty line, which
  is a sentence of the working and not an answer. A replay without a stated
  answer now contributes `<NONE>`, which is a symbol of the estimator rather
  than a dropped sample.
- `E1.c10.median_prefix_tokens` is the median number of tokens one replay
  regenerates downstream, not the length of the prefix the decision point
  conditions on. Every E1 cell is measured at the first role in topological
  order, so that prefix is the question and nothing else, the same text in every
  workflow; what the ten-agent chain costs is the downstream text each replay has
  to regenerate. The key keeps its name until the manifest renames it.
- The evaluation suites of `configs/tasks/math.yaml` and of the five workflow
  task files are MATH500, Minerva-Math, AMC23, AIME24 and AIME25; the workflow
  files keep `MATHPOOL` as before. GSM8K-test and CMATH-test left these files:
  their 2,417 problems are evaluated once after training rather than at every
  monitoring evaluation, as suites of
  `configs/tasks/math_final_eval.yaml`. Minerva-Math, AMC23, AIME24
  and AIME25 are prepared by the default preparation run, which is what
  `--prepare_candidate_benchmarks` defaulting to `1` is for.
- `scripts/40_train/paper_train.sh` generates up to 2048 tokens rather than 512,
  passes `--eval_temperature 0.7` so the evaluation samples the way the rollouts
  do, and evaluates every ten percent of the run at four samples per problem
  (`--eval_every_ratio 0.10`, `--eval_n_samples_per_prompt 4`). At 512 tokens
  many solutions of the harder suites are cut off before they state an answer.
  The evaluation reads top-p and top-k off the rollout flags, which are unchanged
  at 0.8 and 20.

### Fixed

- Evaluation suites with different prepared columns are aligned before they are
  concatenated (`c3.integration.task_datasets.concatenate_datasets_aligned`: a
  missing column is filled with None, a column whose type differs across suites
  is cast to string). The trainer used to fall back to the first suite alone when
  `concatenate_datasets` raised, so a task that declared eight suites was
  evaluated on one without an error. There is no fallback any more; a failure
  raises. The training-side mixer goes through the same alignment.
- Hybrid-thinking chat templates (Qwen3-8B) are rendered with
  `enable_thinking=False`; every C3 role speaks in plain action messages. The
  switch is passed only when the template has it, so Qwen3-4B-Instruct-2507
  prompts are unchanged. `C3_ENABLE_THINKING=1` turns thinking back on.
- `prepare_math.py`: the CMATH answer column is `golden` upstream, and the
  prepared CMATH files used to carry an empty answer in every row while passing
  the row-count and sha checks. The write path now refuses a row without an
  input or an answer, the strict pass verifies existing files row by row, a bare
  `\boxed 2` (no braces) is extracted, a row whose solution ends in an empty
  `\boxed{}` is dropped and counted (MATH-train is 7,498 rows), and a re-pinning
  run reports a changed sha instead of failing on it.
- Data manifest v2: `MATH-train` is the canonical train split (the 7,500 problem
  train split, assembled from the seven subject configs of
  `EleutherAI/hendrycks_math`), `CMATH-test` is the real test split, and an
  overlap gate was added. Both artifacts were wrong in 0.1.0 and both errors were
  silent. `MATH-train` was pinned to a mirror whose only split is named `train`
  but holds the MATH train and test sets together, 12,500 rows, so the training
  file contained all 500 MATH500 problems. `CMATH-test` was pinned to a revision
  that has no test split, and the loader fell back to the only data file in the
  repository, so the CMATH evaluation file was a byte-for-byte copy of the CMATH
  training file. The loader now fails instead of substituting a split,
  `CMATH-train` is the validation split minus the problems it shares with the test
  split, and `scripts/10_data/check_overlap.py` fails the preparation when any
  evaluation problem occurs in any training file. See `docs/30_data_sources.md`.
- `MBPP-train` is written minus the problems it shares with `MBPP-test`. Upstream
  MBPP (`full` config, revision `4bb6404`) ships three problems in both splits,
  so the training artifact as shipped failed the overlap gate against
  `MBPP-test` and `MBPP+`. `prepare_code.py` now prepares `MBPP-test` first and
  subtracts its problems from `MBPP-train` by the same normalized problem text
  the gate compares, which leaves 371 rows. The `MBPP+` entry keeps
  `evalplus@0.3.1`.
- Three test files carried a maintainer's local interpreter path in the "run it
  like this" line of their docstring (`tests/test_bucket_guard.py`,
  `tests/test_rebuild_bias_coupling.py`, `tests/test_rebuild_summary.py`). The
  line now reads `python -m pytest tests/<file> -q`. The paths failed
  `scripts/90_audit/scan_paths.py`, so `pre_release.sh` and the release-audit
  job stopped at their first step.
- `c3.analysis.buckets.validate_bucket` has its own context-key collision guard.
  It and `ReplayRunner.build_context_hash` used to observe the same `ctx_hash`
  on one process-global guard with fingerprint strings that differ by
  construction, so the first bucket ever written by `build-buckets` was reported
  as a context-key collision. Both checks still fail fast on a real collision.
- `aggregate_e3a` now looks for the second null-action arm under `placeholder`,
  the directory name the cell driver writes, and falls back to the old name
  `deleted` with one line on stderr. With neither on disk the message names both,
  so the operator is not sent looking for a directory that was renamed.
- The E3a answer extractor is the repository's own math parser
  (`c3.envs.math.parsing.parse_math_answer` followed by
  `c3.envs.math.backends.marft.normalize.normalize_expr`), reachable as
  `--extractor math` and now the default. The previous `\boxed{...}` reader was a
  placeholder that found no answer on about half the downstream outputs of a real
  run; it is kept as `--extractor boxed` for the unit tests, where a
  hand-checkable symbol is what is wanted.
- `aggregate_e1` writes repository-relative `source` paths again. It shapes its
  joined cell paths through `summary.source_path`, the same function the other
  aggregation family uses, so aggregating a tree by absolute path no longer puts
  the operator's own machine path into summary.json.

### Prepared on 2026-09-08 for this same release

A maintenance release focused on one thing: making the repository installable,
runnable and verifiable by someone who is not us, without a GPU. It fixes the
broken quickstart reported in
[issue #1](https://github.com/EIT-EAST-Lab/C3/issues/1). No algorithmic behavior
changed: no numerical logic, defaults, sampling, rewards, credit computation,
config values, prompts or role definitions were touched.

#### Added

- Dependency tiers in `pyproject.toml`: a minimal core, plus `cpu`, `train`,
  `flash`, `test` and `dev` extras, so a laptop user is not asked to install the
  GPU training stack.
- Three lock files under `requirements/`:
  - `cpu.lock.txt`, a CPU-only environment (CPU build of PyTorch, no CUDA
    packages) verified with `pip check`, the full test suite and both fixture
    smoke tests;
  - `gpu.lock.txt`, a current and internally consistent training stack, verified
    on CPU for installation, imports and unit tests;
  - `gpu-paper.lock.txt`, the maintainers' training environment preserved
    verbatim so the published numbers stay reproducible.
- A CPU-verifiable surface: `scripts/30_smoke/smoke.sh` gained
  `--tier auto|cpu|gpu`, which decides whether to import-check the training CLI.
  On a CPU machine the default tier skips that import and the smoke test passes.
- Network mirror knobs, all opt-in and never defaulted to a mirror:
  `HF_ENDPOINT`, `GITHUB_MIRROR_PREFIX`, `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL`.
  They are validated and reported by `scripts/_lib/mirrors.sh` and documented in
  `docs/31_network_mirrors.md`. With `GITHUB_MIRROR_PREFIX` set,
  `prepare_all.sh` seeds the EvalPlus cache through the mirror, so MBPP+
  preparation works on networks that cannot reach `github.com`.
- `scripts/90_audit/scan_prose.py`, a prose gate that rejects em and en dashes
  and any CJK character outside `scripts/90_audit/cjk_allowlist.txt`. The
  allowlist records the functional CMATH answer cues and punctuation sets that
  must stay byte for byte identical.
- `tests/test_release_surface.py`, contract tests for the mistakes that actually
  reached a release: untracked preparation scripts, dangling documentation
  links, unanchored ignore patterns, and workflow YAML that never parsed. It
  also resolves every `c3.*` and `openrlhf.*` import statement statically
  against the files git tracks, so a package that is never committed cannot
  ship again.
- `tests/test_credit_mechanism.py`, a CPU-runnable test of the paper's
  mechanism. It builds a rollout tree by hand on the paper's fanout and checks
  the LOO and full-mean advantages against values derived independently, in 13
  cases. It was verified to fail when the LOO baseline is broken.
- `CHANGELOG.md`, this file.

#### Changed

- `scripts/` and `docs/` are numbered in the order a new user follows them:

  | Before | After |
  |---|---|
  | `scripts/data/` | `scripts/10_data/` |
  | `scripts/models/` | `scripts/20_models/` |
  | `scripts/reproduce/smoke.sh`, `preflight_repro.sh` | `scripts/30_smoke/` |
  | `scripts/reproduce/paper_train.sh` | `scripts/40_train/` |
  | `scripts/reproduce/paper_main_results.sh` | `scripts/50_eval/` |
  | `scripts/reproduce/paper_analysis_figs.sh` | `scripts/60_analysis/` |
  | `scripts/audit/` | `scripts/90_audit/` |
  | `scripts/reproduce/common_env.sh` | `scripts/_lib/common_env.sh` |
  | `docs/GETTING_STARTED.md` | `docs/00_getting_started.md` |
  | `docs/CODE_MAP.md` | `docs/10_code_map.md` |
  | `docs/IMPLEMENTATION_AUDIT.md` | `docs/20_implementation_audit.md` |
  | `docs/IMPLEMENTATION_CHECKLIST.md` | `docs/21_implementation_checklist.md` |
  | `docs/DATA_SOURCES.md` | `docs/30_data_sources.md` |
  | `docs/UPSTREAM.md` | `docs/40_upstream.md` |
  | `docs/CHANGES_FROM_OPENRLHF.md` | `docs/41_changes_from_openrlhf.md` |
  | `docs/RELEASE_POLICY.md` | `docs/50_release_policy.md` |
  | `docs/RELEASE_CHECKLIST.md` | `docs/51_release_checklist.md` |

- Five package-internal renames. The registered algorithm names, CLI flags,
  subcommands and config values are unchanged; only the module paths moved:

  | Before | After | Why |
  |---|---|---|
  | `c3/credit/c3/` | `c3/credit/counterfactual/` | the doubled name `c3.credit.c3` confused readers |
  | `c3/algorithms/c3.py` | `c3/algorithms/group_baseline.py` | the module is the group-baseline fallback, not the paper method |
  | `c3/text_sanitize.py` | `c3/utils/text_sanitize.py` | it was a loose module at the package root |
  | `c3/tools/c3_env_smoke.py` | `c3/tools/env_smoke.py` | inside a package named `c3` the `c3_` prefix is redundant |
  | `c3/analysis/c3_analysis.py` | `c3/analysis/analysis.py` | same reason; `c3.analysis.c3_analysis` read as badly as `c3.credit.c3` |

- Continuous integration is a single workflow, `.github/workflows/ci-cpu.yml`,
  with a `cpu-tier` job that runs the README quickstart end to end and a
  `release-audit` job that runs the pre-release audit.
- The release gate (`scripts/90_audit/release_gate.sh`) now covers the whole CPU
  tier: dependency consistency, tests, both fixture smokes, the plotting path,
  the dataset manifest when prepared data is present, model registry resolution,
  the pre-release audit, and a check that the gate left no artifacts behind.
- `scripts/20_models/download_models.sh` uses the current `huggingface_hub`
  snapshot API. The removed `resume_download` and `local_dir_use_symlinks`
  arguments are gone; resuming and real files are now the library default.
- All remaining Chinese comments, usage text and user-facing messages are in
  English. The functional CJK strings used by the CMATH parsers are unchanged
  and recorded in the audit allowlist.
- The audit scanners scope their generated-directory exclusions to the
  repository root. An unanchored `data` exclusion meant the data preparation
  scripts were never scanned for hard-coded paths.
- The training entry point imports without flash-attn: the two module-level
  imports in `openrlhf/models/ring_attn_utils.py` are guarded. Ring attention,
  the sequence-packing path across ranks, still requires flash-attn and now says
  so at the point of use instead of at import time.

#### Fixed

- The vendored `openrlhf/models` package is in the release. Its six modules
  (`__init__`, `actor`, `loss`, `model`, `ring_attn_utils`, `utils`) were never
  committed, for the same reason the preparation scripts were missing: the
  unanchored `models/` ignore pattern matched `openrlhf/models/` too. On a fresh
  clone the training CLI, the evaluation sweep and
  `scripts/30_smoke/smoke.sh --tier gpu` all failed with
  `ModuleNotFoundError: No module named 'openrlhf.models'`, in every
  environment. The package is restored byte for byte from the release packaging
  snapshot, so no behavior changed. Restoring it exposed a second problem the
  missing package used to hide: `openrlhf/models/ring_attn_utils.py` imported
  `flash_attn` at module level, and no lock file can pin flash-attn because it
  builds from source against a CUDA toolchain. That import is now guarded; see
  the entry under Changed.
- The README quickstart works: `scripts/10_data/prepare_all.sh` and
  `scripts/20_models/download_models.sh` are in the release. They were excluded
  from the previous release by unanchored `.gitignore` patterns, which are now
  anchored to the repository root and covered by a test.
- The repository installs and its tests pass without a GPU. The previous single
  `requirements.txt` failed `pip check`, because it pinned `xformers==0.0.32.post1`
  (which requires `torch==2.8.0`) alongside `torch==2.9.0+cu128`.
- `.github/workflows/pre-release-audit.yml` never ran: its `uses:` and `run:`
  keys were indented at the same level as `- name:`, so the YAML was malformed.
  A test now parses every workflow and checks every step.
- `.gitattributes` normalizes line endings for `.toml`, `.yaml`, `.json`,
  `.jsonl` and `.txt`, so a Windows checkout no longer shows spurious diffs.

#### Deprecated

- `c3.credit.c3`, `c3.algorithms.c3`, `c3.text_sanitize`,
  `c3.tools.c3_env_smoke` and `c3.analysis.c3_analysis` are import shims that
  re-export the public symbols from their new locations and raise a
  `DeprecationWarning` naming the replacement. The last two also keep
  `python -m <old path>` working, so existing scripts and `SMOKE_MOD` or
  `ANALYSIS_MOD` overrides do not break. They will be removed in a future
  release.
- The root `requirements.txt` is removed. Use `requirements/cpu.lock.txt`,
  `requirements/gpu.lock.txt`, or `requirements/gpu-paper.lock.txt`.

## [0.1.0] - 2026-03-07

Initial public release accompanying the arXiv submission. It has no tag; its commit
is `6c3e844`.
