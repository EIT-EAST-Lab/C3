# Evaluation Protocol

How a trained model is measured: which benchmarks, with what decoding, how many
samples per problem, and what the evaluation record holds. Every number below is
derived, not chosen by taste, and the derivation is in this document.

Sections 1 to 6 are the protocol of the long-generation setting, Tables 7 and R4
of the paper. The models of the main setting (Tables 2, 8, 10, R1, R2, R5 and R7)
are evaluated more simply, greedily under a 512-token generation limit; section 7
says how.

Two evaluations exist and they are not the same thing:

| | During training | After training |
|---|---|---|
| Task file | [configs/tasks/math.yaml](../configs/tasks/math.yaml) | [configs/tasks/math_final_eval.yaml](../configs/tasks/math_final_eval.yaml) |
| When | every 25 percent of the run | after training, on the finished model |
| Suites | the five files of the four suites of Table 7 | those five plus the two saturation controls |
| Samples per problem | four, for every suite | per suite, see below |
| What it is for | the monitoring curve | the numbers of Tables 7 and R4 |
| Driver | [scripts/40_train/paper_train.sh](../scripts/40_train/paper_train.sh) | [scripts/70_rebuild/final_eval.py](../scripts/70_rebuild/final_eval.py) |

## 1. Benchmarks

Table 7 reports four suites:

| Suite | Problems | File |
|---|---|---|
| MATH500 | 500 | `data/MATH500/test.jsonl` |
| Minerva-Math | 272 | `data/MINERVA_MATH/test.jsonl` |
| AMC23 | 40 | `data/AMC23/test.jsonl` |
| AIME | 60 | `data/AIME24/test.jsonl` and `data/AIME25/test.jsonl` |

AIME is two files and one suite: AIME 2024 and AIME 2025 are 30 problems each,
and 30 problems cannot separate anything. They are merged problem by problem, so
the AIME accuracy is the mean over 60 problem scores, which is not the mean of
the two file accuracies unless the two files have equally many problems. The
merge happens in the evaluation record, not in the data, so both files stay
visible and either can still be read on its own.

No significance test is run in the long-generation setting. The paired tests of
the paper are over the training seeds of the main setting; see section 7.

GSM8K-test (1,319 problems) and CMATH-test (1,098) are saturation controls in
this run: Table 7 reports them beside the four suites, read the same way. A
benchmark a model already solves can only show that nothing broke.

OlympiadBench is not evaluated: in the start-accuracy probe most answers of the
base model never reached a boxed expression, so its accuracy would measure
formatting rather than mathematics.

## 2. Decoding

Temperature 0.7, top-p 0.8, top-k 20. This is the setting Qwen3 documents for
its own non-thinking mode, and it is the setting the training rollouts already
use, so the evaluation samples from the same distribution training optimized.

Generation cap 2048 tokens, in training and in evaluation alike, so that
Minerva-Math, AMC23 and AIME are read with room for a full solution.

Every suite is read this way, the two saturation controls included: one
estimator, one decoding, across the whole protocol.

## 3. Samples per problem: where k comes from

The estimator is avg@k. A problem is sampled k times, its score is the mean of
those k rewards, and the accuracy of a suite is the mean of its problem scores.

The sampling standard error of one evaluation is about

    sqrt( mean p (1 - p) / (N k) )

with N the problems of the suite and p its accuracy. We choose k so that this
error is at most 1.7 percentage points on every suite, and 0.7 on MATH500. The
start accuracy p of the base model comes from a probe on at most 100 problems of
each suite:

| Suite | N | p at the start | k = 1 | k = 4 | k = 16 | Chosen k |
|---|---|---|---|---|---|---|
| AIME | 60 | 0.30 | +/- 5.9 | | +/- 1.5 | 16 |
| AMC23 | 40 | 0.75 | +/- 6.9 | | +/- 1.7 | 16 |
| MATH500 | 500 | 0.89 | | +/- 0.7 | | 4 |
| Minerva-Math | 272 | 0.64 | | +/- 1.5 | | 4 |

So k is 16 for AIME and AMC23, and 4 for MATH500 and Minerva-Math. The two
saturation controls take k = 4 as well: nothing is tested on them, but reading
them with the same estimator as everything else costs one setting rather than
two, and a control read greedily could not be compared with a suite read at
avg@4.

The generation count of one model follows from the table: 4,688 for the four
suites of Table 7 (2,000 plus 1,088 plus 640 plus 960), and 9,668 more for the
two controls at k = 4 (5,276 plus 4,392), so about 14,400 in all.

Every model is evaluated five times, under evaluation seeds 0 to 4. Table 7 has
one model per method and reports the mean and standard deviation over those five
evaluations. Table R4 has five training seeds of MAPPO and of C3: the five
evaluations of a model are averaged first, and the mean and standard deviation are
over the training seeds.

## 4. One run has one k, so the suites are grouped

The trainer evaluates the whole concatenated evaluation set with a single
`--eval_n_samples_per_prompt`, and reshapes the rewards to (problems, k) with
that one k. Two suites at different k therefore cannot ride in one run.

[scripts/70_rebuild/final_eval.py](../scripts/70_rebuild/final_eval.py) groups
the suites by k, writes one generated task file per group that carries only that
group's suites and is otherwise
[configs/tasks/math_final_eval.yaml](../configs/tasks/math_final_eval.yaml)
unchanged, and runs one evaluation per group with the command the
start-accuracy probe uses, `bash scripts/50_eval/paper_main_results.sh one`.
With the shipped sample counts that is two runs:

    k = 4   MATH500, Minerva-Math, GSM8K-test, CMATH-test
    k = 16  AMC23, AIME24, AIME25

A group at k = 1 is decoded greedily, which is how the main setting is read
(section 7).

```bash
# Print the two commands and stop. Needs neither a GPU nor a model.
python scripts/70_rebuild/final_eval.py --policy /models/Qwen3-4B-Instruct-2507 --dry-run

# Evaluate one finished training run and write its record.
python scripts/70_rebuild/final_eval.py \
    --policy ckpt/_runs/paper_long_C3_math_seed0/final_hf \
    --run_id paper_long_C3_math_seed0 \
    --out /abs/path/final_eval_record.json
```

The generated task files are written under the run root, in `_task_groups/`, and
are rewritten on every run: they are an artifact of the driver, not
configuration to edit. One thing in them is not a copy: `mas.roles_path` is
pinned to an absolute path, because the loader resolves a relative roles path
against the directory of the task file it is reading and the generated file does
not sit beside the task it came from.

`FINAL_EVAL_EXTRA_ARGS` is appended to the trainer flags of every group, which
is where machine details go (the attention backend where flash-attn is not
installed, the GPU counts of a one GPU host).

## 5. What the evaluation record holds

One JSON file per evaluated model, schema `c3.final_eval.record/1`, with one
entry per reported suite and the merged `AIME` entry beside its two parts. Per
suite:

| Field | What it is |
|---|---|
| `accuracy` | avg@k: the mean over problems of the mean of their k rewards |
| `k` | samples per problem of this suite |
| `n_questions`, `n_questions_in_file` | problems the run covered, and problems the suite's file holds |
| `n_exact_match` | draws scored by exact match because the scorer could not read the answer (section 8) |
| `boxed_rate` | see below |
| `wilson95` | 95 percent Wilson interval over the draws |
| `per_question` | the k rewards of every problem, in dump order |

`boxed_rate` is the share of scored generations whose answer was extracted from
a boxed expression: the evaluation dump carries the reward detail of the
answering role as `reward_info_json`, and this is the share whose
`per_role[0].pred_method` is `boxed`. The denominator is the generations that
carried a reward detail at all, so a generation whose detail is missing or
unparsable is missing data rather than a generation that failed to box. The rate
is a probe for truncation and formatting: a suite whose accuracy falls while its
boxed rate falls with it is losing to the generation cap, not to the problems.

`wilson95` is binomial over problem times sample draws. The samples of one
problem are correlated, so it is narrower than a cluster-aware interval whenever
k is larger than one, and the record says so in `wilson95_basis`. It is a
per-suite sanity band; the paired tests of the paper are over the training seeds
of the main setting.

The record also carries, per suite, the pass1 the trainer itself logged. `ok` is
false, and `problems` says why, when that number and the accuracy computed here
differ, when a suite is missing or covers fewer problems than its file, or when a
draw carries no reward.

## 6. Provenance

The suites, the decoding, the sample counts and the noise arithmetic of section
3 are the ones [scripts/70_rebuild/final_eval.py](../scripts/70_rebuild/final_eval.py)
implements. The start accuracies in the table are the measurements of the
start-accuracy probe,
[scripts/70_rebuild/eval_probe.py](../scripts/70_rebuild/eval_probe.py), on the
base model before training. Every file named here is prepared by the default run,
and its provenance is in [30_data_sources.md](30_data_sources.md).

## 7. The main setting (Tables 2, 8, 10, R1, R2, R5 and R7)

The main setting trains each method under training seeds 0 to 4, on the 2-agent
workflow (Table 2, with the variants of C3 in Table R1 and MAPPO with C3's
advantage scaling in Table R5) and on the 3-agent workflow (Table 8). Each trained
model is evaluated once, greedily (k = 1), under a 512-token generation limit, the
limit it was trained under, on four suites: MATH500, AIME 2025, CMATH-test and
GSM8K-test. The average the tables print is the mean of MATH500, CMATH and
GSM8K; AIME 2025 (30 problems) is reported beside it.

[c3/analysis/rebuild/aggregate_5seed.py](../c3/analysis/rebuild/aggregate_5seed.py)
reads the records. The training seed is the unit of replication: a cell of Tables 2
and 8 is the mean and standard deviation over the training seeds, and Table R1 gives
the mean with the lowest and the highest seed. The other tables are differences
between two methods, paired by training seed, with the 95 percent t interval and a
two-sided paired t test, corrected by Holm's procedure within the table:

- Table 10: C3 minus the baseline with the higher MATH500 mean, over the four suites.
- Table R2: nine comparisons on MATH500, C3 minus every other row of Table R1, and
  every variant that continues from the prefix minus MAGRPO.
- Table R5: C3 minus MAPPO with C3's advantage scaling, over the four suites, with
  the average outside the family. A MAPPO model that diverged in training solves no
  problem, and its training seed is left out.
- Table R7: three comparisons on MATH500, reported with their intervals and no test.

The commands are in [scripts/70_rebuild/README.md](../scripts/70_rebuild/README.md).

The evaluation that runs during training is a different thing: every 5 percent
of the run in the main setting and every 25 percent in the long-generation
setting, and it feeds the monitoring curve only.

## 8. How an answer is scored

The math evaluations and the training reward share one scorer, the `marft`
backend of [c3/envs/math/reward.py](../c3/envs/math/reward.py), which reads the
last message of the team. The message is first cleaned as
[20_implementation_audit.md](20_implementation_audit.md) describes. Its answer is
the text after the last line that starts with `####`; without such a line, the
content of the last `\boxed{}`; then the text after a phrase such as
`The answer is:`; then the last line.

The answer is correct when one of these accepts it against the reference:

1. The checker of MARFT
   ([verify_utils.py](../c3/envs/math/backends/marft/verify_utils.py)): the two
   agree once LaTeX, units and thousands separators are normalized, element by
   element for a tuple. Numbers have a tolerance: a decimal is rounded before it
   is compared with an integer reference, and any other value counts within 4
   percent of the reference.
2. math-verify, on the whole message.
3. SymPy, when the difference of the two expressions simplifies to zero.

When SymPy cannot read the answer, an exact match decides. Every method and every
suite is scored by the same rules.
