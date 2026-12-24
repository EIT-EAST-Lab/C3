"""The paper training contract: the training recipes of the paper, by name.

The paper is "The Trace Is the State: Unbiased Credit Assignment for LLM Agent
Teams" (arXiv:2603.06859). Its hyperparameter tables are the authority for
every value in this module: Table 5 (the settings all three methods share),
Table 6 (the settings specific to C3) and the baseline details of Appendix B.2.
A setting the paper does not state is taken from the configuration of the run
the paper reports, and its comment says so.

One recipe per trained table of the paper. The first four are the main setting,
a 512-token generation limit and training seeds 0 to 4; the last two are the
long-generation setting, a 2048-token limit:

    main           Table 2: MAPPO, MAGRPO and C3 on the 2-agent workflow
                   (Reasoner, Actor).
    variants       Table R1: C3 on the 2-agent workflow with the 8 runs of a
                   question arranged or credited differently.
    scale_matched  Table R5: MAPPO on the 2-agent workflow with the advantage
                   scaling of C3, and C3 beside it, 32 problems per iteration
                   where the other three take 128.
    a3             Table 8: MAPPO, MAGRPO and C3 on the 3-agent workflow
                   (Reasoner, Actor, Verifier).
    long           Table 7: MAPPO, MAGRPO and C3 on the 2-agent workflow, one
                   training seed, each model evaluated five times.
    long_seeds     Table R4: MAPPO and C3 of `long` under training seeds 0 to 4.

A recipe names its methods by label. A label is an algorithm of the trainer
(`--marl_algorithm`), alone or followed by an underscore and a variant: `C3` and
`C3_1X8` are both trained by `c3`.

`scripts/40_train/paper_train.sh` renders a recipe into the flags of
`openrlhf.cli.train_ppo_ray`, so a reproduction run is configured by the tables
rather than by whatever the trainer's argparse defaults happen to be in a given
revision. Values that already equal a trainer default are spelled out anyway: a
default is a property of one revision of `openrlhf/cli/train_ppo_ray_tooling.py`,
not a promise to the reader, and it can move without anybody noticing here.

Changing a value here changes what this repository claims the paper did.

The command line of this module is what the training script calls:

    python -m c3.utils.paper_train_contract recipes
    python -m c3.utils.paper_train_contract task    --recipe main
    python -m c3.utils.paper_train_contract seeds   --recipe main
    python -m c3.utils.paper_train_contract methods --recipe main
    python -m c3.utils.paper_train_contract args    --recipe main --method C3
"""

from __future__ import annotations

import argparse
import sys
from types import MappingProxyType
from typing import Mapping, NamedTuple, Optional, Sequence, Tuple

#: Table 5, "Rollout budget B per instance": every method spends 8 terminal runs
#: per training instance. C3 spends them as its fanout tree (Table 6); the two
#: baselines draw 8 independent full-episode rollouts (Appendix B.2).
PAPER_TRAIN_BUDGET_B = 8

#: The recipe `scripts/40_train/paper_train.sh` runs when RECIPE is not set.
PAPER_TRAIN_DEFAULT_RECIPE = "main"


class Setting(NamedTuple):
    """One flag of a recipe: the value that follows it, and where it comes from.

    `value` is None for a store_true flag of the trainer, which takes no value.
    """

    value: Optional[str]
    source: str


class PaperTrainRecipe(NamedTuple):
    """One named training recipe of the paper."""

    name: str
    table: str
    summary: str
    task_yaml: str
    train_seeds: Tuple[int, ...]
    #: Flags every method of the recipe passes, in rendering order.
    shared: Mapping[str, Setting]
    #: Method label -> the flags it passes on top of the shared ones, in rendering
    #: order. The labels are in training order.
    per_method: Mapping[str, Mapping[str, Setting]]

    @property
    def methods(self) -> Tuple[str, ...]:
        return tuple(self.per_method)


def _settings(*items: Tuple[str, Optional[str], str]) -> Mapping[str, Setting]:
    out = {}
    for flag, value, source in items:
        if flag in out:
            raise ValueError("flag listed twice in one block: %s" % flag)
        out[flag] = Setting(value, source)
    return MappingProxyType(out)


# -----------------------------------------------------------------------------
# The settings every recipe shares
# -----------------------------------------------------------------------------

#: Table 5 rows that hold for every run of the paper, in rendering order. The
#: optimizer (AdamW) has no flag: it is what the trainer builds. The base model
#: (Qwen3-4B-Instruct-2507) and the seed are arguments of the run, not of the
#: recipe, and the training script supplies them per run.
_SHARED = (
    # Appendix B.2: both roles share the parameters and one objective.
    ("--policy_sharing_mode", "shared", "Appendix B.2"),
    ("--actor_learning_rate", "1e-6", "Table 5, learning rate (actor)"),
    ("--lr_scheduler", "cosine_with_min_lr", "Table 5, learning rate schedule: cosine"),
    ("--lr_warmup_ratio", "0.03", "Table 5, 3% warmup ratio"),
    ("--train_batch_size", "256", "Table 5, batch size"),
    # The problems of one iteration are --vllm_generate_batch_size below; this flag
    # enters the trainer's step counts (the KL controller, the dynamic batches).
    ("--rollout_batch_size", "128", "run configuration"),
    ("--max_epochs", "1", "Table 5, PPO epochs per batch"),
    ("--eps_clip", "0.2", "Table 5, PPO clip ratio"),
    ("--init_kl_coef", "0.01", "Table 5, KL penalty coefficient (init)"),
    ("--kl_target", "0.1", "Table 5, KL target"),
    ("--kl_estimator", "k3", "Table 5, KL estimator"),
    ("--prompt_max_len", "2560", "Table 5, prompt limit"),
    ("--temperature", "0.7", "Table 5, sampling"),
    ("--top_p", "0.8", "Table 5, sampling"),
    ("--top_k", "20", "Table 5, sampling"),
    ("--l2", "0.0", "Table 5, weight decay"),
    ("--max_norm", "1.0", "Table 5, gradient clipping norm"),
    ("--n_samples_per_prompt", str(PAPER_TRAIN_BUDGET_B), "Table 5, rollout budget B per instance"),
    ("--bf16", None, "Table 5, precision"),
    # The in-training evaluation feeds the monitoring curve only; its decoding is
    # the configuration of the reported runs.
    ("--eval_temperature", "0.7", "run configuration"),
)

#: Table 5, the problems of one iteration in the main setting: 128, and 32 in the
#: runs of Table R5.
_ROLLOUT_128 = (("--vllm_generate_batch_size", "128", "Table 5, rollout batch size (main)"),)
_ROLLOUT_32 = (("--vllm_generate_batch_size", "32", "Table 5, rollout batch size (Table R5)"),)

#: The main setting (Tables 2, 8, R1 and R5), on top of _SHARED and a rollout batch size.
_MAIN = (
    ("--micro_train_batch_size", "64", "Table 5, micro-batch (main)"),
    ("--micro_rollout_batch_size", "32", "Table 5, micro-batch (main)"),
    ("--train_epochs", "5", "Table 5, passes over the training problems (main)"),
    ("--generate_max_len", "512", "Table 5, generation limit (main)"),
    ("--eval_every_ratio", "0.05", "Table 5, evaluation interval (main)"),
    ("--eval_n_samples_per_prompt", "1", "run configuration"),
    ("--use_kl_loss", None, "run configuration: the KL term of Table 5 enters the loss"),
    # Sequence packing with a per-GPU token budget: how the micro-batches of
    # Table 5 are laid out in memory.
    ("--packing_samples", None, "run configuration"),
    ("--use_dynamic_batch", None, "run configuration"),
    ("--train_max_tokens_per_gpu", "32768", "run configuration"),
    ("--rollout_max_tokens_per_gpu", "32768", "run configuration"),
)

#: The long-generation setting (Tables 7 and R4), on top of _SHARED.
_LONG = (
    ("--vllm_generate_batch_size", "32", "Table 5, rollout batch size (long generation)"),
    ("--micro_train_batch_size", "4", "Table 5, micro-batch (long generation)"),
    ("--micro_rollout_batch_size", "8", "Table 5, micro-batch (long generation)"),
    ("--train_epochs", "2", "Table 5, passes over the training problems (long generation)"),
    ("--max_samples", "5000", "Table 5, training problems (long generation)"),
    ("--generate_max_len", "2048", "Table 5, generation limit (long generation)"),
    ("--eval_every_ratio", "0.25", "Table 5, evaluation interval (long generation)"),
    ("--eval_n_samples_per_prompt", "4", "run configuration"),
    # Table 7 reports MAGRPO's model at step 250 beside its final model, so the
    # step-250 checkpoint has to outlive the run. The trainer runs
    # max_steps = floor(5000 / 32) x 2 = 312 global steps here (32 problems per
    # step, the last partial batch dropped), and evaluates every
    # round(0.25 x 312) = 78 steps, each evaluation followed by a checkpoint. A
    # save every 250 steps writes
    # global_step250 and nothing else (500 > 312); after it comes one more
    # checkpoint, at the evaluation of step 312, and none at the end of training
    # because 312 is a multiple of 78. The trainer deletes the oldest checkpoint
    # once max_ckpt_num of them are on disk, so 3 keeps global_step250 to the end
    # of the run with one checkpoint to spare.
    ("--save_steps", "250", "Table 7, the step-250 model"),
    ("--max_ckpt_num", "3", "Table 7, the step-250 model"),
)

# -----------------------------------------------------------------------------
# The settings of one method
# -----------------------------------------------------------------------------

#: Table 6, the C3 credit: returns only, no critic. The credit is standardized
#: within each question, across roles, as MAGRPO's advantages are (Appendix B.2).
_C3 = (
    ("--marl_algorithm", "c3", "Appendix B.2"),
    ("--c3_credit_variant", "reward_only", "Table 6, credit"),
    ("--c3_adv_norm_scope", "question", "Appendix B.2, standardized within each question"),
)
#: Table 6: the baseline of an alternative is the mean return of the others.
_C3_LEAVE_ONE_OUT = (("--c3_baseline_mode", "loo", "Table 6, baseline"),)
#: Table R1: the return of an alternative enters its own baseline.
_C3_GROUP_MEAN = (("--c3_baseline_mode", "full_mean", "Table R1, group-mean baseline"),)

#: Table 6: one Reasoner group of n = 2 alternatives, each continued by an Actor
#: group of 4, so 2 x 4 = 8 = B terminal runs per instance.
_C3_TREE_2X4 = (("--c3_fanout", "2,4", "Table 6, branching per role (2 x 4 = B)"),)
#: Table R1, the other arrangements of the 8 runs. On the 1 x 8 tree the message
#: of the Reasoner has no alternative to be compared with, and its credit is 0.
#: 8 x 1 is 8 independent runs: nothing is continued from a shared prefix, and each
#: role has one group of 8 messages per question.
_C3_TREE_1X8 = (("--c3_fanout", "1,8", "Table R1, 1 x 8 tree"),)
_C3_TREE_4X2 = (("--c3_fanout", "4,2", "Table R1, 4 x 2 tree"),)
_C3_TREE_8X1 = (("--c3_fanout", "8,1", "Table R1, 8 independent runs"),)
#: The 3-agent workflow adds the Verifier, and the budget stays B = 8; the
#: per-role split is the configuration of the reported run.
_C3_TREE_2X2X2 = (("--c3_fanout", "2,2,2", "run configuration (2 x 2 x 2 = B)"),)

#: Appendix B.2 and Table 5: the centralized critic of MAPPO.
_MAPPO = (
    ("--marl_algorithm", "mappo", "Appendix B.2"),
    ("--critic_pretrain", "jhu-clsp/mmBERT-base", "Appendix B.2, mmBERT-base, a separate model"),
    ("--critic_learning_rate", "5e-5", "Table 5, learning rate (critic, MAPPO only)"),
    ("--mappo_state_max_len", "2560", "Appendix B.2"),
    ("--critic_warmup_steps", "64", "Appendix B.2, critic warmup of 64 steps"),
)
#: Appendix B.2: the advantage scaling of MAPPO.
_MAPPO_SCALING = (
    ("--mappo_normalize_scope", "global", "Appendix B.2, standardized over the batch"),
    ("--mappo_token_normalize", None, "Appendix B.2, divided by the token count of the message"),
)
#: Table R5: the advantage scaling of C3, for MAPPO.
_MAPPO_C3_SCALING = (
    ("--mappo_normalize_scope", "group", "Table R5, standardized within each question"),
    ("--mappo_no_token_normalize", None, "Table R5, not divided by the message length"),
)

#: Appendix B.2: the group-relative advantage of MAGRPO, assigned to every token
#: of a message with no division by the message length.
_MAGRPO = (
    ("--marl_algorithm", "magrpo", "Appendix B.2"),
    ("--magrpo_baseline", "group_mean", "Appendix B.2"),
    ("--magrpo_adv_unit", "joint_action", "Appendix B.2"),
)

#: Per-method settings of the main setting that the paper does not state.
_MAPPO_MAIN = (("--critic_train_steps_per_iter", "1", "run configuration"),)
#: The C3 advantage is computed by the multi-agent path of the experience maker,
#: which does not read this flag; with reward_only no critic is built either way.
_C3_MAIN = (("--advantage_estimator", "reinforce", "run configuration"),)

#: Per-method settings of the long-generation setting that the paper does not state.
#: The log-probability chunk is a memory setting: it splits one forward pass into
#: row chunks and returns the same numbers, which is what lets the 2048-token
#: groups of the two baselines fit on an 80 GB card.
_MAPPO_LONG = (
    ("--critic_train_steps_per_iter", "8", "run configuration"),
    ("--logprob_micro_batch_size", "4", "run configuration, memory only"),
)
_MAGRPO_LONG = (("--logprob_micro_batch_size", "4", "run configuration, memory only"),)


def _recipe(
    name: str,
    table: str,
    summary: str,
    task_yaml: str,
    train_seeds: Sequence[int],
    shared: Sequence[Tuple[str, Optional[str], str]],
    per_method: Mapping[str, Sequence[Tuple[str, Optional[str], str]]],
) -> PaperTrainRecipe:
    shared_map = _settings(*shared)
    methods = {}
    for method, settings in per_method.items():
        block = _settings(*settings)
        clash = sorted(set(block) & set(shared_map))
        if clash:
            raise ValueError("recipe %s: %s sets shared flag(s) again: %s" % (name, method, clash))
        methods[method] = block
    return PaperTrainRecipe(
        name=name,
        table=table,
        summary=summary,
        task_yaml=task_yaml,
        train_seeds=tuple(int(s) for s in train_seeds),
        shared=shared_map,
        per_method=MappingProxyType(methods),
    )


PAPER_TRAIN_RECIPES: Mapping[str, PaperTrainRecipe] = MappingProxyType(
    {
        "main": _recipe(
            "main",
            "Table 2",
            "the main setting on the 2-agent workflow, 512-token generation limit",
            "configs/tasks/math_5seed.yaml",
            (0, 1, 2, 3, 4),
            _SHARED + _ROLLOUT_128 + _MAIN,
            {
                "MAPPO": _MAPPO + _MAPPO_SCALING + _MAPPO_MAIN,
                "MAGRPO": _MAGRPO,
                "C3": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_2X4 + _C3_MAIN,
            },
        ),
        "variants": _recipe(
            "variants",
            "Table R1",
            "C3 in the main setting on the 2-agent workflow, with the 8 runs of a question "
            "arranged or credited differently",
            "configs/tasks/math_5seed.yaml",
            (0, 1, 2, 3, 4),
            _SHARED + _ROLLOUT_128 + _MAIN,
            {
                "C3_1X8": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_1X8 + _C3_MAIN,
                "C3_4X2": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_4X2 + _C3_MAIN,
                "C3_GRPMEAN": _C3 + _C3_GROUP_MEAN + _C3_TREE_2X4 + _C3_MAIN,
                "C3_8X1": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_8X1 + _C3_MAIN,
            },
        ),
        "scale_matched": _recipe(
            "scale_matched",
            "Table R5",
            "the main setting on the 2-agent workflow, MAPPO with the advantage scaling of C3 "
            "against C3, 32 problems per iteration",
            "configs/tasks/math_5seed.yaml",
            (0, 1, 2, 3, 4),
            _SHARED + _ROLLOUT_32 + _MAIN,
            {
                "MAPPO_C3SCALE": _MAPPO + _MAPPO_C3_SCALING + _MAPPO_MAIN,
                "C3": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_2X4 + _C3_MAIN,
            },
        ),
        "a3": _recipe(
            "a3",
            "Table 8",
            "the main setting on the 3-agent workflow",
            "configs/tasks/math_5seed_a3.yaml",
            (0, 1, 2, 3, 4),
            _SHARED + _ROLLOUT_128 + _MAIN,
            {
                "MAPPO": _MAPPO + _MAPPO_SCALING + _MAPPO_MAIN,
                "MAGRPO": _MAGRPO,
                "C3": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_2X2X2 + _C3_MAIN,
            },
        ),
        "long": _recipe(
            "long",
            "Table 7",
            "the long-generation setting on the 2-agent workflow, 2048-token generation limit, "
            "one trained model per method evaluated five times",
            "configs/tasks/math.yaml",
            (0,),
            _SHARED + _LONG,
            {
                "MAPPO": _MAPPO + _MAPPO_SCALING + _MAPPO_LONG,
                "MAGRPO": _MAGRPO + _MAGRPO_LONG,
                "C3": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_2X4,
            },
        ),
        "long_seeds": _recipe(
            "long_seeds",
            "Table R4",
            "the long-generation setting on the 2-agent workflow, MAPPO and C3 under 5 training "
            "seeds, each model evaluated five times",
            "configs/tasks/math.yaml",
            (0, 1, 2, 3, 4),
            _SHARED + _LONG,
            {
                "MAPPO": _MAPPO + _MAPPO_SCALING + _MAPPO_LONG,
                "C3": _C3 + _C3_LEAVE_ONE_OUT + _C3_TREE_2X4,
            },
        ),
    }
)


# -----------------------------------------------------------------------------
# Lookups
# -----------------------------------------------------------------------------


def get_paper_train_recipe(name: Optional[str] = None) -> PaperTrainRecipe:
    key = str(name or PAPER_TRAIN_DEFAULT_RECIPE).strip().lower()
    try:
        return PAPER_TRAIN_RECIPES[key]
    except KeyError as exc:
        supported = ", ".join(PAPER_TRAIN_RECIPES)
        raise KeyError(f"Unknown paper training recipe {name!r}. Expected one of: {supported}") from exc


def paper_train_settings(recipe: Optional[str], method: str) -> Mapping[str, Setting]:
    """Every flag one (recipe, method) run passes: the shared block, then the method's."""
    r = get_paper_train_recipe(recipe)
    key = str(method or "").strip().upper()
    if key not in r.per_method:
        supported = ", ".join(r.methods)
        raise KeyError(f"The recipe {r.name} does not train {method!r}. Expected one of: {supported}")
    merged = dict(r.shared)
    merged.update(r.per_method[key])
    return MappingProxyType(merged)


def render_paper_train_args(recipe: Optional[str] = None, method: str = "C3") -> str:
    """Render one (recipe, method) run as one command line argument string.

    The order is stable: the shared flags in declaration order, then the
    method's. A store_true flag stands alone; every other flag is followed by its
    value. Every token is free of whitespace, so the caller may split the string
    on whitespace.
    """
    parts = []
    for flag, setting in paper_train_settings(recipe, method).items():
        parts.append(flag)
        if setting.value is not None:
            parts.append(setting.value)
    for token in parts:
        if not token or any(ch.isspace() for ch in token):
            raise ValueError(f"recipe token is empty or holds whitespace: {token!r}")
    return " ".join(parts)


# -----------------------------------------------------------------------------
# Command line, for scripts/40_train/paper_train.sh
# -----------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m c3.utils.paper_train_contract",
        description="Print one piece of a paper training recipe.",
    )
    ap.add_argument("what", choices=("recipes", "task", "seeds", "methods", "args"))
    ap.add_argument("--recipe", default=PAPER_TRAIN_DEFAULT_RECIPE)
    ap.add_argument("--method", default="")
    args = ap.parse_args(argv)

    try:
        if args.what == "recipes":
            print(" ".join(PAPER_TRAIN_RECIPES))
            return 0
        recipe = get_paper_train_recipe(args.recipe)
        if args.what == "task":
            print(recipe.task_yaml)
        elif args.what == "seeds":
            print(" ".join(str(s) for s in recipe.train_seeds))
        elif args.what == "methods":
            print(" ".join(recipe.methods))
        else:
            print(render_paper_train_args(recipe.name, args.method))
    except KeyError as exc:
        print(f"ERROR: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
