# C3 as a Baseline

This page is for comparing against C3 in another codebase, or for using its credit
without this repository's training stack. The estimator is one file that imports the
standard library only, [c3/estimator.py](../c3/estimator.py): copy it, or check your own
version against the test vectors below.

## In a training loop

With 8 runs per question on a 2-agent team, the paper arranges the runs as a tree: 2
messages of the first role, each continued by 4 messages of the second.

```python
from c3.estimator import standardize, tree_credits

rewards = run_tree(question, branching=(2, 4))  # your rollouts, e.g. [[1, 1, 0, 1], [0, 1, 0, 0]]
reasoner, actor = tree_credits(rewards)         # Equation 4, one list per role
advantages = standardize(reasoner + actor)      # within the question, across the roles
```

Every token of a message then carries the advantage of its message, and the advantage
enters the clipped PPO objective as it is.

## Six conditions

| | Condition | Why |
|---|---|---|
| 1 | The alternatives at a decision point are drawn from the acting role's own policy, at the recorded context. | Unbiasedness is stated for these draws (Proposition 2). A default action or an empty message is a different counterfactual, with the bias of Proposition 1; another model's rewrite is credited for a message the role would not have written. |
| 2 | Every alternative is executed: the run is reset to the recorded prefix and the downstream roles continue it to the terminal reward. | The continuation is what carries the credit. With 8 independent runs credited by their own returns instead, the main setting falls from 82.8 to 71.0 on MATH500 (Table R1). |
| 3 | The baseline of an alternative is the mean return of the others, each weighted by its number of continuations. | An alternative inside its own baseline shrinks the credit of a small group more than that of a large one: 3.76 points on MATH500 on the 2 x 4 tree (Table R7). |
| 4 | The credits are standardized within each question, across roles and decision points, and not divided by the message length. | This is C3 as trained in the paper (Appendix B.2). Standardizing at each decision point instead makes the baseline of condition 3 indistinguishable from the group mean. |
| 5 | Every decision point that is trained has 2 alternatives or more. | With one there is nothing to compare, and the credit is 0. A 1 x 8 tree gives the first role no signal of its own: 77.4 against 82.8 for the 2 x 4 tree (Table R1). |
| 6 | Methods are compared at the same number of runs per question and the same number of messages per optimizer step. | The 2 x 4 tree writes 10 messages per question where 8 independent runs write 16, so equal runs is a comparison at fewer generated messages for C3, and equal messages per step keeps the update size the same. |

In deeper teams a fixed number of runs per question has to be split over more decision
points, and condition 5 fails first. Set the budget per decision point instead, 4
alternatives with 4 continuations in Section 3 of the paper, or ask how many
continuations a target reliability takes:

```python
from c3.estimator import continuations_for, signal_and_noise

signal, noise = signal_and_noise(points)      # returns of a few hundred measured decision points
continuations_for(0.5, signal, noise)         # continuations per alternative
```

`python -m c3.estimator records.jsonl` prints the same reading for a file of measured
decision points: the signal, the noise, the reliability they imply and the reliability
observed, in the terms of Table 1.

## Test vectors

| Input | Expected |
|---|---|
| `credits([[1, 0, 1], [0], [1, 1]])` | `[0, -0.8, 0.5]` |
| `tree_credits([[1, 1, 0, 1], [0, 1, 0, 0]])`, first role | `[0.5, -0.5]` |
| the same, second role | `[1/3, 1/3, -1, 1/3, -1/3, 1, -1/3, -1/3]` |
| `standardize` of these 10 credits together | `[0.889, -0.889, 0.592, 0.592, -1.777, 0.592, -0.592, 1.777, -0.592, -0.592]` |
| `standardize` of 10 equal credits | ten zeros |

The first line tells the continuation-weighted baseline from an unweighted one, which
would give `[1/6, -5/6, 2/3]`. The fourth tells the question scope from the
decision-point scope, which would give the first role `[1, -1]`.

## Describing C3 in a paper

> C3 credits a message by executing its counterfactual: from the recorded prefix it
> samples alternative messages from the acting role's own policy, continues the run from
> each of them to the terminal reward, and subtracts the continuation-weighted mean return
> of the other alternatives.

| It can be read as | What it does |
|---|---|
| leave-one-out ablation: remove an agent or a message and compare | Nothing is removed. Leave-one-out is the baseline over the sampled alternatives, as in RLOO. |
| replacing a turn with a default or an empty action | The alternatives are draws from the role's own policy. Section 4 of the paper measures the bias of the empty-message form. |
| an estimate of how the run would have gone, by a critic or an LLM | The run is continued and its reward observed. The credit has no learned parameters. |
| a group-relative score of whole runs | The alternatives of a decision point share their prefix exactly, and only the message under evaluation differs. |

The BibTeX entry is in the [README](../README.md#citation).
