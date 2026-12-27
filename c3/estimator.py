# c3/estimator.py
"""C3 in one file: what a message was worth, measured by running the rest of the team.

This is the estimator of the paper (arXiv:2603.06859) without the training stack
around it. It imports the standard library only and nothing else from this
package, so the file can be copied into another codebase as it is.

At a decision point one role reads a context and writes one message. C3

1. draws n alternative messages from that role's own policy, at that same context,
2. for each of them resets the run to the recorded prefix, puts the alternative in
   place of the recorded message, and lets the downstream roles finish, c times,
3. credits an alternative with its mean reward minus the mean reward of the other
   alternatives, each weighted by its number of continuations (Equation 4).

    point = measure(
        sample=lambda: planner(context),                 # one draw from the role's policy
        play_out=lambda message: team(prefix, message),  # the rest of the run, to its reward
        alternatives=4, continuations=2)
    point.credits

What the words mean here, because they are easy to read another way:

- "Leave-one-out" names the baseline, the mean over the other alternatives. No
  agent and no message is removed from the run.
- An alternative is a draw from the acting role's own policy, not a default, an
  empty message or a rewrite by another model.
- The continuation is run, not predicted: no critic, judge or model of the
  trajectory says how it would have ended.

To train on the credits, standardize them within each question across all roles
(`standardize`), as the paper does, and give every token of a message the value of
its message, undivided by the message length (Appendix B.2).

From the command line, the reliability of any set of measured decision points, in
the terms of Table 1:

    python -m c3.estimator records.jsonl

One JSON object per line, `{"returns": [[1, 0], [0, 0], ...]}` with one inner list
per alternative, or a record of this repository's drivers (`buckets.jsonl`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "credits",
    "tree_credits",
    "standardize",
    "DecisionPoint",
    "measure",
    "signal_and_noise",
    "reliability",
    "continuations_for",
    "rank_agreement",
    "split_half",
]

#: One decision point: for each alternative, the rewards its continuations ended with.
Returns = Sequence[Sequence[float]]


# -----------------------------------------------------------------------------
# the estimator
# -----------------------------------------------------------------------------


def credits(returns: Returns) -> List[float]:
    """The credit of every alternative at one decision point (Equation 4).

    `returns[j]` holds the terminal rewards of the continuations of alternative j.
    The counts may differ: the baseline of an alternative is the mean over all
    continuations of the others, which weights each of them by its own count.

    >>> credits([[1, 1], [0, 1], [0, 0]])
    [0.75, 0.0, -0.75]
    """
    if len(returns) < 2:
        raise ValueError("a decision point needs at least 2 alternatives, got %d" % len(returns))
    sums = [math.fsum(r) for r in returns]
    counts = [len(r) for r in returns]
    if min(counts) < 1:
        raise ValueError("every alternative needs at least 1 continuation")
    total, runs = math.fsum(sums), sum(counts)
    return [s / c - (total - s) / (runs - c) for s, c in zip(sums, counts)]


def tree_credits(tree: Sequence[Any]) -> List[List[float]]:
    """Credits on a tree of runs that the roles of a chain share (Section 5).

    A level of nesting is one role's alternatives and a number is the reward of
    one run. The paper trains a 2-agent team on 8 runs per question arranged as 2
    Reasoner messages with 4 Actor messages under each; the 4 runs under a
    Reasoner message are its continuations.

    >>> reasoner, actor = tree_credits([[1, 1, 0, 1], [0, 1, 0, 0]])
    >>> reasoner
    [0.5, -0.5]
    >>> [round(a, 2) for a in actor]
    [0.33, 0.33, -1.0, 0.33, -0.33, 1.0, -0.33, -0.33]

    One list per role, its messages in the order they have in the tree. A role
    with a single alternative at some decision point has nothing to be compared
    with there, and that message gets credit 0.
    """
    levels: List[List[float]] = []
    groups = [tree]
    while groups:
        level: List[float] = []
        for group in groups:
            level.extend(credits([_leaves(child) for child in group]) if len(group) > 1 else [0.0] * len(group))
        levels.append(level)
        groups = [child for group in groups for child in group if not isinstance(child, (int, float))]
    return levels


def _leaves(node: Any) -> List[float]:
    if isinstance(node, (int, float)):
        return [float(node)]
    return [leaf for child in node for leaf in _leaves(child)]


def standardize(values: Sequence[float], eps: float = 1e-8) -> List[float]:
    """Standardize the credits of one question (Appendix B.2).

    Pass every message of the question at once, all roles and all decision points
    together: the group is the question, not the decision point. A set of equal
    credits becomes zeros.

    >>> reasoner, actor = tree_credits([[1, 1, 0, 1], [0, 1, 0, 0]])
    >>> advantages = standardize(reasoner + actor)
    >>> [round(a, 2) for a in advantages[:2]]
    [0.89, -0.89]
    """
    n = len(values)
    if n == 0:
        return []
    mean = math.fsum(values) / n
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / n + eps)
    return [(v - mean) / std for v in values]


@dataclass(frozen=True)
class DecisionPoint:
    """What `measure` returns: the alternatives and the rewards they ended with."""

    messages: List[Any]
    returns: List[List[float]]

    @property
    def values(self) -> List[float]:
        """The mean reward of every alternative (Equation 3)."""
        return [math.fsum(r) / len(r) for r in self.returns]

    @property
    def credits(self) -> List[float]:
        """The credit of every alternative (Equation 4)."""
        return credits(self.returns)


def measure(
    sample: Callable[[], Any],
    play_out: Callable[[Any], float],
    *,
    alternatives: int = 4,
    continuations: int = 4,
    mapper: Callable[..., Iterable[Any]] = map,
) -> DecisionPoint:
    """Measure one decision point of any workflow whose trace can be replayed.

    `sample()` returns one message drawn from the acting role's own policy at the
    recorded context. `play_out(message)` resets the run to the recorded prefix,
    injects the message in place of the recorded one, runs the downstream roles
    under the policy that produced the run, and returns the terminal reward.

    The credit is unbiased when the prefix restores everything the rest of the run
    depends on, tool results and memory included, or redraws it (Section 2.3).

    The calls are independent, so any order-preserving `map` can carry them:

        with ThreadPoolExecutor(32) as pool:
            point = measure(sample, play_out, mapper=pool.map)
    """
    if alternatives < 2 or continuations < 1:
        raise ValueError("measure needs at least 2 alternatives and 1 continuation")
    messages = list(mapper(lambda _: sample(), range(alternatives)))
    jobs = [message for message in messages for _ in range(continuations)]
    rewards = [float(r) for r in mapper(play_out, jobs)]
    returns = [rewards[i:i + continuations] for i in range(0, len(rewards), continuations)]
    return DecisionPoint(messages=messages, returns=returns)


# -----------------------------------------------------------------------------
# how far to trust a measurement, and what a target reliability costs
# -----------------------------------------------------------------------------


def signal_and_noise(points: Iterable[Returns]) -> Tuple[float, float]:
    """(S, sigma2) of a set of decision points, each with 2 continuations or more.

    S is the variance of the alternatives' true values at a decision point: what
    there is to rank. sigma2 is the variance of the reward given the alternative:
    the noise of one continuation. Both are averages over the decision points
    (Section 3, Appendix A.5). S can come out slightly negative when the
    alternatives hardly differ.
    """
    signal = noise = 0.0
    n = 0
    for returns in points:
        rows = [r for r in returns if len(r) >= 2]
        if len(rows) < 2:
            continue
        spreads = [_variance(r) for r in rows]
        signal += _variance([math.fsum(r) / len(r) for r in rows])
        signal -= math.fsum(s / len(r) for s, r in zip(spreads, rows)) / len(rows)
        noise += math.fsum(spreads) / len(rows)
        n += 1
    if n == 0:
        raise ValueError("no decision point with 2 alternatives of 2 continuations each")
    return signal / n, noise / n


def _variance(values: Sequence[float]) -> float:
    mean = math.fsum(values) / len(values)
    return math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)


def reliability(signal: float, noise: float, continuations: float) -> float:
    """S / (S + sigma2 / c): how well two independent measurements of the same
    alternatives, at c continuations each, are expected to agree (Section 3)."""
    return signal / (signal + noise / continuations)


def continuations_for(target: float, signal: float, noise: float) -> float:
    """The continuations per alternative a target reliability needs (Section 3).

    c = r / (1 - r) * sigma2 / S, rounded up; infinite when the alternatives do
    not differ. The opening decision point of the paper's 10-agent chain has
    sigma2 / S = 60.4, so a reliability of 0.5 takes 61 continuations:

    >>> continuations_for(0.5, signal=1.0, noise=60.4)
    61
    """
    if not 0.0 < target < 1.0:
        raise ValueError("the target reliability lies between 0 and 1, got %r" % target)
    if signal <= 0.0:
        return math.inf
    return math.ceil(round(target / (1.0 - target) * noise / signal, 9))


def rank_agreement(scores: Sequence[float], reference: Sequence[float]) -> Optional[float]:
    """Spearman correlation of two scorings of the same alternatives, ties averaged.

    The third criterion of the paper (Section 4): any credit signal, a critic, a
    judge or C3 itself, against an independent measurement of the same decision
    point. None when either side gives every alternative the same value.

    >>> rank_agreement([0.1, 0.4, 0.2], [0.0, 1.0, 0.5])
    1.0
    """
    if len(scores) != len(reference):
        raise ValueError("the two scorings have %d and %d alternatives" % (len(scores), len(reference)))
    a, b = _ranks(scores), _ranks(reference)
    middle = (len(a) + 1) / 2.0
    aa = math.fsum((x - middle) ** 2 for x in a)
    bb = math.fsum((y - middle) ** 2 for y in b)
    if aa == 0.0 or bb == 0.0:
        return None
    return math.fsum((x - middle) * (y - middle) for x, y in zip(a, b)) / math.sqrt(aa * bb)


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        for k in range(start, stop + 1):
            ranks[order[k]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    return ranks


def split_half(points: Iterable[Returns]) -> Tuple[Optional[float], int]:
    """(reliability, decision points): the Observed column of Table 1.

    At every decision point the even-numbered and the odd-numbered continuations
    rank the alternatives separately; the value is the mean rank agreement of the
    two, over the decision points where both halves order the alternatives.
    """
    values = []
    for returns in points:
        shared = min((len(r) for r in returns), default=0)
        if shared < 2:
            continue
        rows = [r[:shared] for r in returns]
        even = [math.fsum(r[0::2]) / len(r[0::2]) for r in rows]
        odd = [math.fsum(r[1::2]) / len(r[1::2]) for r in rows]
        value = rank_agreement(even, odd)
        if value is not None:
            values.append(value)
    return (math.fsum(values) / len(values) if values else None), len(values)


# -----------------------------------------------------------------------------
# command line
# -----------------------------------------------------------------------------


def _read(path: str) -> List[Returns]:
    points: List[Returns] = []
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                points.append(row["returns"] if "returns" in row else [c["returns"] for c in row["candidates"]])
    return points


def _spread(values: Iterable[int]) -> str:
    values = list(values)
    return "%d" % values[0] if min(values) == max(values) else "%d to %d" % (min(values), max(values))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Reliability of measured decision points, in the terms of Table 1.")
    ap.add_argument("records", help="a .jsonl or .jsonl.gz file, one decision point per line")
    points = _read(ap.parse_args(argv).records)
    signal, noise = signal_and_noise(points)
    observed, used = split_half(points)
    shared = min(len(r) for returns in points for r in returns)
    rows = [
        ("decision points", "%d" % len(points)),
        ("alternatives per decision point", _spread(len(r) for r in points)),
        ("continuations per alternative", _spread(len(r) for returns in points for r in returns)),
        ("signal S", "%.4f" % signal),
        ("noise of one continuation, sigma2", "%.4f" % noise),
        ("reliability of one half, implied", "%.2f" % reliability(signal, noise, shared / 2.0)),
        ("reliability of one half, observed",
         "none" if observed is None else "%.2f  (%d decision points)" % (observed, used)),
    ]
    for target in (0.5, 0.8, 0.9):
        rows.append(("continuations for a reliability of %.1f" % target, "%s" % continuations_for(target, signal, noise)))
    for name, value in rows:
        print("%-38s %s" % (name, value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
