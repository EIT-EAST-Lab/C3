"""MathEnv reward (deterministic).

`parsing` finds the final answer in a solution (boxed, hash line, last line) and
normalizes numbers; `reward.score_math(prediction, label)` returns (reward, info).
"""

from .reward import score_math

__all__ = ["score_math"]
