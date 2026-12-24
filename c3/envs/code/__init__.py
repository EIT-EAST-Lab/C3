"""CodeEnv reward: the share of a problem's unit tests a program passes.

`executor` runs the program and its tests in a separate process with CPU-time and
memory limits. That is not a security boundary: the program can do what the user
running it can do, so score programs from a model in a container, as a user without
credentials.
"""

from .reward import score_code

__all__ = ["score_code"]
