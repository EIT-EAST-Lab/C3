"""The names `--marl_algorithm` accepts, and their canonical form.

`openrlhf/trainer/ppo_utils/experience_maker.py` computes the advantages of the
method the canonical name selects: `c3/credit/` for C3, `mappo.py` for MAPPO and
`magrpo.py` for MAGRPO.
"""

from __future__ import annotations

from typing import Dict

# A name this table does not hold is returned in lower case and refused by the caller.
_ALIASES: Dict[str, str] = {
    "none": "none",
    "auto": "auto",
    # The multi-agent form of GRPO is called MAGRPO here.
    "grpo": "magrpo",
    "magrpo": "magrpo",
    "mappo": "mappo",
    "c3": "c3",
}


def canonical_name(name: str) -> str:
    """Normalize an algorithm name to its canonical form."""
    s = (name or "none").strip().lower()
    return _ALIASES.get(s, s)


__all__ = ["canonical_name"]
