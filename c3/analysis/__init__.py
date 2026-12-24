# c3/analysis/__init__.py
"""
C3 analysis package.

This subpackage hosts the offline analysis of the paper:
- replay, replay_batched: run counterfactual continuations from a fixed restart state
- buckets: JSONL schema + IO helpers for replay-produced buckets
- analysis: the command line that builds buckets
- rebuild: the estimators and aggregations behind the paper's tables

Keep this package dependency-light and side-effect-free.
"""

from __future__ import annotations

__all__ = ["replay", "buckets"]
