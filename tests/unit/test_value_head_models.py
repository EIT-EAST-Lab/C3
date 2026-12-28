"""A critic and a reward model, built from a saved model the way a training run builds them.

Importing `openrlhf/models/model.py` does not tell whether the installed Transformers can still
build the two classes defined there. Transformers 5 reads metadata at the end of
`from_pretrained()` that a class which never calls `post_init()` does not have, and every method
with a critic stopped at that point. One layer is enough to see it, on a CPU and without a
download. DeepSpeed, which the module imports and this path does not call, is stood in for where
it is not installed.
"""

from __future__ import annotations

import importlib
import sys
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

MODELS = Path(__file__).resolve().parents[2] / "openrlhf" / "models"


@pytest.fixture
def build(monkeypatch):
    """`get_llm_for_sequence_regression` from its own file: the package around it also needs peft."""
    if find_spec("deepspeed") is None:
        stand_in = ModuleType("deepspeed")
        stand_in.__spec__ = ModuleSpec("deepspeed", None)
        monkeypatch.setitem(sys.modules, "deepspeed", stand_in)
    package = ModuleType("openrlhf.models")
    package.__path__ = [str(MODELS)]
    monkeypatch.setitem(sys.modules, "openrlhf.models", package)
    yield importlib.import_module("openrlhf.models.model").get_llm_for_sequence_regression
    for name in ("openrlhf.models.model", "openrlhf.models.ring_attn_utils"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("kind", ("critic", "reward"))
def test_a_value_head_model_loads_from_a_saved_backbone(build, tmp_path, kind):
    backbone = transformers.Qwen3Model(
        transformers.Qwen3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
        )
    )
    backbone.save_pretrained(tmp_path)

    model = build(str(tmp_path), kind, bf16=False, attn_implementation="eager")

    assert torch.equal(model.model.embed_tokens.weight, backbone.embed_tokens.weight), "the backbone was not loaded"
    head = model.score.weight
    assert head.shape == (1, 16)
    assert 0 < head.abs().max() < 1, "the value head was not initialized"
