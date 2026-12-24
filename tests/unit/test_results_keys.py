"""The key table of the paper, configs/results_keys.json.

It lists the result keys arXiv:2603.06859 prints, each with its unit and the
tables, figures or sections it appears in, and no value. It is the default
`--manifest` of every aggregation, and their help says so.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from c3.analysis.rebuild import (
    aggregate_5seed,
    aggregate_e1,
    aggregate_e1b,
    aggregate_e2,
    aggregate_e3a,
    aggregate_e6,
    e1b_budget,
)
from c3.analysis.rebuild.summary import DEFAULT_MANIFEST, RESULTS_KEYS, key_refusal, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = REPO_ROOT / RESULTS_KEYS
PLACE = re.compile(r"^(Abstract|Section [0-9A-Z]+(\.[0-9]+)?|Table R?[0-9]+|Figure [0-9]+)$")


def test_the_key_table_carries_names_units_and_places_only() -> None:
    table = load_manifest(str(SCHEMA))
    assert len(table) > 200
    for key, entry in table.items():
        assert set(entry) == {"unit", "paper"}, key
        assert isinstance(entry["unit"], str) and entry["unit"], key
        assert entry["paper"] and all(PLACE.match(place) for place in entry["paper"]), (key, entry["paper"])


def test_the_key_table_covers_the_trained_tables() -> None:
    table = load_manifest(str(SCHEMA))
    for arm, paper in (("a2_4b", "Table 2"), ("a3_4b", "Table 8")):
        for bench in ("math500", "aime25", "cmath", "gsm8k", "avg3"):
            for method in ("mappo", "magrpo", "c3"):
                for stat in ("mean", "std"):
                    key = "E2main.%s.%s.%s.%s" % (arm, bench, method, stat)
                    assert paper in table[key]["paper"], key
    for bench in ("math500", "aime25", "cmath", "gsm8k"):
        for stat in ("diff", "ci_lo", "ci_hi", "p", "p_holm"):
            assert "Table 10" in table["E2main.a2_4b.%s.c3_minus_best.%s" % (bench, stat)]["paper"]
    assert any("Table 7" in entry["paper"] for key, entry in table.items() if key.startswith("E2.a2_4b."))
    assert any("Table 1" in entry["paper"] for key, entry in table.items() if key.startswith("E1."))


@pytest.mark.parametrize("name, head, count", [
    ("Table R1", "E2main.a2_4b.math500.", 21),  # 7 methods: mean, lowest and highest seed
    ("Table R2", "E2main.a2_4b.math500.", 45),  # 9 comparisons: difference, interval, raw and Holm p
    ("Table R3", "E1b.budget.c10.4b.", 21),  # 5 budgets: predicted, observed, interval; the points read
    ("Table R4", "E2.a2_4b_seeds.", 20),  # 2 methods on 4 benchmarks and their average: mean, std
    ("Table R5", "E2main.a2_4b_scale.", 24),  # 4 benchmarks as Table R2, the average without Holm
    ("Table R6", ("E6.", "E1.per_decision_n4.a2.4b.rel", "E1b.noise_law.ratio.n4.c4", "E4.c3.rank_corr"), 19),
    ("Table R7", "E2main.a2_4b.math500.", 9),  # 3 comparisons: difference, interval
])
def test_the_key_table_covers_the_tables_of_the_appendix(name, head, count) -> None:
    keys = [key for key, entry in load_manifest(str(SCHEMA)).items() if name in entry["paper"]]
    assert len(keys) == count and all(key.startswith(head) for key in keys), keys


def test_the_key_table_has_no_training_token_key_for_table_8() -> None:
    table = load_manifest(str(SCHEMA))
    assert not [key for key, entry in table.items()
                if "Table 8" in entry["paper"] and "token" in key + entry["unit"]]
    assert not [key for key in table if key.startswith("E2main.a3_4b.tokens")]
    assert not [key for key in table if "jan" in key.lower()]


def test_the_key_table_is_a_manifest_the_aggregations_accept() -> None:
    table = load_manifest(str(SCHEMA))
    assert key_refusal("E2main.a2_4b.math500.c3.mean", table) is None
    assert key_refusal("E2main.a2_4b.math500.c3.not_a_key", table) == "not a manifest key"
    text = SCHEMA.read_text(encoding="utf-8")
    assert "\r" not in text
    json.loads(text)


@pytest.mark.parametrize("module", [aggregate_5seed, aggregate_e1, aggregate_e1b, aggregate_e2, aggregate_e3a,
                                    aggregate_e6, e1b_budget])
def test_the_key_table_is_the_default_manifest_of_every_aggregation(module, tmp_path, capsys) -> None:
    assert Path(DEFAULT_MANIFEST) == SCHEMA
    with pytest.raises(SystemExit):
        module.main(["--help"])
    assert RESULTS_KEYS in " ".join(capsys.readouterr().out.split())
    if module is aggregate_e3a:
        return  # refuses a tree without its two arms
    (tmp_path / "results").mkdir()
    out = tmp_path / "summary.json"
    assert module.main(["--results", str(tmp_path / "results"), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["keys"] == {}
