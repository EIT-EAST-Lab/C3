"""CPU tests of c3.analysis.rebuild.aggregate_5seed on synthetic evaluation records.

The records are written in the shape scripts/70_rebuild/final_eval.py writes
(schema c3.final_eval.record/1), under the layout the aggregation reads, with
accuracies chosen so that every number of Tables 2, 8, 10, R1, R2, R5 and R7 can
be checked by hand or against scipy directly.
"""

from __future__ import annotations

import json
import math
import shutil
import statistics
from pathlib import Path
from typing import Dict, List

import pytest
from scipy import stats

from c3.analysis.rebuild import aggregate_5seed as a5
from c3.analysis.rebuild.aggregate_e2 import EXIT_BROKEN_RECORDS
from c3.analysis.rebuild.summary import DEFAULT_MANIFEST
from c3.utils.paper_train_contract import get_paper_train_recipe

SUITES = {"math500": "MATH500", "aime25": "AIME25", "cmath": "CMATH-test", "gsm8k": "GSM8K-test"}
Data = Dict[str, Dict[str, List[float]]]

#: Percent accuracies per (method, bench), one value per training seed 0..4.
BASE: Data = {
    "mappo": {"math500": [69.0, 70.0, 68.4, 69.6, 69.5], "aime25": [3.33, 3.33, 3.33, 3.33, 3.33],
              "cmath": [95.1, 95.3, 95.5, 95.2, 95.4], "gsm8k": [92.8, 93.0, 92.9, 92.9, 92.8]},
    "magrpo": {"math500": [74.2, 74.8, 74.4, 74.9, 74.2], "aime25": [3.33, 6.67, 6.67, 3.33, 6.67],
               "cmath": [96.0, 96.2, 95.9, 96.3, 96.1], "gsm8k": [93.1, 93.6, 93.3, 93.7, 93.4]},
    "c3": {"math500": [82.6, 83.4, 82.0, 83.2, 82.8], "aime25": [6.67, 10.0, 6.67, 10.0, 6.67],
           "cmath": [96.2, 96.5, 96.1, 96.4, 96.3], "gsm8k": [93.3, 93.6, 93.2, 93.5, 93.4]},
}


def _with(math500: List[float]) -> Dict[str, List[float]]:
    return {**BASE["c3"], "math500": math500}


VARIANTS: Data = {
    "c3_1x8": _with([77.0, 77.9, 76.8, 77.6, 77.2]),
    "c3_4x2": _with([76.4, 78.0, 77.1, 76.0, 77.5]),
    "c3_grpmean": _with([78.8, 79.4, 78.6, 79.3, 79.4]),
    "c3_8x1": _with([70.6, 71.5, 71.1, 70.9, 71.4]),
}
#: MAPPO with C3's scaling diverges under training seed 2.
SCALE: Data = {
    "mappo_c3scale": {"math500": [63.0, 64.2, 0.0, 62.4, 64.6], "aime25": [3.33, 3.33, 0.0, 0.0, 3.33],
                      "cmath": [95.0, 94.1, 0.0, 95.4, 94.6], "gsm8k": [91.0, 90.2, 0.0, 91.8, 90.6]},
    "c3": {"math500": [75.0, 76.1, 74.4, 75.2, 76.0], "aime25": [6.67, 10.0, 6.67, 6.67, 10.0],
           "cmath": [96.0, 96.2, 95.9, 96.3, 96.1], "gsm8k": [93.1, 93.6, 93.3, 93.7, 93.4]},
}


def _record(values: Dict[str, float], *, method: str = "C3", task: str = "math_final_eval", k: int = 1,
            generate_max_len: int = 512, ok: bool = True) -> dict:
    suites = {}
    for bench, pct in values.items():
        suites[SUITES[bench]] = {"accuracy": pct / 100.0, "k": k, "n_questions": 30 if bench == "aime25" else 500}
    return {
        "schema": "c3.final_eval.record/1",
        "ok": ok,
        "method": method,
        "task": "/repo/configs/tasks/%s.yaml" % task,
        "generate_max_len": generate_max_len,
        "suites": suites,
    }


def _write(root: Path, arm: str, method: str, seed: int, record: dict, eval_seed: int = 0) -> Path:
    path = root / arm / method / ("train_s%d" % seed) / ("eval_s%d" % eval_seed) / "final_eval_record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _tree(root: Path, arm: str = "a2_4b", data: Data = BASE) -> None:
    for method, benches in data.items():
        for seed in range(5):
            _write(root, arm, method, seed, _record({b: v[seed] for b, v in benches.items()}, method=method.upper(),
                                                    task=a5.ARMS[arm].task))


def _run(tmp_path: Path, *extra: str) -> dict:
    out = tmp_path / "summary.json"
    assert a5.main(["--results", str(tmp_path / "records"), "--out", str(out), *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def _check_differences(rows: List[dict], data: Data, seeds: List[int]) -> None:
    """Each row against scipy, and the Holm correction of its table by hand."""
    raw = {}
    for i, row in enumerate(rows):
        benches = {m: dict(v) for m, v in data.items()}
        for cells in benches.values():
            cells["avg3"] = [statistics.mean(cells[b][s] for b in ("math500", "cmath", "gsm8k")) for s in range(5)]
        left, right = ([benches[m][row["bench"]][s] for s in seeds] for m in (row["left"], row["right"]))
        diffs = [a - b for a, b in zip(left, right)]
        half = stats.t.ppf(0.975, len(seeds) - 1) * statistics.stdev(diffs) / math.sqrt(len(seeds))
        assert row["seeds"] == seeds and row["n"] == len(seeds)
        assert row["diff"] == pytest.approx(statistics.mean(diffs))
        assert (row["ci_lo"], row["ci_hi"]) == pytest.approx((row["diff"] - half, row["diff"] + half))
        assert row["lowest_minus_highest"] == pytest.approx(min(left) - max(right))
        if row["test"] == "none":
            assert row["p"] is None
        else:
            assert row["p"] == pytest.approx(stats.ttest_rel(left, right).pvalue)
        if row["test"] == "holm":
            raw[i] = row["p"]
        else:
            assert row["p_holm"] is None

    # Holm: sort ascending, scale the i-th smallest by m - i, running maximum.
    running = 0.0
    for rank, i in enumerate(sorted(raw, key=raw.get)):
        running = max(running, min(1.0, raw[i] * (len(raw) - rank)))
        assert rows[i]["p_holm"] == pytest.approx(running)
        assert rows[i]["holm_family_size"] == len(raw)


def test_means_stds_and_the_average_column(tmp_path: Path) -> None:
    _tree(tmp_path / "records")
    doc = _run(tmp_path)
    rows = doc["tables"]["rows"]["a2_4b"]
    for method, benches in BASE.items():
        for bench, values in benches.items():
            cell = rows[method][bench]
            assert cell["mean"] == pytest.approx(statistics.mean(values))
            assert cell["std"] == pytest.approx(statistics.stdev(values))
            assert (cell["min"], cell["max"], cell["n"]) == pytest.approx((min(values), max(values), 5))
        avg = [statistics.mean([benches[b][s] for b in ("math500", "cmath", "gsm8k")]) for s in range(5)]
        assert rows[method]["avg3"]["mean"] == pytest.approx(statistics.mean(avg))
        assert rows[method]["avg3"]["std"] == pytest.approx(statistics.stdev(avg))
    keys = doc["keys"]
    assert keys["E2main.a2_4b.math500.c3.mean"]["value"] == pytest.approx(82.8)
    assert keys["E2main.a2_4b.math500.c3.mean"]["unit"] == "%"
    assert keys["E2main.a2_4b.math500.c3.max"]["value"] == pytest.approx(83.4)
    assert keys["E2main.a2_4b.avg3.mappo.std"]["n"] == 5
    assert doc["problems"] == []


def test_table_10_pairs_c3_with_the_strongest_baseline(tmp_path: Path) -> None:
    _tree(tmp_path / "records")
    doc = _run(tmp_path)
    assert doc["tables"]["strongest_baseline"] == "magrpo"
    assert doc["keys"]["E2main.a2_4b.strongest_baseline.name"]["value"] == "MAGRPO"
    rows = doc["tables"]["comparisons"]["Table 10"]
    assert [(r["left"], r["right"], r["bench"]) for r in rows] == [("c3", "magrpo", b) for b in SUITES]
    _check_differences(rows, BASE, [0, 1, 2, 3, 4])
    assert doc["keys"]["E2main.a2_4b.math500.c3_minus_best.p_holm"]["value"] == "< 0.001"


def test_tables_r1_r2_and_r7_read_the_variants(tmp_path: Path) -> None:
    data = {**BASE, **VARIANTS}
    _tree(tmp_path / "records", data=data)
    table = tmp_path / "tables.md"
    doc = _run(tmp_path, "--table", str(table))
    assert doc["problems"] == []
    comparisons = doc["tables"]["comparisons"]

    r2 = comparisons["Table R2"]
    assert [(r["left"], r["right"]) for r in r2] == [
        *(("c3", row) for row in ("c3_1x8", "c3_4x2", "c3_grpmean", "c3_8x1", "magrpo", "mappo")),
        *((row, "magrpo") for row in ("c3_1x8", "c3_4x2", "c3_grpmean"))]
    assert {r["holm_family_size"] for r in r2} == {9}
    _check_differences(r2, data, [0, 1, 2, 3, 4])

    r7 = comparisons["Table R7"]
    assert [(r["left"], r["right"]) for r in r7] == [("c3_grpmean", "c3_8x1"), ("c3_1x8", "c3_8x1"),
                                                     ("c3", "c3_grpmean")]
    _check_differences(r7, data, [0, 1, 2, 3, 4])

    keys = doc["keys"]
    for method, benches in data.items():
        for stat, value in (("mean", statistics.mean(benches["math500"])), ("min", min(benches["math500"])),
                            ("max", max(benches["math500"]))):
            assert keys["E2main.a2_4b.math500.%s.%s" % (method, stat)]["value"] == pytest.approx(value)
    # A comparison of Tables R2 and R7 is one set of keys, and the tested reading writes it.
    assert "Holm over 9" in keys["E2main.a2_4b.math500.c3_minus_c3_grpmean.p_holm"]["note"]
    assert "E2main.a2_4b.math500.c3_1x8_minus_c3_8x1.diff" in keys
    assert "E2main.a2_4b.math500.c3_1x8_minus_c3_8x1.p" not in keys

    text = table.read_text(encoding="utf-8")
    values = VARIANTS["c3_8x1"]["math500"]
    assert "| C3, no continuation | %.1f [%.1f, %.1f] |" % (statistics.mean(values), min(values), max(values)) in text
    assert "| 1 x 8 tree minus no continuation | %+.2f |" % r7[1]["diff"] in text
    assert "Table R5" not in text


def test_table_r5_leaves_a_diverged_model_out(tmp_path: Path) -> None:
    root = tmp_path / "records"
    _tree(root)
    _tree(root, arm="a2_4b_scale", data=SCALE)
    table = tmp_path / "tables.md"
    doc = _run(tmp_path, "--table", str(table))

    rows = doc["tables"]["comparisons"]["Table R5"]
    assert [r["bench"] for r in rows] == [*SUITES, "avg3"]
    assert {(r["arm"], r["left"], r["right"]) for r in rows} == {("a2_4b_scale", "c3", "mappo_c3scale")}
    assert [r["test"] for r in rows] == ["holm"] * 4 + ["raw"]
    _check_differences(rows, SCALE, [0, 1, 3, 4])
    problems = " | ".join(doc["problems"])
    assert "mappo_c3scale/train_s2" in problems and "diverged in training" in problems

    keys = doc["keys"]
    base = "E2main.a2_4b_scale.math500.c3_minus_mappo_c3scale."
    assert keys[base + "diff"]["n"] == 4
    assert not [path for path in keys[base + "diff"]["source"] if "mappo_c3scale/train_s2" in path]
    assert keys[base + "lowest_minus_highest"]["value"] == pytest.approx(75.0 - 64.6)
    assert "E2main.a2_4b_scale.avg3.c3_minus_mappo_c3scale.p" in keys
    assert "E2main.a2_4b_scale.avg3.c3_minus_mappo_c3scale.p_holm" not in keys
    # The C3 models of this arm are its own: Table 2 is not touched by them.
    assert keys["E2main.a2_4b.math500.c3.mean"]["value"] == pytest.approx(82.8)
    assert "| MATH500 (n = 4) | %+.2f |" % rows[0]["diff"] in table.read_text(encoding="utf-8")


def test_a_table_without_one_of_its_methods_is_not_written(tmp_path: Path, capsys) -> None:
    data = {**BASE, **{m: v for m, v in VARIANTS.items() if m != "c3_4x2"}}
    _tree(tmp_path / "records", data=data)
    doc = _run(tmp_path)
    assert list(doc["tables"]["comparisons"]) == ["Table 10", "Table R7"]
    err = capsys.readouterr().err
    assert "Table R2 is not written: a2_4b has no record of c3_4x2" in err
    assert "Table R5 is not written: a2_4b_scale has no record of c3, mappo_c3scale" in err
    # The means of the methods that are there are written all the same.
    assert "E2main.a2_4b.math500.c3_1x8.mean" in doc["keys"]
    assert "E2main.a2_4b.math500.c3_4x2.mean" not in doc["keys"]


def test_every_key_of_the_paper_these_tables_print_is_written(tmp_path: Path) -> None:
    root = tmp_path / "records"
    _tree(root, data={**BASE, **VARIANTS})
    _tree(root, arm="a3_4b")
    _tree(root, arm="a2_4b_scale", data=SCALE)
    doc = _run(tmp_path)
    schema = json.loads(Path(DEFAULT_MANIFEST).read_text(encoding="utf-8"))
    assert set(doc["keys"]) == {key for key in schema if key.startswith("E2main.")}
    for key, entry in doc["keys"].items():
        assert entry["unit"] == schema[key]["unit"], key


def test_an_arm_holds_the_methods_its_recipes_train() -> None:
    trained = {"a2_4b": ("main", "variants"), "a3_4b": ("a3",), "a2_4b_scale": ("scale_matched",)}
    for arm, recipes in trained.items():
        methods = [m.lower() for name in recipes for m in get_paper_train_recipe(name).methods]
        assert sorted(a5.ARMS[arm].methods) == sorted(methods), arm


def test_the_markdown_tables_print_at_the_papers_precision(tmp_path: Path) -> None:
    _tree(tmp_path / "records")
    table = tmp_path / "tables.md"
    _run(tmp_path, "--table", str(table))
    text = table.read_text(encoding="utf-8")
    assert "| Method | MATH500 | AIME 2025 | CMATH | GSM8K | Avg. |" in text
    c3 = BASE["c3"]["math500"]
    assert "| C3 | %.1f \u00b1 %.1f |" % (statistics.mean(c3), statistics.stdev(c3)) in text
    assert "Table 10" in text and "C3 minus MAGRPO" in text
    diff = statistics.mean(a - b for a, b in zip(BASE["c3"]["math500"], BASE["magrpo"]["math500"]))
    assert "| MATH500 | %+.2f |" % diff in text
    assert "p < 0.001" in text
    assert "Table 8" not in text and "Table R1" not in text


def test_a_damaged_record_stops_the_run(tmp_path: Path) -> None:
    root = tmp_path / "records"
    _tree(root)
    _write(root, "a2_4b", "c3", 2, _record({"math500": 80.0}, ok=False))
    out = tmp_path / "summary.json"
    assert a5.main(["--results", str(root), "--out", str(out)]) == EXIT_BROKEN_RECORDS
    assert not out.exists()


def test_records_off_the_protocol_are_named(tmp_path: Path) -> None:
    root = tmp_path / "records"
    _tree(root)
    _write(root, "a2_4b", "mappo", 0, _record({b: v[0] for b, v in BASE["mappo"].items()}, k=4,
                                              generate_max_len=2048))
    problems = " ".join(_run(tmp_path)["problems"])
    assert "k != 1" in problems and "generation limit 2048" in problems


def test_a_tree_that_is_not_the_main_setting_says_so(tmp_path: Path) -> None:
    """Records of another method or workflow, a missing seed and a missing benchmark
    are named, and the tables print how many seeds a row stands on."""
    root = tmp_path / "records"
    _tree(root)
    shutil.rmtree(root / "a2_4b" / "c3" / "train_s4")
    _write(root, "a2_4b", "c3", 0, _record({b: v[0] for b, v in BASE["c3"].items()}, method="SFT"))
    _write(root, "a2_4b", "mappo", 0, _record({b: v[0] for b, v in BASE["mappo"].items()}, method="MAPPO",
                                              task="math_final_eval_a3"))
    for seed in range(5):
        _write(root, "a2_4b", "magrpo", seed,
               _record({b: v[seed] for b, v in BASE["magrpo"].items() if b != "gsm8k"}, method="MAGRPO"))
    table = tmp_path / "tables.md"
    problems = " | ".join(_run(tmp_path, "--table", str(table))["problems"])
    assert "says method 'SFT', its directory says c3" in problems
    assert "evaluated on the task math_final_eval_a3, the a2_4b arm uses math_final_eval" in problems
    assert "a2_4b/c3: 4 training seed(s), the main setting has 5" in problems
    assert "a2_4b/magrpo: no accuracy on gsm8k" in problems
    assert "do not carry the same training seeds" in problems
    text = table.read_text(encoding="utf-8")
    assert "| C3 (n = 4) |" in text and "| MAPPO |" in text
    assert "| MATH500 (n = 4) |" in text


def test_a_seed_evaluated_twice_is_the_mean_of_its_evaluations(tmp_path: Path) -> None:
    root = tmp_path / "records"
    _tree(root)
    _write(root, "a2_4b", "c3", 0, _record({"math500": 90.0, "cmath": 96.0, "gsm8k": 93.0, "aime25": 10.0}),
           eval_seed=1)
    doc = _run(tmp_path)
    per_seed = doc["tables"]["rows"]["a2_4b"]["c3"]["math500"]["per_seed"]
    assert per_seed["0"] == pytest.approx((BASE["c3"]["math500"][0] + 90.0) / 2)
    assert "more than one evaluation" in doc["keys"]["E2main.a2_4b.math500.c3.mean"]["note"]


def test_the_pairing_uses_only_the_seeds_both_methods_carry(tmp_path: Path) -> None:
    root = tmp_path / "records"
    _tree(root)
    shutil.rmtree(root / "a2_4b" / "c3" / "train_s4")
    doc = _run(tmp_path)
    _check_differences(doc["tables"]["comparisons"]["Table 10"], BASE, [0, 1, 2, 3])
    assert doc["keys"]["E2main.a2_4b.math500.c3.mean"]["n"] == 4


def test_unknown_directories_are_passed_over(tmp_path: Path, capsys) -> None:
    root = tmp_path / "records"
    _tree(root)
    (root / "a2_code").mkdir()
    (root / "a2_4b" / "sft").mkdir()
    doc = _run(tmp_path)
    err = capsys.readouterr().err
    assert "a2_code is not an arm" in err
    assert "sft is not a method" in err
    assert "a2_4b" in doc["tables"]["rows"]
