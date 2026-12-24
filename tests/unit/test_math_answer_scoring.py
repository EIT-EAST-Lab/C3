"""The math scorer reads an answer as arithmetic: it neither runs it nor computes without bound.

SymPy's own string parser ends in `eval` with Python's builtin functions in reach, and the
strings scored here come from the model under evaluation. These tests hold the scorer to
four things: text that is Python code is refused, a number too large to compute is refused,
an ordinary answer is read exactly as SymPy reads it, and a scoring package that is not
installed stops the run instead of changing the scores.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest
import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from c3.envs.math import parsing, reward
from c3.envs.math.backends.marft import verify_utils
from c3.envs.math.backends.marft.safe_parse import UnsafeExpression, parse_answer_expr
from c3.envs.registry import RewardBackendUnavailable
from c3.rewards.base import RewardRequest
from c3.rewards.providers import EnvRewardProvider

IMPLICIT = standard_transformations + (implicit_multiplication_application,)
IMPLICIT_XOR = IMPLICIT + (convert_xor,)
SYMPIFY = standard_transformations + (convert_xor,)

MARFT: Dict[str, Any] = {"math_backend": "marft", "use_math_verify": False, "reward_mode": "strict"}


def _score(answer: str, label: str) -> float:
    value, info = reward.score_math(
        prediction=f"The answer is \\boxed{{{answer}}}", label=label, meta={"task_env_cfg": MARFT}
    )
    assert info["backend_requested"] == "marft"
    return value


# ---------------------------------------------------------------------------
# Text that is Python code
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transformations", [IMPLICIT, IMPLICIT_XOR, SYMPIFY])
@pytest.mark.parametrize(
    "text",
    [
        "exec('x = 1')",
        "eval('1 + 1')",
        "open('f', 'w')",
        "getattr(x, 'y')",
        "sympify('1 + 1')",
        "S('1 + 1')",
        "lambdify(x, x)",
        "x.free_symbols",
        "(1).__class__",
        "[1, 2][0]",
        "[a for a in (1, 2)]",
        "(lambda: 1)()",
        "'text'",
        "1 if 1 else 2",
        "Symbol('x', positive=1)",
        "Integer(1).func(2)",
        "Integral(x, x)",
    ],
)
def test_code_is_refused(text: str, transformations: Any) -> None:
    with pytest.raises(Exception):
        parse_answer_expr(text, transformations)


@pytest.mark.parametrize("text", ["print(7)", "sum((1, 2))", "find all x", "round(5/2)", "__import__(x)"])
@pytest.mark.parametrize("evaluate", [True, False])
def test_the_name_of_a_builtin_is_refused(text: str, evaluate: bool, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(UnsafeExpression):
        parse_answer_expr(text, IMPLICIT_XOR, evaluate=evaluate)
    assert capsys.readouterr().out == ""


def test_an_answer_cannot_write_a_file(tmp_path: Any) -> None:
    """End to end, with the code spelled the way it survives the cleaning of an answer."""
    target = tmp_path / "written"
    code = f"open({str(target)!r}, 'w').close()"
    spelled = f"chr({ord(code[0])})" + "".join(f".__add__(chr({ord(c)}))" for c in code[1:])
    for answer in (f"exec({spelled})", f"1+exec({spelled})", f"(exec({spelled}),1)"):
        assert _score(answer, "1") == 0.0
        assert verify_utils.grade_answer(answer, "1") is False
    assert not target.exists()


# ---------------------------------------------------------------------------
# Numbers too large to compute
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "99999999!",
        "((5!)!)!",
        "9**9**9",
        "2**(10**9)",
        "(2**64)**(2**64)",
        "factorial(10**6)",
        "binomial(10**8, 5*10**7)",
        "10**(-10**9)",
        "1.5**(10**9)",
        "1e999999999",
        "1e-999999999",
        "0e-999999999",
        "1.0000001**(10**9)",
        "2**(1.0000001**(10**9))",
        "**".join(["1.05"] * 200),
        "x**(10**9)",
        "N(pi, 10**9)",
        "floor(exp(10**9))",
        "root(10, 1/10**9)",
        "Rational(1, 3)**(10**9)",
    ],
)
def test_a_number_too_large_is_refused(text: str) -> None:
    with pytest.raises(UnsafeExpression):
        parse_answer_expr(text, IMPLICIT_XOR, evaluate=False)


@pytest.mark.parametrize("answer", ["99999999!", "9^{9^{9}}", "1e999999999", "1e-999999999", "10^{10^{10}}"])
def test_a_large_answer_scores_zero(answer: str) -> None:
    assert _score(answer, "7") == 0.0


@pytest.mark.parametrize("token", ["1e999999999", "1e-999999999", "Infinity", "NaN", "1/0", "1 1/0"])
def test_a_token_that_is_not_an_ordinary_number_has_no_fraction(token: str) -> None:
    assert parsing._to_fraction(token) is None


# ---------------------------------------------------------------------------
# Ordinary answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "1/2",
        "-3",
        "0.25",
        "1.5e3",
        "0.2[1]",
        "2x+3y",
        "x2y",
        "3xyz**2",
        "(x+1)**2-(x**2+2x+1)",
        "sqrt(12)-2sqrt(3)",
        "100**(1/3)",
        "2**(1/2)*2**(-1/2)",
        "5!",
        "2019!",
        "7!!",
        "binomial(10,3)",
        "sin(pi/6)",
        "log(8)/log(2)",
        "E**(I*pi)",
        "abs(-3)",
        "max(1,2)",
        "frac(7/2)",
        "Add 5",
        "f(x)",
        "oo",
        "2**1000",
        "3**10000",
        "x**2024",
        "1000*1.005**120",
        "1.5e-10",
        ".5",
        "1/0",
        "0**0",
        "(-1)**2025",
        "2**(2**(n+1))",
        "root(8,3)",
        "N(pi,5)",
        "exp(2)*exp(-2)",
    ],
)
@pytest.mark.parametrize("evaluate", [True, False])
def test_an_ordinary_expression_is_what_sympy_makes_of_it(text: str, evaluate: bool) -> None:
    ours = parse_answer_expr(text, IMPLICIT_XOR, evaluate=evaluate)
    theirs = parse_expr(text, transformations=IMPLICIT_XOR, evaluate=evaluate)
    assert type(ours) is type(theirs) and ours == theirs


@pytest.mark.parametrize(
    ("text", "evaluate", "value"),
    [("S = 4", False, 4), ("E = 7 - 2", False, 5), ("1|2", True, 3)],
)
def test_the_oddities_of_sympys_parser_are_kept(text: str, evaluate: bool, value: int) -> None:
    ours = parse_answer_expr(text, IMPLICIT_XOR, evaluate=evaluate)
    assert ours == parse_expr(text, transformations=IMPLICIT_XOR, evaluate=evaluate)
    assert sympy.simplify(ours - value) == 0


@pytest.mark.parametrize("text", ["12", "1.75", "3/4", "sqrt(2)", "x**2+1", "2^10", "pi/4"])
def test_the_reference_is_read_as_sympify_reads_it(text: str) -> None:
    assert verify_utils._sympify(text) == sympy.sympify(text)


@pytest.mark.parametrize(
    ("answer", "label", "score"),
    [
        ("\\frac{1}{2}", "0.5", 1.0),
        ("2\\sqrt{3}", "\\sqrt{12}", 1.0),
        ("x^2+2x+1", "(x+1)^2", 1.0),
        ("5!", "120", 1.0),
        ("(1,2)", "(1, 2)", 1.0),
        ("1,234", "1234", 1.0),
        ("Sum = 86 \\times 6", "516", 1.0),
        ("S = 4 \\cdot \\frac{1/4}{1 - 1/4}", "\\frac{4}{3}", 1.0),
        ("We now find all integers x such that x^2 \\equiv 0", "0", 0.0),
        ("3", "4", 0.0),
        ("x+1", "x+2", 0.0),
        ("(1,2)", "(2,1)", 0.0),
    ],
)
def test_scores_of_ordinary_answers(answer: str, label: str, score: float) -> None:
    assert _score(answer, label) == score


def test_the_numeric_tolerance_is_the_one_of_marft() -> None:
    """An integer reference takes an answer that rounds to it, any other one within 4 percent."""
    assert verify_utils.grade_answer("100.4", "100") is True
    assert verify_utils.grade_answer("101", "100") is False
    assert verify_utils.grade_answer("1.29", "1.25") is True
    assert verify_utils.grade_answer("1.31", "1.25") is False


# ---------------------------------------------------------------------------
# A scoring package that is not installed
# ---------------------------------------------------------------------------


def _request() -> RewardRequest:
    return RewardRequest(
        query_text="",
        prompt_text="",
        label_text="1",
        meta={"env_name": "MathEnv", "answer_text": "\\boxed{1}", "task_env_cfg": MARFT},
    )


def test_a_missing_package_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = EnvRewardProvider(env_name="MathEnv")
    assert provider.compute([_request()])[0].reward == 1.0

    monkeypatch.setattr(reward, "_missing_packages", lambda use_math_verify: ("math-verify",))
    with pytest.raises(RewardBackendUnavailable, match="math-verify"):
        _score("1", "1")
    with pytest.raises(RewardBackendUnavailable):
        provider.compute([_request()])


def test_a_scorer_that_raises_on_every_answer_stops_the_run(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    """One answer the scorer cannot handle counts as 0; a scorer that handles none is broken."""
    provider = EnvRewardProvider(env_name="MathEnv")
    score = provider._fn

    def _raises_on(bad: str):
        def _fn(*, prediction, label, meta):
            if bad in prediction:
                raise ValueError("cannot score this")
            return score(prediction=prediction, label=label, meta=meta)
        return _fn

    odd = _request()
    odd.meta["answer_text"] = "\\boxed{odd}"
    monkeypatch.setattr(provider, "_fn", _raises_on("odd"))
    with caplog.at_level("WARNING"):
        results = provider.compute([_request(), odd])
    assert [r.reward for r in results] == [1.0, 0.0]
    assert "1 of 2 answers" in caplog.text

    monkeypatch.setattr(provider, "_fn", _raises_on("boxed"))
    with pytest.raises(RuntimeError, match="every one of the 2 answers"):
        provider.compute([_request(), _request()])


def test_the_simple_backend_needs_no_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reward, "_missing_packages", lambda use_math_verify: ("sympy",))
    value, _ = reward.score_math(prediction="\\boxed{1}", label="1", meta={"task_env_cfg": {"math_backend": "simple"}})
    assert value == 1.0
