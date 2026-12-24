# -*- coding: utf-8 -*-
"""Turn an answer string into a SymPy expression without running it as Python.

`sympy.parsing.sympy_parser.parse_expr` ends in `eval`, by default in a namespace
that also holds Python's builtin functions, and the strings scored here are written
by the model under evaluation. `parse_answer_expr` keeps SymPy's tokenizer and
transformations, and checks the code they produce before any of it is evaluated:

1. Only arithmetic passes: numbers, symbols, `+ - * / **`, `|` (between integers, a
   bitwise or), the constants in `CONSTANTS` and calls to the functions in `FUNCTIONS`.
   An attribute, an index, a string, a lambda or any other call is refused, and no
   Python builtin can be reached from the namespace the code runs in.
2. Only numbers of bounded size pass. The size of every part is bounded from the
   syntax tree alone, so a power tower, the factorial of a large number or a decimal
   such as `1e-1000000000` is refused instead of computed.

A refused string raises `UnsafeExpression`, which is a `ValueError`: the scorer
treats it as it treats any other string SymPy cannot parse. Every other string is
read exactly as `parse_expr` reads it, oddities included, so that scores stay
comparable with the ones already reported.
"""

from __future__ import annotations

import ast
import builtins
import math
import types
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache
from typing import Any, Dict, List, NamedTuple, Optional

#: Functions an answer may call. `Add`, `N` and `S` are here because SymPy reads the word
#: Add, and the first letter of a word such as `Step`, as one of them.
FUNCTIONS = frozenset(
    """
    Abs Add Max Min N S abs max min acos acosh acot acoth acsc asec asin asinh atan
    atan2 atanh binomial cbrt ceiling conjugate cos cosh cot coth csc csch exp
    factorial factorial2 floor frac gcd im lcm ln log re real_root root sec sech sign
    sin sinh sqrt tan tanh
    """.split()
)

#: Constants an answer may name.
CONSTANTS = frozenset({"E", "EulerGamma", "GoldenRatio", "I", "nan", "oo", "pi", "zoo"})

#: What SymPy's own transformations wrap a number in.
NUMBERS = frozenset({"Float", "Integer", "Number", "Rational"})

#: The most decimal digits any part of an answer may need (2019! has 5,801), and the
#: highest power of a symbol.
MAX_DIGITS = 10_000

#: The largest argument of a factorial or a binomial coefficient (3000! has 9,131 digits).
MAX_FACTORIAL_ARG = 3_000

#: The most nodes the syntax tree of an answer may have.
MAX_NODES = 5_000

_FACTORIALS = frozenset({"binomial", "factorial", "factorial2"})
_EXPONENTIALS = frozenset({"cosh", "exp", "sinh"})
#: N(x, digits), root(x, degree) and real_root(x, degree).
_WITH_A_COUNT = frozenset({"N", "real_root", "root"})
_LOG10_2 = math.log10(2.0)


class UnsafeExpression(ValueError):
    """The string is not plain arithmetic, or is too large to evaluate."""


def _refuse(*_args: Any, **_kwargs: Any) -> Any:
    raise UnsafeExpression("a Python builtin is not part of an answer")


@lru_cache(maxsize=1)
def _namespace() -> Dict[str, Any]:
    """The names of `parse_expr`'s default namespace, with every builtin defused.

    The names have to be the same, because SymPy makes a symbol of a word only when the
    namespace does not hold it: `all` in a sentence is the builtin, not a symbol, and the
    sentence is refused rather than read as a product.
    """
    names: Dict[str, Any] = {}
    exec("from sympy import *", names)  # noqa: S102, a constant string
    names.update((n, _refuse) for n, o in vars(builtins).items() if isinstance(o, types.BuiltinFunctionType))
    names["__builtins__"] = {}
    names.update(abs=names["Abs"], max=names["Max"], min=names["Min"])
    return names


def parse_answer_expr(text: str, transformations: Any, *, evaluate: bool = True) -> Any:
    """`parse_expr(text, ...)`, for a string that nobody vouches for."""
    from sympy.parsing.sympy_parser import parse_expr, stringify_expr

    names = dict(_namespace())
    # The same function, on the same input, that `parse_expr` calls below: what is
    # checked here is what is evaluated there.
    code = stringify_expr(text, {}, names, transformations)
    if evaluate:
        part: Any = ast.parse(code.strip(), mode="eval").body
    else:
        # Here `parse_expr` takes the value of the first statement: `S = 4` is read as 4.
        statements = ast.parse(code).body
        part = getattr(statements[0], "value", None) if statements else None
    if part is None:
        raise UnsafeExpression("not an expression")
    if sum(1 for _ in ast.walk(part)) > MAX_NODES:
        raise UnsafeExpression("too many terms")
    _check(part)
    return parse_expr(text, transformations=transformations, global_dict=names, evaluate=evaluate)


class _Part(NamedTuple):
    """What the syntax tree says about one part of an answer before SymPy computes it."""

    #: At least the log10 of its numerator and of its denominator; 0 for a symbol.
    size: float
    #: Its value, when it is made of numbers and `+ - * / **` alone.
    value: Optional[Fraction] = None

    @property
    def magnitude(self) -> float:
        """An upper bound on the absolute value; 1 for a symbol."""
        if self.value is None:
            return 10.0**self.size if self.size < 300 else math.inf
        try:
            return abs(float(self.value))
        except OverflowError:
            return math.inf


def _check(node: ast.AST) -> _Part:
    """Check one part and bound its size. A refused part, or one above `MAX_DIGITS`, raises."""
    if isinstance(node, ast.BinOp):
        part = _check_operation(node.op, _check(node.left), _check(node.right))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        part = _check(node.operand)
        if isinstance(node.op, ast.USub) and part.value is not None:
            part = part._replace(value=-part.value)
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        part = _Part(1.0)
    elif isinstance(node, ast.Constant):
        part = _number(Fraction(_integer(node)))
    elif isinstance(node, ast.Call) and not node.keywords:
        part = _check_call(node)
    else:
        raise UnsafeExpression(f"not allowed: {type(node).__name__}")

    if not part.size <= MAX_DIGITS:
        raise UnsafeExpression("number too large")
    return part


def _check_operation(op: ast.operator, left: _Part, right: _Part) -> _Part:
    a, b = left.value, right.value
    exact = a is not None and b is not None
    if isinstance(op, ast.Mult):
        return _Part(left.size + right.size, a * b if exact else None)
    if isinstance(op, ast.Div):
        return _Part(left.size + right.size, a / b if exact and b else None)
    if isinstance(op, ast.Add):
        return _Part(left.size + right.size + _LOG10_2, a + b if exact else None)
    if isinstance(op, ast.Sub):
        return _Part(left.size + right.size + _LOG10_2, a - b if exact else None)
    if isinstance(op, ast.BitOr):
        return _Part(left.size + right.size + _LOG10_2)
    if not isinstance(op, ast.Pow):
        raise UnsafeExpression(f"operator not allowed: {type(op).__name__}")

    power = right.magnitude
    size = left.size * max(power, 1.0) if left.size else 0.0
    # The power of a symbol has a degree instead of digits, and simplifying costs that much.
    if size > MAX_DIGITS or (b is not None and power > MAX_DIGITS and not left.size):
        raise UnsafeExpression("power too large")
    return _Part(size, a ** int(b) if exact and a and b.denominator == 1 else None)


def _check_call(node: ast.Call) -> _Part:
    # Function('f')(x): an undefined function applied to its arguments.
    if isinstance(node.func, ast.Call):
        if _called(node.func) != "Function":
            raise UnsafeExpression("call not allowed")
        _check(node.func)
        return _Part(sum(_check(arg).size for arg in node.args))

    name = _called(node)
    if name in {"Symbol", "Function"}:
        # One name and nothing else.
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            return _Part(0.0)
        raise UnsafeExpression("a symbol takes one name")
    if name in NUMBERS:
        return _number(_literal(name, node.args))
    if name not in FUNCTIONS:
        raise UnsafeExpression(f"call not allowed: {name}")

    parts = [_check(arg) for arg in node.args]
    size = sum(part.size for part in parts)
    largest = max((part.magnitude for part in parts), default=0.0)
    if name in _FACTORIALS:
        if not largest <= MAX_FACTORIAL_ARG:
            raise UnsafeExpression(f"argument of {name} too large")
        size = max(size, math.lgamma(largest + 1.0) / math.log(10.0))
    elif name in _EXPONENTIALS:
        size = max(size, largest)
    elif name in _WITH_A_COUNT:
        for count in (part.value for part in parts[1:]):
            if count is None or count.denominator != 1 or not 0 < count <= MAX_DIGITS:
                raise UnsafeExpression(f"second argument of {name} not allowed")
    return _Part(size)


def _called(node: ast.AST) -> str:
    return node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else ""


def _number(value: Fraction) -> _Part:
    return _Part(math.log10(max(abs(value.numerator), value.denominator)), value)


def _integer(node: ast.AST) -> int:
    """The number in `5` or in `Integer(5)`."""
    while _called(node) == "Integer" and len(node.args) == 1 and not node.keywords:
        node = node.args[0]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    raise UnsafeExpression("not an integer")


def _literal(name: str, args: List[ast.expr]) -> Fraction:
    """The value of `Integer(5)`, `Number('5')`, `Float('1.5')` or `Rational(Integer(2), Integer(10))`.

    SymPy's transformations wrap the literals of a string in these calls. A decimal counts
    as the fraction it stands for, because `simplify` turns it into that fraction.
    """
    if name in {"Float", "Number"}:
        text = args[0].value if len(args) == 1 and isinstance(args[0], ast.Constant) else None
        try:
            number = Decimal(text) if isinstance(text, str) else None
        except InvalidOperation as exc:
            raise UnsafeExpression("not a number") from exc
        if number is not None and number.is_finite() and abs(number.as_tuple().exponent) <= MAX_DIGITS:
            return Fraction(number)
    else:
        whole = [_integer(arg) for arg in args]
        if len(whole) == 1 or (name == "Rational" and len(whole) == 2 and whole[1]):
            return Fraction(*whole)
    raise UnsafeExpression(f"not a number of ordinary size: {name}")
