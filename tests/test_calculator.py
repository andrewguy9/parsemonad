"""
Exercises examples/calculator.py -- the arithmetic parser that produces
an executable thunk instead of an AST -- to make sure precedence,
associativity, and the +/- unary-vs-binary disambiguation keep working
as parsemonad's own combinators evolve.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from calculator import evaluate, parse_calc
from parsemonad import start_of


def _fails(s: str):
    result = parse_calc(start_of(s))
    assert result.is_error(), result.get_value() if result.is_success() else None


def test_basic_arithmetic():
    assert evaluate("2 + 3") == 5.0
    assert evaluate("10 - 4") == 6.0
    assert evaluate("3 * 4") == 12.0
    assert evaluate("10 / 2") == 5.0


def test_precedence():
    assert evaluate("2 + 3 * 4") == 14.0
    assert evaluate("2 * 3 + 4") == 10.0
    assert evaluate("10 - 2 * 3") == 4.0


def test_left_associativity():
    assert evaluate("10 - 2 - 3") == 5.0  # (10 - 2) - 3, not 10 - (2 - 3)
    assert evaluate("100 / 10 / 2") == 5.0  # (100 / 10) / 2, not 100 / (10 / 2)


def test_parens_override_precedence():
    assert evaluate("(2 + 3) * 4") == 20.0
    assert evaluate("2 * (3 + 4)") == 14.0
    assert evaluate("((1 + 2) * (3 + 4))") == 21.0


def test_unary_minus():
    assert evaluate("-5") == -5.0
    assert evaluate("--5") == 5.0
    assert evaluate("---5") == -5.0
    assert evaluate("-(2 + 3)") == -5.0


def test_unary_minus_binds_tighter_than_binary_operators():
    assert evaluate("3 * -5") == -15.0
    assert evaluate("-5 * 2") == -10.0
    assert evaluate("-2 + 3") == 1.0
    assert evaluate("3 - -2") == 5.0


def test_whitespace_tolerant():
    assert evaluate("2+3") == 5.0
    assert evaluate("  2   +   3  ") == 5.0
    assert evaluate("2\t+\n3") == 5.0


def test_decimal_numbers():
    assert evaluate("1.5 + 2.5") == 4.0
    assert evaluate("0.1 + 0.2") == 0.30000000000000004


def test_parses_into_a_callable_thunk():
    """parse_calc's value is the thunk itself -- calling it is a separate step from parsing."""
    result = parse_calc(start_of("2 + 3"))
    assert result.is_success()
    thunk, remaining = result.get_value()
    assert callable(thunk)
    assert remaining.remaining_len() == 0
    assert thunk() == 5.0
    assert thunk() == 5.0  # calling twice doesn't consume/mutate anything


def test_malformed_input_fails():
    _fails("2 +")
    _fails("* 3")
    _fails("(2 + 3")
    _fails("2 + 3)")
    _fails("")
    _fails("2 + 3 garbage")


def test_error_offset_points_at_failure():
    source = "2 + "
    result = parse_calc(start_of(source))
    assert result.is_error()
    e = result.get_error()
    while e.cause is not None:
        e = e.cause
    lo, hi = e.offset
    assert lo == len(source)
