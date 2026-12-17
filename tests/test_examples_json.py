"""
Exercises examples/json_parser.py -- the whitespace-tolerant JSON parser
example -- to make sure it keeps working as parsemonad's own combinators
evolve.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from json_parser import parse_json
from parsemonad import start_of


def _parse(s: str):
    result = parse_json(start_of(s))
    assert result.is_success(), result.get_error() if result.is_error() else None
    value, remaining = result.get_value()
    assert remaining.remaining_len() == 0, remaining
    return value


def _fails(s: str):
    result = parse_json(start_of(s))
    assert result.is_error(), result.get_value() if result.is_success() else None


def test_compact_json_still_works():
    """The whitespace-tolerant grammar must not regress the original compact-JSON behavior."""
    assert _parse('null') is None
    assert _parse('true') is True
    assert _parse('false') is False
    assert _parse('"hello"') == "hello"
    assert _parse('[1,2,3]') == [1.0, 2.0, 3.0]
    assert _parse('{"a":1,"b":2}') == {"a": 1.0, "b": 2.0}


def test_whitespace_tolerant():
    assert _parse('  null  ') is None
    assert _parse(' \n\t true \n') is True
    assert _parse(' "hello world" ') == "hello world"
    assert _parse('[1, 2, 3]') == [1.0, 2.0, 3.0]
    assert _parse('[ 1,2 , 3 ]') == [1.0, 2.0, 3.0]
    assert _parse('{"a": 1, "b": 2}') == {"a": 1.0, "b": 2.0}
    assert _parse('{ "a" : 1 , "b" : [ 1 , 2 ] }') == {"a": 1.0, "b": [1.0, 2.0]}


def test_multiline_document():
    doc = """
    {
      "a": 1,
      "b": [1, 2, 3],
      "c": {"d": null}
    }
    """
    assert _parse(doc) == {"a": 1.0, "b": [1.0, 2.0, 3.0], "c": {"d": None}}


def test_errors_still_detected_with_whitespace():
    _fails("[1, 2,]")
    _fails('{"a": 1,}')
    _fails("nil")
    _fails('{"a": 1, "b": tru}')


def test_error_offset_accounts_for_whitespace():
    """
    The deepest error frame's offset must point at the real malformed
    token's position in the *original* source, not be thrown off by the
    whitespace token() consumes along the way.
    """
    source = "[1, 2, 3,]"
    result = parse_json(start_of(source))
    assert result.is_error()
    e = result.get_error()
    while e.cause is not None:
        e = e.cause
    lo, hi = e.offset
    assert source[lo:hi] == "]"
