import re
from io import StringIO
from unittest.mock import patch

from parsemonad import (
    adapt,
    chain,
    either,
    eof,
    format_error,
    format_result,
    label,
    literal,
    regex,
    repl,
    start_of,
)


def _simple_parser():
    """A tiny grammar: 'a' or 'b', repeated at least once, nothing else."""
    letter = either(literal("a"), literal("b"))
    return label("a run of a/b", adapt(lambda parts: parts[0], chain(letter, eof)))


def test_format_result_success():
    parser = _simple_parser()
    assert format_result(parser, "a") == "BoundedStr 0:1 'a...'"


def test_format_result_failure_single_frame():
    parser = _simple_parser()
    formatted = format_result(parser, "x")
    assert "Failed to parse a run of a/b" in formatted
    assert "at line 1, column 1" in formatted
    assert formatted.splitlines()[-2] == "x"
    assert formatted.splitlines()[-1] == "^"


def test_format_error_multi_frame():
    inner = literal("a")
    labeled_inner = label("inner", inner)
    labeled_outer = label("outer", labeled_inner)
    result = labeled_outer(start_of("x"))
    assert result.is_error()
    formatted = format_error(result.get_error(), "x")
    lines = formatted.splitlines()
    assert lines[0] == "Failed to parse outer"
    assert lines[1] == '  caused by: Failed to parse inner'
    assert lines[2] == '  caused by: Expected "a" at line 1, column 1'


def test_format_error_caret_position():
    """format_error's caret must land under the real failure offset, not column 0, for a failure partway through a larger source."""
    from parsemonad import Position, Store

    parser = regex(re.compile(r"\d+"))
    p = Position(Store("abcXYZ"), 3)
    result = parser(p)
    assert result.is_error()
    formatted = format_error(result.get_error(), "abcXYZ")
    lines = formatted.splitlines()
    assert lines[-2] == "abcXYZ"
    assert lines[-1] == "   ^^^"  # 3 spaces, then a caret under "XYZ" (offset 3 to 6).


def test_format_result_on_json_example():
    """format_result works correctly against a real, recursive grammar (examples/json_parser.py), not just the tiny grammars above."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    from json_parser import parse_json

    assert format_result(parse_json, '{"a":1,"b":[1,2,3]}') == "{'a': 1.0, 'b': [1.0, 2.0, 3.0]}"

    formatted = format_result(parse_json, "[1, 2, 3,]")
    assert "Failed to parse JSON" in formatted
    assert "Failed to parse list" in formatted
    assert formatted.splitlines()[-2] == "[1, 2, 3,]"
    assert formatted.splitlines()[-1] == "         ^"


def test_repl_parses_lines_until_quit():
    parser = _simple_parser()
    inputs = iter(["a", "x", ":q"])
    with patch("builtins.input", lambda _prompt: next(inputs)):
        buf = StringIO()
        with patch("sys.stdout", buf):
            repl(parser)
    output = buf.getvalue()
    assert "BoundedStr 0:1 'a...'" in output
    assert "Failed to parse a run of a/b" in output


def test_repl_skips_blank_lines():
    parser = _simple_parser()
    inputs = iter(["", "  ", "a", ":quit"])
    calls = []

    def fake_input(_prompt):
        v = next(inputs)
        calls.append(v)
        return v
    with patch("builtins.input", fake_input):
        buf = StringIO()
        with patch("sys.stdout", buf):
            repl(parser)
    # Blank/whitespace-only lines are read but produce no parse attempt --
    # only "a" should show up as a formatted result.
    output = buf.getvalue()
    assert output.count("BoundedStr") == 1


def test_repl_stops_on_eof():
    parser = _simple_parser()
    def raise_eof(_prompt):
        raise EOFError
    with patch("builtins.input", raise_eof):
        buf = StringIO()
        with patch("sys.stdout", buf):
            repl(parser)  # must return, not hang or raise.
