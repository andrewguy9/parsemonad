"""
A whitespace-tolerant JSON parser, built entirely from parsemonad's
existing combinators.

parsemonad has no built-in notion of whitespace (see the README's
"Whitespace, comments, and other lexical noise" section) -- it stays
equally usable for binary formats, fixed-width records, or anything else
where "skip insignificant bytes" doesn't mean "skip spaces." This example
shows the caller-defined `token` pattern that closes the gap for a text
grammar: every token-level parser (a literal punctuation character, a
number, a string delimiter) is wrapped so it also consumes any trailing
whitespace, so ordinary formatted JSON with spaces, tabs, and newlines
between tokens parses the same as compact JSON.

Run this file directly to see it parse a formatted JSON document and
print a couple of well-placed errors on malformed input:

    python3 examples/json_parser.py
"""
import re
from typing import Callable, Dict, List, Union
from parsemonad import (
    BoundedString, ParseResult, Position, adapt, between, chain, either, eof,
    label, lazy, literal, offset_to_location, regex, start_of, until,
)


def token(skip: Callable, parser: Callable) -> Callable:
    """Runs `parser`, then discards whatever `skip` matches afterward."""
    return adapt(lambda pair: pair[0], chain(parser, skip))


ws = regex(re.compile(r"\s*"))


def tok(parser: Callable) -> Callable:
    """Shorthand for `token(ws, parser)` -- the whitespace skipper every token-level parser below uses."""
    return token(ws, parser)


json_null = tok(adapt(lambda _: None, literal("null")))
json_true = tok(adapt(lambda _: True, literal("true")))
json_false = tok(adapt(lambda _: False, literal("false")))
json_boolean = either(json_true, json_false)

json_number = tok(adapt(
    lambda s: float(s.slice()),
    regex(re.compile(r'-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?')),
))

json_string_open = tok(literal('"'))
json_string_body = regex(re.compile(r'(?:[^"\\]+|\\.)*'))  # TODO: handle JSON string escapes.
json_string_close = tok(literal('"'))
json_string = label("string", between(
    json_string_open,
    adapt(lambda ba: "".join(chunk.slice() for chunk in ba.slice()),
          until(json_string_close, json_string_body)),
    json_string_close))

# Explicit forward declaration for recursive types.
JsonValue = Union[None, bool, float, str, List['JsonValue'], Dict[str, 'JsonValue']]
def make_json_value() -> Callable[[Position[str]], ParseResult[JsonValue, str]]:
    return label("a JSON value", either(
        json_null, json_boolean, json_number, json_string, json_list, json_object,
    ))
json_value = lazy(make_json_value)

json_list_elems = until(tok(literal("]")), json_value, tok(literal(",")))
json_list = label("list", adapt(lambda ba: ba.slice(),
                  between(tok(literal("[")), json_list_elems, tok(literal("]")))))

json_object_kv = adapt(lambda kv: (kv[0], kv[2]), chain(json_string, tok(literal(":")), json_value))
json_object_elems = adapt(lambda kvs: dict(kvs.slice()), until(tok(literal("}")), json_object_kv, tok(literal(","))))
json_object = label("object", between(tok(literal("{")), json_object_elems, tok(literal("}"))))

# Skip any leading whitespace once at the top, since tok() only handles
# whitespace *after* each token; eof requires all input (including any
# trailing whitespace already consumed by the last token) to be gone.
parse_json = label("JSON", adapt(lambda parts: parts[1], chain(ws, json_value, eof)))


def print_result(source: str) -> None:
    """
    Parses `source` as JSON and prints either the resulting value or the
    full ParseError.cause stack, outermost frame first, down to the
    innermost/most specific cause, with a source-line caret under the
    deepest frame's offset.
    """
    result = parse_json(start_of(source))
    if result.is_success():
        value, _ = result.get_value()
        print(repr(value))
        return

    frames = []
    e = result.get_error()
    while e is not None:
        frames.append(e)
        e = e.cause
    deepest = frames[-1]

    for i, frame in enumerate(frames):
        prefix = "" if i == 0 else "  caused by: "
        if frame is deepest:
            line, col = offset_to_location(BoundedString(source), frame.offset[0])
            print(f"{prefix}{frame.error} at line {line}, column {col}")
        else:
            print(f"{prefix}{frame.error}")

    lo, hi = deepest.offset
    print(source)
    print((" " * lo) + ("^" * max(1, hi - lo)))


if __name__ == "__main__":
    print_result("""
{
  "a": 1,
  "b": [1, 2, 3],
  "c": {"d": null}
}
""".strip())
    print()
    print_result("[1, 2, 3,]")
    print()
    print_result('{"a": 1, "b": tru}')
