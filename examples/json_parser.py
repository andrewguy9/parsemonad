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

Error formatting and the interactive REPL below are `parsemonad.format_result`
and `parsemonad.repl` -- this file doesn't hand-roll either; see those
functions' docstrings for what they do generically, for any grammar.

Run this file directly to see it parse a formatted JSON document and
print a couple of well-placed errors on malformed input:

    python3 examples/json_parser.py

Or pass `--repl` to get an interactive prompt instead:

    python3 examples/json_parser.py --repl
"""
import re
from typing import Callable, Dict, List, Union
from parsemonad import (
    ParseResult, Position, adapt, chain, either, eof, format_result, label,
    lazy, literal, many_till, regex, repl, sepby,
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

# The quotes are matched tightly and the whitespace after the string is
# skipped by the tok() around the whole rule: a tok() on the opening quote
# would skip whitespace *inside* the string.
json_string_body = regex(re.compile(r'(?:[^"\\]+|\\.)*'))  # TODO: handle JSON string escapes.
json_string = tok(label("string", adapt(
    lambda t: "".join(chunk.slice() for chunk in t[1][0].slice()),
    chain(literal('"'), many_till(json_string_body, literal('"'))))))

# Explicit forward declaration for recursive types.
JsonValue = Union[None, bool, float, str, List['JsonValue'], Dict[str, 'JsonValue']]
def make_json_value() -> Callable[[Position[str]], ParseResult[JsonValue, str]]:
    return label("a JSON value", either(
        json_null, json_boolean, json_number, json_string, json_list, json_object,
    ))
json_value = lazy(make_json_value)

# Hutton & Meijer's `bracket open (p sepby sep) close`: the closer is named
# once, and fails at the first position the list could not continue from.
json_list = label("list", adapt(lambda t: t[1].slice(),
                  chain(tok(literal("[")), sepby(json_value, tok(literal(","))), tok(literal("]")))))

json_object_kv = label("member", adapt(lambda kv: (kv[0], kv[2]), chain(json_string, tok(literal(":")), json_value)))
json_object = label("object", adapt(lambda t: dict(t[1].slice()),
                    chain(tok(literal("{")), sepby(json_object_kv, tok(literal(","))), tok(literal("}")))))

# Skip any leading whitespace once at the top, since tok() only handles
# whitespace *after* each token; eof requires all input (including any
# trailing whitespace already consumed by the last token) to be gone.
parse_json = label("JSON", adapt(lambda parts: parts[1], chain(ws, json_value, eof)))


def print_result(source: str) -> None:
    """Prints `format_result(parse_json, source)` -- see that function's docstring."""
    print(format_result(parse_json, source))


if __name__ == "__main__":
    import sys
    if "--repl" in sys.argv:
        repl(parse_json, prompt="json> ")
    else:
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
