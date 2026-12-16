"""
The JSON parser from json_parser.py, ported so every value remembers
where it came from.

Same grammar, same whitespace handling, same errors. The difference is
that each rule's builder is wrapped with `adapt_spanned` instead of
`adapt`, so it receives the Span of source the rule consumed along with
the value, and records both in a `Node`. Nothing about *how* the input is
parsed changes; compare the two files side by side to see the delta.

Two decisions worth noticing:

  * `spanned` sits *inside* `tok`, not outside it. `tok` consumes the
    whitespace after a token, so a Span taken outside it would include
    that whitespace. For the composite rules (list, object, string) this
    means the closing delimiter is matched tightly by `literal` and the
    trailing whitespace is skipped by a `tok` wrapped around the whole
    rule.

  * Spans are the parser's only concession to provenance. What to do with
    them -- `strip` back to plain values, `at` to find the Node behind a
    path, or anything more elaborate -- is ordinary code over the tree,
    written here as plain functions that know nothing about parsing.

Run this file directly to see where each part of a document came from:

    python3 examples/json_spanned.py
"""
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Union

from parsemonad import (
    ParseResult, Position, Span, adapt, adapt_spanned, chain, either, eof,
    format_result, label, lazy, literal, many_till, regex, sepby,
)


@dataclass(frozen=True)
class Node:
    """A JSON value and the [start, end) range of source it was parsed from."""
    value: 'JsonValue'
    span: Span


@dataclass(frozen=True)
class Object:
    """The members of a JSON object as (key Node, value Node) pairs, so keys have spans too."""
    members: List[Tuple[Node, Node]]


# A Node's `value` is a Python value whose children, if any, are Nodes:
# lists hold Nodes, and objects hold an Object of Node pairs.
JsonValue = Union[None, bool, float, str, List[Node], Object]


def token(skip: Callable, parser: Callable) -> Callable:
    """Runs `parser`, then discards whatever `skip` matches afterward."""
    return adapt(lambda pair: pair[0], chain(parser, skip))


ws = regex(re.compile(r"\s*"))


def tok(parser: Callable) -> Callable:
    return token(ws, parser)


def node(build: Callable) -> Callable:
    """A builder for adapt_spanned: `build` makes the value, Node adds the span."""
    return lambda value, span: Node(build(value), span)


json_null = tok(adapt_spanned(node(lambda _: None), literal("null")))
json_true = tok(adapt_spanned(node(lambda _: True), literal("true")))
json_false = tok(adapt_spanned(node(lambda _: False), literal("false")))
json_boolean = either(json_true, json_false)

json_number = tok(adapt_spanned(
    node(lambda s: float(s.slice())),
    regex(re.compile(r'-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?')),
))

json_string_body = regex(re.compile(r'(?:[^"\\]+|\\.)*'))  # TODO: handle JSON string escapes.
# The span of a string includes its quotes: that is what the rule consumed.
json_string = tok(label("string", adapt_spanned(
    node(lambda t: "".join(chunk.slice() for chunk in t[1][0].slice())),
    chain(literal('"'), many_till(json_string_body, literal('"'))))))


def make_json_value() -> Callable[[Position[str]], ParseResult[Node, str]]:
    return label("a JSON value", either(
        json_null, json_boolean, json_number, json_string, json_list, json_object,
    ))
json_value = lazy(make_json_value)

json_list = tok(label("list", adapt_spanned(
    node(lambda t: t[1].slice()),
    chain(tok(literal("[")), sepby(json_value, tok(literal(","))), literal("]")))))

json_object_kv = adapt(lambda kv: (kv[0], kv[2]), chain(json_string, tok(literal(":")), json_value))
json_object = tok(label("object", adapt_spanned(
    node(lambda t: Object(t[1].slice())),
    chain(tok(literal("{")), sepby(json_object_kv, tok(literal(","))), literal("}")))))

parse_json = label("JSON", adapt(lambda parts: parts[1], chain(ws, json_value, eof)))


# Plain functions over the tree. Neither knows anything about parsing.

def strip(n: Node):
    """The plain Python value, spans dropped: what json_parser.py would have returned."""
    v = n.value
    if isinstance(v, Object):
        return {strip(k): strip(val) for k, val in v.members}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def at(n: Node, *path: Union[str, int]) -> Node:
    """The Node at a key/index path, e.g. at(root, "b", 1) for root["b"][1]."""
    for step in path:
        if isinstance(step, int):
            n = n.value[step]
        else:
            n = next(val for k, val in n.value.members if k.value == step)
    return n


def key_at(n: Node, key: str) -> Node:
    """The Node for a key itself (not its value) in an object, for its span."""
    return next(k for k, _ in n.value.members if k.value == key)


def walk(n: Node):
    """Every Node in the tree, in source order."""
    yield n
    v = n.value
    if isinstance(v, Object):
        for k, val in v.members:
            yield from walk(k)
            yield from walk(val)
    elif isinstance(v, list):
        for x in v:
            yield from walk(x)


if __name__ == "__main__":
    from parsemonad import start_of
    source = '{\n  "a": 1,\n  "b": [1, 2, 3],\n  "c": {"d": null}\n}'
    root, _ = parse_json(start_of(source)).get_value()
    for n in walk(root):
        lo, hi = n.span
        print(f"{lo:3}:{hi:<3} {source[lo:hi]!r}")
    print()
    print("strip(root) ==", strip(root))
    print('at(root, "b", 1) ->', at(root, "b", 1))
    print()
    print(format_result(parse_json, "[1, 2, 3,]"))
