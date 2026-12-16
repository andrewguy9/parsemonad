"""
The JSON parser from json_parser.py, ported so every value remembers
where it came from.

Same grammar, same whitespace handling, same errors. Each rule goes
through `rule(build, parser)`, which is `adapt_spanned` plus the
whitespace skip: the builder gets the value, and the result is wrapped in
a `Node` carrying the span the rule consumed. Nothing about *how* the
input is parsed changes; compare the two files side by side to see the
delta.

Two decisions worth noticing:

  * The span is taken *inside* the whitespace skip, so spans are tight.
    For the composite rules (list, object, string) that means the closing
    delimiter is matched by a bare `literal`, with `rule` skipping the
    whitespace after it, while the opening delimiter and the separators
    skip the whitespace after themselves with `tok`.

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
    format_result, label, lazy, literal, many_till, regex, sepby, uncurry,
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


ws = regex(re.compile(r"\s*"))


def tok(parser: Callable) -> Callable:
    """Runs `parser`, then skips the whitespace after it."""
    return adapt(lambda pair: pair[0], chain(parser, ws))


def rule(build: Callable, parser: Callable, name: str = None) -> Callable:
    """
    One grammar rule: `parser`, then trailing whitespace, with `build`
    applied to the value and the result wrapped in a Node carrying the
    span `parser` consumed. The whitespace skip is outside the span, so
    spans are tight. `name` adds a `label` frame to errors.
    """
    spanned_rule = adapt_spanned(lambda value, span: Node(build(value), span), parser)
    return tok(label(name, spanned_rule) if name else spanned_rule)


json_null = rule(lambda _: None, literal("null"))
json_true = rule(lambda _: True, literal("true"))
json_false = rule(lambda _: False, literal("false"))
json_boolean = either(json_true, json_false)

json_number = rule(
    lambda s: float(s.slice()),
    regex(re.compile(r'-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?')),
)

# A string's span includes its quotes: that is what the rule consumed.
json_string_body = regex(re.compile(r'(?:[^"\\]+|\\.)*'))  # TODO: handle JSON string escapes.
json_string = rule(
    uncurry(lambda _open, body: "".join(chunk.slice() for chunk in body[0].slice())),
    chain(literal('"'), many_till(json_string_body, literal('"'))),
    name="string",
)


def make_json_value() -> Callable[[Position[str]], ParseResult[Node, str]]:
    return label("a JSON value", either(
        json_null, json_boolean, json_number, json_string, json_list, json_object,
    ))
json_value = lazy(make_json_value)

# Hutton & Meijer's `bracket open (p sepby sep) close`. The opening bracket
# and the commas skip the whitespace after them with tok(); the closing
# bracket is matched tightly, and `rule` skips the whitespace after it.
json_list = rule(
    uncurry(lambda _open, items, _close: items.slice()),
    chain(tok(literal("[")), sepby(json_value, tok(literal(","))), literal("]")),
    name="list",
)

json_member = adapt(uncurry(lambda key, _colon, value: (key, value)),
                    chain(json_string, tok(literal(":")), json_value))
json_object = rule(
    uncurry(lambda _open, members, _close: Object(members.slice())),
    chain(tok(literal("{")), sepby(json_member, tok(literal(","))), literal("}")),
    name="object",
)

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
