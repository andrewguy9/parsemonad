"""
Exercises examples/json_spanned.py -- the JSON parser from
examples/json_parser.py ported so every value carries its span -- and
checks it against the original on the same inputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

import json_parser as plain
import json_spanned as sp
from parsemonad import start_of


def _parse(s: str):
    result = sp.parse_json(start_of(s))
    assert result.is_success(), result.get_error() if result.is_error() else None
    value, remaining = result.get_value()
    assert remaining.remaining_len() == 0, remaining
    return value


def _text(source: str, node: sp.Node) -> str:
    lo, hi = node.span
    return source[lo:hi]


DOCS = [
    'null', 'true', 'false', '"hello"', '[1,2,3]', '{"a":1,"b":2}',
    '  null  ', ' \n\t true \n', ' "hello world" ', '[1, 2, 3]', '[ 1,2 , 3 ]',
    '{"a": 1, "b": 2}', '{ "a" : 1 , "b" : [ 1 , 2 ] }', '[]', '{}', '[ ]', '{ }',
    '[[], {}, [[]]]',
    """
    {
      "a": 1,
      "b": [1, 2, 3],
      "c": {"d": null}
    }
    """,
]


def test_strip_agrees_with_the_original_parser():
    for doc in DOCS:
        assert sp.strip(_parse(doc)) == plain.parse_json(start_of(doc)).get_value()[0], doc


def test_errors_agree_with_the_original_parser():
    for doc in ["[1, 2,]", '{"a": 1,}', "nil", '{"a": 1, "b": tru}', "[1, 2, 3,]", '{"a" 1}', '"unterminated']:
        a = sp.parse_json(start_of(doc))
        b = plain.parse_json(start_of(doc))
        assert a.is_error() and b.is_error(), doc
        ea, eb = a.get_error(), b.get_error()
        while ea.cause is not None and eb.cause is not None:
            ea, eb = ea.cause, eb.cause
        assert ea.offset == eb.offset, doc


def test_scalar_spans_are_tight():
    for src, text in [('  null  ', 'null'), (' true\n', 'true'), ('\t42.5e1 ', '42.5e1'), (' "hi there" ', '"hi there"')]:
        assert _text(src, _parse(src)) == text


def test_string_span_includes_quotes_but_value_does_not():
    src = ' "hello" '
    n = _parse(src)
    assert n.value == "hello"
    assert _text(src, n) == '"hello"'


def test_list_span_is_from_bracket_to_bracket():
    src = '  [ 1 , 2 ,3 ]  '
    n = _parse(src)
    assert _text(src, n) == '[ 1 , 2 ,3 ]'
    assert [_text(src, x) for x in n.value] == ['1', '2', '3']


def test_object_spans_for_keys_and_values():
    src = '{ "a" : 1 , "b" : [ 1 , 2 ] }'
    n = _parse(src)
    assert _text(src, n) == src
    assert _text(src, sp.key_at(n, "a")) == '"a"'
    assert _text(src, sp.at(n, "a")) == '1'
    assert _text(src, sp.key_at(n, "b")) == '"b"'
    assert _text(src, sp.at(n, "b")) == '[ 1 , 2 ]'
    assert _text(src, sp.at(n, "b", 1)) == '2'


def test_empty_containers():
    assert _text('[ ]', _parse('[ ]')) == '[ ]'
    assert _text(' { } ', _parse(' { } ')) == '{ }'


def test_every_span_slices_to_text_the_plain_parser_accepts():
    """Each node's text, parsed on its own, gives that node's stripped value."""
    for doc in DOCS:
        root = _parse(doc)
        for n in sp.walk(root):
            text = _text(doc, n)
            assert plain.parse_json(start_of(text)).get_value()[0] == sp.strip(n), (doc, text)


def test_spans_are_nested_and_in_source_order():
    doc = '{"a": [1, {"b": 2}], "c": "d"}'
    root = _parse(doc)
    nodes = list(sp.walk(root))
    starts = [n.span[0] for n in nodes]
    assert starts == sorted(starts)
    lo, hi = root.span
    assert all(lo <= a and b <= hi for a, b in (n.span for n in nodes))
    inner = sp.at(root, "a", 1)
    assert _text(doc, inner) == '{"b": 2}'
    assert _text(doc, sp.at(inner, "b")) == '2'


def test_the_motivating_query():
    """Which '2' in the document is root["b"][1]? The one at its span, not the first."""
    doc = '{"a": 2, "b": [1, 2, 2]}'
    n = sp.at(_parse(doc), "b", 1)
    assert n.value == 2.0
    assert n.span == (doc.index("[1, 2") + 4, doc.index("[1, 2") + 5)
    assert doc[:n.span[0]] + "9" + doc[n.span[1]:] == '{"a": 2, "b": [1, 9, 2]}'
