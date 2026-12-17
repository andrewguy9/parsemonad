"""
Exercises examples/lexer_parser.py: a lexer and a parser as two grammars
joined by reparse, and the provenance that falls out of it.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

from parsemonad import start_of, children, select, force, format_error
from lexer_parser import Symbol, parse, parse_program, tokens_of, source_span


def test_lexer_keeps_every_character_as_a_token():
    src = '(f 1 "s") ; c'
    toks = tokens_of(src)
    assert [t.name for t in toks] == ["(", "symbol", "space", "number", "space", "string", ")", "space", "comment"]
    assert "".join(t.text() for t in toks) == src          # nothing dropped at the lexer
    assert [t.span for t in toks][:4] == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_token_values_are_built_by_the_lexer_rules():
    toks = tokens_of('x 1 2.5 "hi" -3')
    assert [force(t) for t in toks if t.name != "space"] == [Symbol("x"), 1, 2.5, "hi", -3]


def test_parse_builds_nested_lists_from_tokens():
    assert parse("(define (square x) (* x x))") == [
        [Symbol("define"), [Symbol("square"), Symbol("x")], [Symbol("*"), Symbol("x"), Symbol("x")]],
    ]
    assert parse("1 2 (3)") == [1, 2, [3]]
    assert parse("") == []
    assert parse("  ; only a comment\n") == []


def test_whitespace_and_comments_never_reach_the_parser():
    assert parse("( a\n  b ; comment\n  c )") == [[Symbol("a"), Symbol("b"), Symbol("c")]]


def test_parser_nodes_span_token_indices_and_tokens_span_the_source():
    src = "(a (b 12) c)"
    tree, _ = parse_program(start_of(src)).get_value()
    outer, inner = select(tree, "list")
    tokens = outer.store.data
    assert outer.span == (0, 8) and inner.span == (2, 6)          # token indices
    assert source_span(outer, tokens) == (0, 12)
    assert source_span(inner, tokens) == (3, 9) and src[3:9] == "(b 12)"
    twelve = select(tree, "number")[0]
    assert twelve.store.data is src and twelve.span == (6, 8)      # a token Node is over the source
    assert source_span(twelve, tokens) == (6, 8)


def test_a_lists_children_are_its_tokens_and_sublists():
    src = "(a (b) c)"
    tree, _ = parse_program(start_of(src)).get_value()
    outer = select(tree, "list")[0]
    assert [c.name for c in children(outer)] == ["(", "symbol", "list", "symbol", ")"]
    assert [c.text() for c in children(outer) if c.name != "list"] == ["(", "a", "c", ")"]


def test_unclosed_list_is_reported_at_the_end_of_the_last_token():
    src = "(square 12"
    r = parse_program(start_of(src))
    assert r.is_error()
    out = format_error(r.get_error(), src)
    assert "Failed to parse list" in out and "Unexpected end of input at line 1, column 11" in out


def test_stray_close_paren_is_reported_at_that_token():
    src = "(a)\n  )"
    r = parse_program(start_of(src))
    assert r.is_error()
    assert "line 2, column 3" in format_error(r.get_error(), src)


def test_lexer_errors_are_at_the_character():
    src = '(square "12)'
    r = parse_program(start_of(src))
    assert r.is_error()
    assert "line 1, column 9" in format_error(r.get_error(), src)
