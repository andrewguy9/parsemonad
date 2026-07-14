"""
A minimal, isolated analog of the real problem that motivated
get_context/with_context: examples/markdown_ast.py's bold ('**') and
italic ('*') spans share a delimiter prefix, and italic's own greedy
close-matching can consume straight through bold's closing '**' before
bold ever gets to check for it. This file reproduces the identical
ambiguity with weak('x')/strong('xx') delimiters and nothing else --
no code spans, links, or block grammar -- so the fix can be verified
without the rest of Markdown's grammar as noise.

Deliberately not a fix for every case: a run of 3+ delimiters
('xxxabcxxx', the analog of '***bold italic mix***') is a separate,
harder "which delimiter wins" precedence question that with_context
does not address -- see test_triple_run_is_a_separate_unsolved_problem.
"""
import pytest

from parsemonad import (
    ParseError, ParseResult, adapt, between, either, get_context, lazy,
    literal, regex, start_of, until, with_context, zero_or_more,
)
import re


class Weak:
    def __init__(self, children): self.children = children
    def __repr__(self): return f"Weak({self.children!r})"
    def __eq__(self, o): return isinstance(o, Weak) and self.children == o.children


class Strong:
    def __init__(self, children): self.children = children
    def __repr__(self): return f"Strong({self.children!r})"
    def __eq__(self, o): return isinstance(o, Strong) and self.children == o.children


class Text:
    def __init__(self, text): self.text = text
    def __repr__(self): return f"Text({self.text!r})"
    def __eq__(self, o): return isinstance(o, Text) and self.text == o.text


plain = adapt(lambda s: Text(s.slice()), regex(re.compile(r"[^x]+")))
stray = adapt(lambda s: Text(s.slice()), regex(re.compile(r".")))

weak_delim = literal("x")
strong_delim = literal("xx")

STRONG_ACTIVE = "strong_active"


def weak_delim_here(p):
    """
    A single 'x' -- unless a `strong` scope is active AND the two
    characters here are actually 'xx' (strong's own close). In that
    case this position belongs to strong, not to weak, so weak must
    yield rather than greedily claiming the first 'x' as its own.
    """
    if get_context() == STRONG_ACTIVE and strong_delim(p).is_success():
        return ParseResult(ParseError("yield to enclosing strong", (p.index, len(p.store))), p)
    return weak_delim(p)


def make_atom():
    return either(strong, weak, plain, stray)
atom = lazy(make_atom)

weak = adapt(
    lambda ba: Weak(ba.slice()),
    between(weak_delim_here, until(weak_delim_here, atom), weak_delim_here),
)

strong_content = with_context(STRONG_ACTIVE, until(strong_delim, atom))
strong = adapt(lambda ba: Strong(ba.slice()), between(strong_delim, strong_content, strong_delim))

parse_all = adapt(lambda ba: ba.slice(), zero_or_more(atom))


def parse(s: str):
    result = parse_all(start_of(s))
    value, remaining = result.get_value()
    assert remaining.remaining_len() == 0, f"left over: {s[remaining.index:]!r}"
    return value


def test_simple_weak():
    assert parse("xax") == [Weak([Text("a")])]


def test_simple_strong():
    assert parse("xxaxx") == [Strong([Text("a")])]


def test_weak_nested_inside_strong():
    assert parse("xxaxbxcxx") == [Strong([Text("a"), Weak([Text("b")]), Text("c")])]


def test_bare_overrun_without_context_is_the_bug_being_fixed():
    """
    Without with_context, atom() on the content right after a strong
    open ('xabcxx') greedily parses a Weak that steals the first half
    of strong's closing 'xx', consuming only 5 of 6 characters. This
    documents the bug get_context/with_context exists to fix -- run
    against the unguarded weak_delim (not weak_delim_here) directly.
    """
    unguarded_weak = adapt(
        lambda ba: Weak(ba.slice()),
        between(weak_delim, until(weak_delim, atom), weak_delim),
    )
    unguarded_atom = either(strong, unguarded_weak, plain, stray)
    result = unguarded_atom(start_of("xabcxx"))
    assert result.is_success()
    value, remaining = result.get_value()
    assert value == Weak([Text("abc")])
    assert remaining.index == 5  # overran into what should be strong's own 'xx'


def test_with_context_prevents_the_overrun():
    """
    The same content, but with STRONG_ACTIVE context pushed (as strong's
    own content parser does): weak_delim_here now refuses to open here,
    since the single 'x' is actually the first half of the enclosing
    strong's closing 'xx'.
    """
    wrapped = with_context(STRONG_ACTIVE, atom)
    result = wrapped(start_of("xabcxx"))
    assert result.is_error()


def test_unterminated_weak_inside_strong_is_a_real_error():
    """
    A strong span whose nested weak never properly closes (the only 'x'
    left is strong's own close, which weak_delim_here now correctly
    refuses) is a genuine syntax error, not something to paper over --
    parse_all propagates it rather than silently falling back to stray
    text, since strong's failure here reflects real consumed progress.
    """
    with pytest.raises(ValueError):
        parse("xxaxbcxx")


def test_triple_run_is_a_separate_unsolved_problem():
    """
    'xxxabcxxx' -- three delimiters on each side, the analog of
    '***bold italic mix***' -- still doesn't resolve to a sensible
    nesting. This is a distinct "which delimiter wins, outside-in or
    inside-out" precedence question, not the overrun bug with_context
    fixes; documented here as a known, separate limitation rather than
    silently passing or being mistaken for proof the fix is incomplete.
    """
    with pytest.raises(ValueError):
        parse("xxxabcxxx")
