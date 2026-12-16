import re

from parsemonad import (
    BoundedArray,
    BoundedString,
    ParseError,
    ParseResult,
    adapt,
    adapt_spanned,
    between,
    chain,
    either,
    eof,
    label,
    literal,
    match_one,
    one_or_more,
    optional,
    regex,
    sepby,
    spanned,
    start_of,
    uncurry,
    zero_or_more,
)


def run(parser, data):
    return parser(start_of(data)).get_value()


def test_literal_span_is_what_it_consumed():
    (v, span), rem = run(spanned(literal("ab")), "abc")
    assert v.slice() == "ab"
    assert span == (0, 2)
    assert rem.index == 2


def test_span_is_absolute_not_relative_to_start():
    (v, span), rem = run(chain(literal("xx"), spanned(literal("ab"))), "xxab")
    assert span[1] == (2, 4)


def test_span_covers_whole_match_even_when_value_is_a_group():
    # `regex(..., group=1)` returns a view of the group, but the parser
    # consumed the whole match: the Span is the whole match.
    p = spanned(regex(re.compile(r"# ([^\n]+)\n"), group=1))
    (v, span), rem = run(p, "# Title\nrest")
    assert v.slice() == "Title"
    assert (v.start, v.end) == (2, 7)
    assert span == (0, 8)
    assert rem.index == 8


def test_span_of_a_parser_that_consumes_nothing_is_empty():
    (v, span), rem = run(spanned(zero_or_more(literal("a"))), "bbb")
    assert v.slice() == []
    assert span == (0, 0)
    assert rem.index == 0


def test_span_of_optional_that_did_not_match_is_empty_at_position():
    p = chain(literal("x"), spanned(optional(literal("a"), lambda: None)))
    (_, (v, span)), rem = run(p, "xb")
    assert v is None
    assert span == (1, 1)


def test_span_of_eof_is_empty_at_end():
    (v, span), rem = run(chain(literal("ab"), spanned(eof)), "ab")
    assert span[1] == (2, 2)


def test_failure_is_passed_through_unchanged():
    inner = literal("a")
    p = spanned(inner)
    pos = start_of("b")
    got = p(pos)
    expected = inner(pos)
    assert got.is_error()
    assert got.get_error().offset == expected.get_error().offset
    assert got.get_error().error == expected.get_error().error
    assert got.remaining is pos


def test_span_over_one_or_more():
    (v, span), rem = run(spanned(one_or_more(literal("a"))), "aaab")
    assert [x.slice() for x in v.slice()] == ["a", "a", "a"]
    assert span == (0, 3)


def test_span_over_sepby_includes_separators():
    p = spanned(sepby(regex(re.compile(r"\d+")), literal(",")))
    (v, span), rem = run(p, "1,22,333;")
    assert [x.slice() for x in v.slice()] == ["1", "22", "333"]
    assert span == (0, 8)


def test_span_over_between_includes_delimiters():
    p = spanned(between(literal("("), regex(re.compile(r"[^)]*")), literal(")")))
    (v, span), rem = run(p, "(abc)!")
    assert v.slice() == "abc"
    assert span == (0, 5)


def test_span_over_either_is_the_branch_that_matched():
    p = spanned(either(literal("abc"), literal("a")))
    (v, span), rem = run(p, "ab")
    assert v.slice() == "a"
    assert span == (0, 1)


def test_spans_nest():
    # An outer span encloses the inner spans, which tile it.
    word = spanned(regex(re.compile(r"\w+")))
    p = spanned(sepby(word, literal(" ")))
    (words, outer), rem = run(p, "to be or")
    inner = [span for _, span in words.slice()]
    assert inner == [(0, 2), (3, 5), (6, 8)]
    assert outer == (0, 8)


def test_span_inside_label_and_adapt():
    p = label("num", adapt(lambda pair: (int(pair[0].slice()), pair[1]), spanned(regex(re.compile(r"\d+")))))
    (n, span), rem = run(p, "42x")
    assert (n, span) == (42, (0, 2))


def test_span_over_array_input():
    (v, span), rem = run(spanned(one_or_more(match_one)), [1, 2, 3])
    assert v.slice() == [1, 2, 3]
    assert span == (0, 3)


def test_span_slices_the_store_to_the_text_consumed():
    src = "key = value\n"
    p = spanned(chain(regex(re.compile(r"\w+")), regex(re.compile(r"\s*=\s*")), regex(re.compile(r"\w+"))))
    (_, (lo, hi)), rem = run(p, src)
    assert src[lo:hi] == "key = value"


def test_token_wrapper_span_includes_trailing_whitespace():
    ws = regex(re.compile(r"\s*"))

    def token(parser):
        return adapt(lambda pair: pair[0], chain(parser, ws))

    loose = spanned(token(literal("a")))
    tight = token(spanned(literal("a")))
    (_, loose_span), _ = run(loose, "a   b")
    (_, tight_span), _ = run(tight, "a   b")
    assert loose_span == (0, 4)
    assert tight_span == (0, 1)


def test_adapt_spanned_passes_value_and_span():
    seen = []

    def build(value, span):
        seen.append((value.slice(), span))
        return "built"

    v, rem = run(chain(literal("x"), adapt_spanned(build, literal("ab"))), "xab")
    assert v[1] == "built"
    assert seen == [("ab", (1, 3))]


def test_adapt_spanned_equals_adapt_uncurry_spanned():
    def build(value, span):
        return (value.slice(), span)

    a = adapt_spanned(build, literal("ab"))
    b = adapt(uncurry(build), spanned(literal("ab")))
    for data in ["ab", "abc"]:
        assert a(start_of(data)).get_value()[0] == b(start_of(data)).get_value()[0]


def test_adapt_spanned_passes_failure_through():
    p = adapt_spanned(lambda v, s: "never", literal("a"))
    r = p(start_of("b"))
    assert r.is_error()
    assert r.get_error().offset == (0, 1)
