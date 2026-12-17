import re

import pytest

from parsemonad import (
    BoundedString,
    Position,
    Store,
    adapt,
    between,
    chain,
    chainl,
    chainl1,
    chainr,
    chainr1,
    either,
    entire,
    eof,
    label,
    literal,
    made_progress,
    one_or_more,
    optional,
    regex,
    sepby,
    sepby1,
    start_of,
    many_till,
    until,
    zero_or_more,
)


def test_chain():
    test_str = start_of("123 abc")
    integer_parse = regex(re.compile(r"\d+"))
    whitespace_parse = regex(re.compile(r"\s+"))
    parser = chain(integer_parse, whitespace_parse)
    result = parser(test_str)
    assert result.is_success()
    (int_value, whitespace_value), remaining = result.get_value()
    assert (int_value.slice(), whitespace_value.slice()) == ("123", " ")
    assert remaining.index == 4


def test_either():
    parse_hello = literal("hello")
    parse_integer = regex(re.compile(r"\d+"))
    either_parser = either(parse_hello, parse_integer)

    test_str1 = start_of("hello world")
    result1 = either_parser(test_str1)
    assert result1.is_success()
    value1, remaining = result1.get_value()
    assert value1.slice() == "hello"
    assert value1.start == 0
    assert value1.end == 5
    assert remaining.index == 5

    test_str2 = start_of("123 abc")
    result2 = either_parser(test_str2)
    assert result2.is_success()
    value2, remaining = result2.get_value()
    assert value2.slice() == "123"
    assert remaining.index == 3

    test_str3 = start_of("foo bar")
    result3 = either_parser(test_str3)
    assert result3.is_error()


def test_entire():
    integer_parse = regex(re.compile(r"\d+"))
    total_int = entire(integer_parse)
    test_str1 = start_of("123")
    result1 = total_int(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == "123"
    assert remaining1.remaining_len() == 0

    test_str2 = start_of("123abc")
    result2 = total_int(test_str2)
    assert result2.is_error()


def test_eof():
    test_str1 = start_of("")
    result1 = eof(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1 is None
    assert remaining1.remaining_len() == 0

    test_str2 = start_of("abc")
    result2 = eof(test_str2)
    assert result2.is_error()
    err2 = result2.get_error()
    assert err2.offset == (0, 3)

    # eof's offset is absolute, tracking where in the *original* backing
    # string the leftover input starts -- not relative to the leftover itself.
    test_str3 = Position(Store("xx123"), 2)
    result3 = eof(test_str3)
    assert result3.is_error()
    err3 = result3.get_error()
    assert err3.offset == (2, 5)


def test_zero_or_more():
    parse_a = literal("a")
    parse_as = zero_or_more(parse_a)

    test_str1 = start_of("aaabbb")
    result1 = parse_as(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert list(map(lambda bs: bs.slice(), value1.slice())) == ["a", "a", "a"]
    assert remaining1.index == 3

    test_str2 = start_of("bbb")
    result2 = parse_as(test_str2)
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert len(value2) == 0
    assert remaining2.index == 0

    test_str3 = start_of("")
    result3 = parse_as(test_str3)
    assert result3.is_success()
    value3, remaining3 = result3.get_value()
    assert len(value3) == 0
    assert remaining3.remaining_len() == 0

    test_str4 = start_of("aaaaa")
    result4 = parse_as(test_str4)
    assert result4.is_success()
    value4, remaining4 = result4.get_value()
    assert list(map(lambda bs: bs.slice(), value4.slice())) == ["a"] * 5
    assert remaining4.remaining_len() == 0

    # A wrapped parser that commits partway (via chain) and then fails
    # must propagate as zero_or_more's own failure, not be silently
    # treated as "no more elements" -- this is the made_progress-driven
    # decision. See test_zero_or_more_label for the same case through a
    # label() wrapper -- the shape that most easily hides a bug in a
    # naive implementation (see made_progress's docstring).
    committed_ab = chain(literal("a"), literal("b"))
    zom_committed = zero_or_more(committed_ab)
    result5 = zom_committed(start_of("abax"))
    assert result5.is_error(), result5
    err5 = result5.get_error()
    assert err5.error == 'Expected "b"'


def test_one_or_more():
    parse_a = literal("a")
    parse_as = one_or_more(parse_a)

    test_str1 = start_of("aaabbb")
    result1 = parse_as(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert list(map(lambda bs: bs.slice(), value1.slice())) == ["a"] * 3
    assert remaining1.index == 3

    test_str2 = start_of("bbb")
    result2 = parse_as(test_str2)
    assert result2.is_error()

    test_str3 = start_of("")
    result3 = parse_as(test_str3)
    assert result3.is_error()

    test_str4 = start_of("aaaaa")
    result4 = parse_as(test_str4)
    assert result4.is_success()
    value4, remaining4 = result4.get_value()
    assert list(map(lambda bs: bs.slice(), value4.slice())) == ["a"] * 5
    assert remaining4.remaining_len() == 0


def test_optional():
    parse_hello = literal("hello")

    def bottom_hello() -> BoundedString:
        return BoundedString("default")
    optional_hello = optional(parse_hello, bottom_hello)

    test_str1 = start_of("hello world")
    result1 = optional_hello(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == "hello"
    assert remaining1.index == 5

    test_str2 = start_of("goodbye world")
    result2 = optional_hello(test_str2)
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert value2.slice() == "default"
    assert remaining2.index == 0

    # A wrapped parser that commits partway (via chain) and then fails
    # must propagate as optional's own failure, not be swallowed as
    # "absent". See test_optional_label for the same case through a
    # label() wrapper.
    committed_ab = chain(literal("a"), literal("b"))

    def bottom_ab():
        default = BoundedString("default")
        return (default, default)
    optional_ab = optional(committed_ab, bottom_ab)
    result3 = optional_ab(start_of("ac"))
    assert result3.is_error(), result3
    assert result3.get_error().error == 'Expected "b"'


def test_label():
    parse_hello = literal("hello")
    labeled = label("greeting", parse_hello)

    test_str1 = start_of("hello world")
    result1 = labeled(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == "hello"
    assert remaining1.index == 5

    test_str2 = start_of("goodbye")
    result2 = labeled(test_str2)
    assert result2.is_error()
    err2 = result2.get_error()
    assert err2.error == "Failed to parse greeting"
    assert err2.cause is not None
    assert err2.cause.error == 'Expected "hello"'
    assert err2.cause.cause is None

    # Nested labels build a multi-frame stack, innermost cause first.
    outer = label("outer", label("inner", parse_hello))
    result3 = outer(test_str2)
    assert result3.is_error()
    err3 = result3.get_error()
    assert err3.error == "Failed to parse outer"
    assert err3.cause.error == "Failed to parse inner"
    assert err3.cause.cause.error == 'Expected "hello"'


def test_zero_or_more_label():
    """
    Regression case: label's own offset is where LABEL started, not where
    the wrapped parser's failure actually reached, so made_progress must
    walk to the deepest cause -- exercised here through zero_or_more, not
    just either.
    """
    committed_ab = chain(literal("a"), literal("b"))
    labeled_zom = label("abs", zero_or_more(committed_ab))
    result = labeled_zom(start_of("abax"))
    assert result.is_error(), result
    err = result.get_error()
    assert err.error == "Failed to parse abs"
    assert err.cause is not None and err.cause.error == 'Expected "b"'


def test_optional_label():
    """Same regression case as test_zero_or_more_label, through optional()."""
    committed_ab = chain(literal("a"), literal("b"))

    def bottom_ab() -> BoundedString:
        return BoundedString("default")
    labeled_optional = label("ab", optional(committed_ab, bottom_ab))
    result = labeled_optional(start_of("ac"))
    assert result.is_error(), result
    err = result.get_error()
    assert err.error == "Failed to parse ab"
    assert err.cause is not None and err.cause.error == 'Expected "b"'


def test_many_till():
    parse_a = literal("a")
    parse_close = literal("]")

    # Elements up to the closer; the closer is consumed and returned.
    parse_char = regex(re.compile(r"[^\]]"))
    body = many_till(parse_char, parse_close)
    (chars, close), remaining = body(start_of("abc]x")).get_value()
    assert [c.slice() for c in chars.slice()] == ["a", "b", "c"]
    assert close.slice() == "]"
    assert remaining.index == 4

    # Closer immediately: zero elements.
    (chars, close), remaining = body(start_of("]")).get_value()
    assert len(chars) == 0
    assert remaining.index == 1

    # The closer is tried first, so an element parser that would also
    # match it never swallows it.
    anything = regex(re.compile(r"."))
    (chars, _), remaining = many_till(anything, parse_close)(start_of("a]b]")).get_value()
    assert [c.slice() for c in chars.slice()] == ["a"]
    assert remaining.index == 2

    # No quiet stop: an element failure before the closer is a real error.
    result = many_till(parse_a, parse_close)(start_of("ab]"))
    assert result.is_error()
    assert result.get_error().error == 'Expected "a"'
    assert result.get_error().offset[0] == 1

    # A closer that fails after consuming input propagates, as from either.
    double_close = chain(literal("]"), literal("]"))
    result = many_till(parse_a, double_close)(start_of("a]x"))
    assert result.is_error()
    assert result.get_error().error == 'Expected "]"'
    assert result.get_error().offset[0] == 2

    # Closer never appears and the element can't make progress: a real
    # failure, not an infinite loop.
    empty_ok = literal("")
    result = many_till(empty_ok, parse_close)(start_of("xyz"))
    assert result.is_error()
    assert result.get_error().error == "Made no progress before end of input"


def test_bracketed_separated_list_is_chain_sepby_close():
    """The paper's `bracket open (p sepby sep) close`, which replaces until + between."""
    parse_a = literal("a")
    parse_list = chain(literal("["), sepby(parse_a, literal(",")), literal("]"))

    (_, items, _), remaining = parse_list(start_of("[a,a]")).get_value()
    assert [x.slice() for x in items.slice()] == ["a", "a"]
    assert remaining.index == 5

    (_, items, _), remaining = parse_list(start_of("[]")).get_value()
    assert len(items) == 0

    # Trailing separator: the element after a matched separator is
    # mandatory, so this is a real failure at the "]" -- not a silent end.
    result = parse_list(start_of("[a,]"))
    assert result.is_error()
    assert result.get_error().error == 'Expected "a"'
    assert result.get_error().offset[0] == 3

    # Malformed element after a valid separator: same.
    result = parse_list(start_of("[a,b]"))
    assert result.is_error()
    assert result.get_error().error == 'Expected "a"'
    assert result.get_error().offset[0] == 3

    # Missing separator: the sequence ends quietly and the closer fails
    # where the list could not continue.
    result = parse_list(start_of("[a a]"))
    assert result.is_error()
    assert result.get_error().error == 'Expected "]"'
    assert result.get_error().offset[0] == 2


def test_until_is_deprecated_but_still_works():
    with pytest.warns(DeprecationWarning, match="many_till"):
        parse_as = until(literal("]"), literal("a"), literal(","))
    value, remaining = parse_as(start_of("a,a]")).get_value()
    assert len(value) == 2
    assert remaining.index == 3  # terminator peeked, not consumed: the old behaviour


def test_made_progress():
    """
    Validates `made_progress` against the exact cases that originally
    motivated tracking backtrackability at all: a trailing separator
    followed by garbage, and an unterminated quoted string.
    """
    parse_a = literal("a")
    parse_comma = literal(",")
    parse_close = literal("]")
    list_body = sepby(parse_a, parse_comma)

    # Trailing comma followed by garbage: comma matched (progress), then
    # the element parser fails.
    start = start_of("a,]")
    result = list_body(start)
    assert result.is_error()
    err = result.get_error()
    assert made_progress(start, err) == True

    # No comma at all, just an immediate mismatch: no progress.
    start2 = start_of("xyz")
    result2 = parse_a(start2)
    assert result2.is_error()
    err2 = result2.get_error()
    assert made_progress(start2, err2) == False

    # Unterminated string: the open quote matches (progress), the body
    # matches greedily, and the closing quote fails to find anything.
    open_q = literal('"')
    body = regex(re.compile(r'[^"]*'))
    close_q = literal('"')
    quoted_string = chain(open_q, body, close_q)

    start3 = start_of('"unterminated')
    result3 = quoted_string(start3)
    assert result3.is_error()
    err3 = result3.get_error()
    assert made_progress(start3, err3) == True

    # A string that never even opens: fails immediately, no progress made.
    start4 = start_of("not a string")
    result4 = quoted_string(start4)
    assert result4.is_error()
    err4 = result4.get_error()
    assert made_progress(start4, err4) == False

    # label()-wrapped failure: label's own offset is where LABEL started
    # (always <= start.index for an enclosing caller), not where the
    # wrapped parser's failure actually reached -- reading err.offset
    # directly instead of walking to the deepest cause would wrongly
    # report "no progress" here even though the comma clearly matched.
    labeled_list = label("list", list_body)
    start5 = start_of("a,]")
    result5 = labeled_list(start5)
    assert result5.is_error()
    err5 = result5.get_error()
    assert err5.error == "Failed to parse list"
    assert err5.offset == (0, 3)  # label's own starting position, not the real failure point.
    assert made_progress(start5, err5) == True


def test_between():
    parse_open = literal("(")
    parse_close = literal(")")
    parse_a = literal("a")
    parse_between = between(parse_open, parse_a, parse_close)

    test_str1 = start_of("(a)")
    result1 = parse_between(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == "a"
    assert remaining1.remaining_len() == 0

    test_str2 = start_of("(b)")
    result2 = parse_between(test_str2)
    assert result2.is_error()

    test_str3 = start_of("a)")
    result3 = parse_between(test_str3)
    assert result3.is_error()

    test_str4 = start_of("(a")
    result4 = parse_between(test_str4)
    assert result4.is_error()

    test_str5 = start_of("(aa)")
    result5 = parse_between(test_str5)
    assert result5.is_error()

    test_str6 = start_of("()")
    result6 = parse_between(test_str6)
    assert result6.is_error()


def _int_literal():
    return adapt(lambda s: int(s.slice()), regex(re.compile(r"\d+")))


def test_sepby1():
    nat = _int_literal()
    comma = literal(",")
    parser = sepby1(nat, comma)

    result1 = parser(start_of("1,2,3"))
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == [1, 2, 3]
    assert remaining1.remaining_len() == 0

    # A single element, no separator, is still a valid (length-1) sequence.
    result2 = parser(start_of("42"))
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert value2.slice() == [42]
    assert remaining2.remaining_len() == 0

    # Trailing content after the last clean separator+element pair is left
    # unconsumed, not swallowed or errored on.
    result3 = parser(start_of("1,2,3-rest"))
    assert result3.is_success()
    value3, remaining3 = result3.get_value()
    assert value3.slice() == [1, 2, 3]
    assert remaining3.index == 5

    # No element at all: sepby1 fails (it requires at least one).
    result4 = parser(start_of("nope"))
    assert result4.is_error()

    # A trailing separator with nothing valid after it is a real,
    # propagated error -- not a silent "the list ended before the comma"
    # the way a naive implementation might treat it.
    result5 = parser(start_of("1,2,"))
    assert result5.is_error()
    assert made_progress(start_of("1,2,"), result5.get_error())


def test_sepby():
    nat = _int_literal()
    comma = literal(",")
    parser = sepby(nat, comma)

    result1 = parser(start_of("1,2,3"))
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == [1, 2, 3]
    assert remaining1.remaining_len() == 0

    # Unlike sepby1, zero elements succeeds with an empty result.
    result2 = parser(start_of("nope"))
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert len(value2) == 0
    assert remaining2.index == 0


def test_sepby1_between():
    """Matches Hutton & Meijer's `ints` example (sec 4.2): a bracketed, comma-separated list of integers."""
    nat = _int_literal()
    ints = between(literal("["), sepby1(nat, literal(",")), literal("]"))

    result = ints(start_of("[1,42,17]"))
    assert result.is_success()
    value, remaining = result.get_value()
    assert value.slice() == [1, 42, 17]
    assert remaining.remaining_len() == 0

    assert ints(start_of("[]")).is_error()  # sepby1 requires at least one element.


def test_chainl1():
    """Matches Hutton & Meijer's left-associative `expr` example (sec 4.3)."""
    nat = _int_literal()
    addop = either(
        adapt(lambda _: (lambda a, b: a + b), literal("+")),
        adapt(lambda _: (lambda a, b: a - b), literal("-")),
    )
    expr = chainl1(nat, addop)

    result1 = expr(start_of("1+2-3"))
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1 == 0  # (1+2)-3, left-associative.
    assert remaining1.remaining_len() == 0

    result2 = expr(start_of("1-2-3"))
    value2, _ = result2.get_value()
    assert value2 == -4  # (1-2)-3, not 1-(2-3) = 2.

    # A single operand with no operator is still valid.
    result3 = expr(start_of("42"))
    value3, _ = result3.get_value()
    assert value3 == 42

    # No operand at all: chainl1 fails (it requires at least one).
    assert expr(start_of("+1")).is_error()

    # Operator matches, but the operand that must follow is malformed: a
    # real, propagated error pointing at the malformed operand -- not a
    # silent "the expression ended before the +".
    result4 = expr(start_of("1+2+x"))
    assert result4.is_error()
    err4 = result4.get_error()
    assert "did not match" in err4.error
    assert err4.offset[0] == 4  # points at 'x', not at the start of the expression.


def test_chainl():
    nat = _int_literal()
    addop = adapt(lambda _: (lambda a, b: a + b), literal("+"))
    expr = chainl(nat, addop, 0)

    result1 = expr(start_of("1+2+3"))
    value1, _ = result1.get_value()
    assert value1 == 6

    # No operand at all: chainl returns the default instead of failing.
    result2 = expr(start_of("abc"))
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert value2 == 0
    assert remaining2.index == 0


def test_chainr1():
    """Right-associativity, e.g. exponentiation: 2^3^2 = 2^(3^2) = 512, not (2^3)^2 = 64."""
    nat = _int_literal()
    expop = adapt(lambda _: (lambda a, b: a ** b), literal("^"))
    expr = chainr1(nat, expop)

    result1 = expr(start_of("2^3^2"))
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1 == 512
    assert remaining1.remaining_len() == 0

    result2 = expr(start_of("4^2"))
    value2, _ = result2.get_value()
    assert value2 == 16

    result3 = expr(start_of("7"))
    value3, _ = result3.get_value()
    assert value3 == 7

    assert expr(start_of("^2")).is_error()

    # Operator matches, but the operand that must follow is malformed:
    # propagates as a real error.
    result4 = expr(start_of("2^3^x"))
    assert result4.is_error()
    err4 = result4.get_error()
    assert "did not match" in err4.error


def test_chainr():
    nat = _int_literal()
    expop = adapt(lambda _: (lambda a, b: a ** b), literal("^"))
    expr = chainr(nat, expop, 1)

    result1 = expr(start_of("2^3^2"))
    value1, _ = result1.get_value()
    assert value1 == 512

    result2 = expr(start_of("abc"))
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert value2 == 1
    assert remaining2.index == 0


def test_zero_width_separator_commits_to_nothing():
    """
    Hutton & Meijer: `sepby1 p (return ()) == many1 p`, and likewise a
    zero-width operator in chainl1/chainr1 is no operator at all. Every
    step is judged by whether it consumed input, so a separator or
    operator that matched nothing has committed to nothing, and the
    element that "follows" it failing just means the sequence is over.
    (An earlier version gated on "the separator succeeded" instead, which
    made these combinators unable to succeed on any input with such a
    separator: see the README's design notes.)
    """
    nat = _int_literal()
    letter = regex(re.compile(r"[a-z]"))
    zero_width_op = adapt(lambda _: (lambda a, b: a + b), literal(""))
    zero_width_sep = literal("")

    r1 = chainl1(nat, zero_width_op)(start_of("1x"))
    assert r1.is_success(), r1
    assert r1.get_value()[0] == 1 and r1.get_value()[1].index == 1

    r2 = chainr1(nat, zero_width_op)(start_of("1x"))
    assert r2.is_success(), r2
    assert r2.get_value()[0] == 1 and r2.get_value()[1].index == 1

    r3 = sepby1(nat, zero_width_sep)(start_of("1x"))
    assert r3.is_success(), r3
    assert r3.get_value()[0].slice() == [1]

    # sepby1 p (return ()) == many1 p, on inputs with several elements
    for src in ["abc", "ab1", "a", ""]:
        a = sepby1(letter, zero_width_sep)(start_of(src))
        b = one_or_more(letter)(start_of(src))
        assert a.is_success() == b.is_success(), src
        if a.is_success():
            assert [x.slice() for x in a.get_value()[0].slice()] == [x.slice() for x in b.get_value()[0].slice()]
            assert a.get_value()[1].index == b.get_value()[1].index

    # An optional separator (zero-width when absent) is usable, and a
    # trailing separator still commits once it has consumed input.
    opt_comma = regex(re.compile(r",?"))
    r4 = sepby1(nat, opt_comma)(start_of("1,2 3"))
    assert r4.is_success()
    assert r4.get_value()[0].slice() == [1, 2]
    r5 = sepby1(nat, opt_comma)(start_of("1,2,"))
    assert r5.is_error()
    assert r5.get_error().offset[0] == 4
