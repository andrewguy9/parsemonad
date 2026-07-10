import re

from parsemonad import (
    BoundedString,
    Position,
    Store,
    between,
    chain,
    either,
    entire,
    eof,
    label,
    literal,
    made_progress,
    one_or_more,
    optional,
    regex,
    start_of,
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


def test_until():
    parse_a = literal("a")
    parse_comma = literal(",")
    parse_close = literal("]")
    parse_as = until(parse_close, parse_a, parse_comma)

    test_str1 = start_of("a,a]")
    result1 = parse_as(test_str1)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert list(map(lambda bs: bs.slice(), value1.slice())) == ["a"] * 2
    assert remaining1.index == 3  # terminator peeked, not consumed.

    test_str2 = start_of("]")
    result2 = parse_as(test_str2)
    assert result2.is_success()
    value2, remaining2 = result2.get_value()
    assert len(value2) == 0
    assert remaining2.index == 0

    # Trailing separator with nothing after it: a real failure -- not a
    # silent "list is over."
    test_str3 = start_of("a,]")
    result3 = parse_as(test_str3)
    assert result3.is_error()
    err3 = result3.get_error()
    assert err3.error == 'Expected "a"'

    # Malformed element after a valid separator: also a real failure.
    test_str4 = start_of("a,b]")
    result4 = parse_as(test_str4)
    assert result4.is_error()
    assert result4.get_error().error == 'Expected "a"'

    # No separator: repeatedly matches element_parser with nothing between
    # attempts, until the terminator shows up. This is the shape a string
    # body needs -- "characters until a closing quote" has no separator.
    parse_char = regex(re.compile(r"[^\]]"))
    parse_no_sep = until(parse_close, parse_char)

    test_str5 = start_of("abc]")
    result5 = parse_no_sep(test_str5)
    assert result5.is_success()
    value5, remaining5 = result5.get_value()
    assert list(map(lambda bs: bs.slice(), value5.slice())) == ["a", "b", "c"]
    assert remaining5.index == 3

    # Terminator never appears and the element parser can't make further
    # progress at end of input: a real failure, not an infinite loop.
    empty_ok = literal("")  # always succeeds, consumes nothing.
    stuck = until(parse_close, empty_ok)
    result6 = stuck(start_of("xyz"))
    assert result6.is_error()
    assert result6.get_error().error == "Made no progress before end of input"


def test_made_progress():
    """
    Validates `made_progress` against the exact cases that originally
    motivated tracking backtrackability at all: a trailing separator
    followed by garbage, and an unterminated quoted string.
    """
    parse_a = literal("a")
    parse_comma = literal(",")
    parse_close = literal("]")
    list_body = until(parse_close, parse_a, parse_comma)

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
