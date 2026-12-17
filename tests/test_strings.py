import re

from parsemonad import BoundedString, literal, offset_to_location, regex, start_of


def test_offset_to_location():
    bs = BoundedString("abc\ndef\nghi")
    assert offset_to_location(bs, 0) == (1, 1)
    assert offset_to_location(bs, 2) == (1, 3)
    assert offset_to_location(bs, 3) == (1, 4)  # the "\n" itself is the last column of its line.
    assert offset_to_location(bs, 4) == (2, 1)  # right after the first "\n" starts line 2.
    assert offset_to_location(bs, 6) == (2, 3)
    assert offset_to_location(bs, 8) == (3, 1)
    assert offset_to_location(bs, 11) == (3, 4)  # one past the end is allowed (e.g. end-of-input errors).


def test_literal():
    parse_exact_hello = literal("hello")

    test1_str = start_of("hello world, how are you?")
    result1 = parse_exact_hello(test1_str)
    assert result1.is_success()
    value1, remaining1 = result1.get_value()
    assert value1.slice() == "hello"
    assert value1.start == 0
    assert value1.end == 5
    assert remaining1.index == 5

    test2_str = start_of("goodbye world")
    result2 = parse_exact_hello(test2_str)
    assert result2.is_error()


def test_regex():
    test_str = start_of("123 abc")
    integer_parse = regex(re.compile(r"\d+"))
    result = integer_parse(test_str)
    assert result.is_success()
    value, remaining = result.get_value()
    assert value.slice() == "123"
    assert remaining.index == 3

    result2 = integer_parse(start_of("abc"))
    assert result2.is_error()
