from parsemonad import (
    ParseError, ParseResult, get_context, literal, start_of, with_context,
)


def test_get_context_default_is_none():
    assert get_context() is None


def test_get_context_custom_default():
    assert get_context("fallback") == "fallback"


def test_with_context_sets_context_for_inner_parser():
    seen = []

    def probe(p):
        seen.append(get_context())
        return literal("x")(p)

    wrapped = with_context("ctx-value", probe)
    wrapped(start_of("x"))
    assert seen == ["ctx-value"]


def test_context_restored_after_success():
    def probe(p):
        return literal("x")(p)

    with_context("ctx-value", probe)(start_of("x"))
    assert get_context() is None


def test_context_restored_after_failure():
    def always_fails(p):
        return ParseResult(ParseError("nope", (p.index, len(p.store))), p)

    with_context("ctx-value", always_fails)(start_of("x"))
    assert get_context() is None


def test_nested_contexts_stack_and_unwind():
    seen = []

    def inner_probe(p):
        seen.append(("inner", get_context()))
        return literal("x")(p)

    def outer_probe(p):
        seen.append(("outer-before", get_context()))
        result = with_context("inner-ctx", inner_probe)(p)
        seen.append(("outer-after", get_context()))
        return result

    with_context("outer-ctx", outer_probe)(start_of("x"))
    assert seen == [
        ("outer-before", "outer-ctx"),
        ("inner", "inner-ctx"),
        ("outer-after", "outer-ctx"),
    ]
    assert get_context() is None


def test_context_visible_only_within_with_context_scope():
    """A parser run outside any with_context must not see a stale context from an earlier, unrelated parse."""
    def probe(p):
        return get_context()

    with_context("scoped", lambda p: ParseResult(get_context(), p))(start_of("x"))
    assert probe(start_of("x")) is None
