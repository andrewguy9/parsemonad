"""
Exercises examples/markdown_ast.py -- the Markdown-to-AST parser, one
grammar over the file -- to make sure headers, paragraphs, nested
bullet lists, and inline spans keep working as parsemonad's own
combinators evolve.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from markdown_ast import (
    BlockQuote, Bold, BulletList, Code, Header, Italic, Link, ListItem,
    Paragraph, Text, parse_inline_text, parse_markdown,
)


def test_header_levels():
    assert parse_markdown("# Title")[0] == Header(1, [Text("Title")])
    assert parse_markdown("###### Deep")[0] == Header(6, [Text("Deep")])


def test_paragraph():
    assert parse_markdown("just a paragraph")[0] == Paragraph([Text("just a paragraph")])


def test_multiline_paragraph_joins_with_spaces():
    doc = "line one\nline two"
    assert parse_markdown(doc)[0] == Paragraph([Text("line one line two")])


def test_blank_lines_separate_blocks():
    doc = "# Title\n\nA paragraph.\n"
    blocks = parse_markdown(doc)
    assert blocks == [Header(1, [Text("Title")]), Paragraph([Text("A paragraph.")])]


def test_flat_bullet_list():
    doc = "- first\n- second\n- third"
    blocks = parse_markdown(doc)
    assert len(blocks) == 1
    assert isinstance(blocks[0], BulletList)
    assert [item.children for item in blocks[0].items] == [
        [Text("first")], [Text("second")], [Text("third")],
    ]
    assert all(item.sublist is None for item in blocks[0].items)


def test_nested_bullet_list():
    doc = "- first\n- second\n  - nested\n  - another nested\n- third"
    blocks = parse_markdown(doc)
    assert len(blocks) == 1
    top = blocks[0]
    assert isinstance(top, BulletList)
    assert len(top.items) == 3
    assert top.items[0].sublist is None
    assert top.items[2].sublist is None
    nested = top.items[1].sublist
    assert isinstance(nested, BulletList)
    assert [item.children for item in nested.items] == [
        [Text("nested")], [Text("another nested")],
    ]


def test_full_document():
    doc = (
        "# Title\n"
        "\n"
        "Some **bold** and *italic* text, with a [link](http://example.com) and `code`.\n"
        "\n"
        "- first item\n"
        "- second item\n"
        "  - nested item\n"
        "- third item\n"
        "\n"
        "## Subsection\n"
        "\n"
        "Another paragraph here.\n"
    )
    blocks = parse_markdown(doc)
    assert blocks[0] == Header(1, [Text("Title")])
    assert isinstance(blocks[1], Paragraph)
    assert isinstance(blocks[2], BulletList)
    assert blocks[3] == Header(2, [Text("Subsection")])
    assert blocks[4] == Paragraph([Text("Another paragraph here.")])


def test_bold_across_a_soft_break():
    assert parse_markdown("**bold\nacross lines**\n")[0] == Paragraph([Bold([Text("bold across lines")])])


def test_paragraph_does_not_start_on_a_bullet_at_an_odd_indent():
    import pytest
    with pytest.raises(AssertionError, match="Failed to parse document"):
        parse_markdown("- a\n  - b\n - c\n")


def test_inline_bold_and_italic():
    assert parse_inline_text("**bold**") == [Bold([Text("bold")])]
    assert parse_inline_text("*italic*") == [Italic([Text("italic")])]


def test_inline_nested_emphasis():
    assert parse_inline_text("**bold with *italic* inside**") == [
        Bold([Text("bold with "), Italic([Text("italic")]), Text(" inside")]),
    ]


def test_inline_code_span():
    assert parse_inline_text("some `code` here") == [
        Text("some "), Code("code"), Text(" here"),
    ]


def test_inline_link():
    assert parse_inline_text("a [link](http://example.com) here") == [
        Text("a "), Link([Text("link")], "http://example.com"), Text(" here"),
    ]


def test_inline_unterminated_bold_degrades_to_literal_stars():
    """
    An unterminated `**` must not be misread as an empty Italic span
    (opening on the first `*`, closing on the immediately-adjacent
    second `*`) -- it should fall through to literal text instead.
    """
    result = parse_inline_text("this is **unterminated bold")
    assert Italic([]) not in result
    assert result == [
        Text("this is "), Text("*"), Text("*"), Text("unterminated bold"),
    ]


def test_inline_stray_delimiters_dont_crash():
    assert parse_inline_text("a ] stray bracket") == [
        Text("a "), Text("]"), Text(" stray bracket"),
    ]
    assert parse_inline_text("unmatched * star") == [
        Text("unmatched "), Text("*"), Text(" star"),
    ]


def test_inline_bold_stops_at_its_own_close():
    """
    A sanity check that bold's content search actually reaches its own
    closing `**` rather than overrunning past it -- the positive case
    for the delimiter-overrun problem investigated (and, for this
    grammar, found already handled by italic_delim's local lookahead
    rather than needing get_context/with_context -- see the module
    docstring's "Known limitation" note).
    """
    assert parse_inline_text("**bold**") == [Bold([Text("bold")])]
    assert parse_inline_text("**bold** and more") == [
        Bold([Text("bold")]), Text(" and more"),
    ]


def test_inline_single_stray_star_inside_bold_is_a_known_bug():
    """
    KNOWN BUG, not yet fixed: an unambiguous bold span containing a
    single stray `*` (not a real italic pair) fails to parse as Bold at
    all. `**a*b**` should arguably be `Bold([Text("a*b")])` (the stray
    `*` is just a literal character, since it has no matching partner
    inside the span), but instead `bold` fails outright -- italic opens
    on the lone `*`, can never find a legal close of its own (the
    trailing `**` is correctly refused as italic's close, since it's
    followed by another `*`), and that failure -- having made real
    progress -- propagates past bold instead of falling back to
    treating the `*` as plain text. This documents the actual current
    output so a future fix changes this test deliberately, not by
    surprise.
    """
    assert parse_inline_text("**a*b**") == [
        Text("*"), Italic([Text("a")]), Text("b"), Text("*"), Text("*"),
    ]


def test_inline_triple_star_is_the_documented_known_limitation():
    """
    KNOWN LIMITATION, documented in the module docstring: three
    identical adjacent delimiters (`***text***`) do not parse as
    Bold(Italic(...)) the way real CommonMark renders them
    (<em><strong>text</strong></em>). This is a distinct, harder
    "which delimiter wins" precedence question, not the overrun bug --
    kept as an explicit test of current (wrong) behavior so a future
    change to the grammar doesn't silently alter it either way without
    a test noticing.
    """
    result = parse_inline_text("***bold italic mix***")
    assert result != [Bold([Italic([Text("bold italic mix")])])]
    assert result == [
        Text("*"), Bold([Text("bold italic mix")]), Text("*"),
    ]


def test_inline_empty_string():
    assert parse_inline_text("") == []


def test_block_quote_holds_a_document():
    doc = "> # Title\n> Some **bold**\n> - one\n> - two\n"
    assert parse_markdown(doc) == [BlockQuote([
        Header(1, [Text("Title")]),
        Paragraph([Text("Some "), Bold([Text("bold")])]),
        BulletList([ListItem([Text("one")]), ListItem([Text("two")])]),
    ])]


def test_block_quote_interrupts_a_paragraph_and_nests():
    doc = "para\n> quoted\n> > deeper\n"
    assert parse_markdown(doc) == [
        Paragraph([Text("para")]),
        BlockQuote([Paragraph([Text("quoted")]), BlockQuote([Paragraph([Text("deeper")])])]),
    ]


def test_inline_span_across_quoted_lines():
    # The bold crosses a line of the quote; the inline grammar never sees the prefixes.
    assert parse_markdown("> **a\n> b**\n") == [BlockQuote([Paragraph([Bold([Text("a b")])])])]
