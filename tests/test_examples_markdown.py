"""
Exercises examples/markdown_ast.py -- the two-layer (block + inline)
Markdown-to-AST parser -- to make sure headers, paragraphs, nested
bullet lists, and inline spans keep working as parsemonad's own
combinators evolve.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from markdown_ast import (
    Bold, BulletList, Code, Header, Italic, Link, ListItem, Paragraph,
    Text, parse_inline_text, parse_markdown,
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


def test_inline_empty_string():
    assert parse_inline_text("") == []
