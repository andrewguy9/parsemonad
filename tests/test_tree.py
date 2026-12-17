"""
The raw result of a parse is a tree of Nodes. These tests cover looking at
it without forcing it: names, spans, text, and navigation by label.
"""
import re
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

from parsemonad import (
    Node, ParseError, start_of, adapt, label, chain, either, entire, literal, regex,
    zero_or_more, sepby, reparse, matches, force, children, walk, select, format_error,
    source_span, kind, Reparsed,
)
import json_parser
import markdown_ast as md


def _parse(parser, text):
    r = parser(start_of(text))
    assert not r.is_error(), r.get_error()
    return r.get_tree()[0]


# -- Node itself -----------------------------------------------------------

def test_adapt_returns_a_node_with_span_and_text():
    n = _parse(adapt(lambda v: int(v.slice()), regex(re.compile(r"\d+"))), "42")
    assert isinstance(n, Node)
    assert n.span == (0, 2)
    assert n.text() == "42"
    assert n.names == () and n.name is None
    assert force(n) == 42


def test_force_is_cached_and_builder_runs_once():
    calls = []
    def build(v):
        calls.append(v)
        return int(v.slice())
    n = _parse(adapt(build, regex(re.compile(r"\d+"))), "7")
    assert calls == []
    assert force(n) == 7 and force(n) == 7
    assert len(calls) == 1


def test_label_names_the_node_it_wraps_and_stacks():
    n = _parse(label("outer", label("inner", adapt(lambda v: int(v.slice()), regex(re.compile(r"\d+"))))), "5")
    assert n.names == ("inner", "outer")
    assert n.name == "inner"
    assert repr(n) == "Node(inner/outer 0:1)"


def test_label_over_either_is_one_node_with_both_names():
    num = label("number", adapt(lambda v: int(v.slice()), regex(re.compile(r"\d+"))))
    word = label("word", adapt(lambda v: v.slice().upper(), regex(re.compile(r"[a-z]+"))))
    value = label("value", either(num, word))
    assert _parse(value, "12").names == ("number", "value")
    assert _parse(value, "ab").names == ("word", "value")


def test_label_on_a_non_node_value_makes_an_identity_node():
    n = _parse(label("digits", regex(re.compile(r"\d+"))), "99")
    assert isinstance(n, Node) and n.names == ("digits",)
    assert force(n).slice() == "99"


# -- navigation ------------------------------------------------------------

def test_children_looks_through_unlabelled_plumbing():
    item = label("item", adapt(lambda v: int(v.slice()), regex(re.compile(r"\d+"))))
    # Two unlabelled adapts between the list and its items: one around the
    # separated sequence, one around the whole bracketed rule.
    items = adapt(lambda arr: arr.slice(), sepby(item, literal(",")))
    lst = label("list", adapt(lambda t: t[1], chain(literal("["), items, literal("]"))))
    n = _parse(lst, "[1,2,3]")
    assert [c.name for c in children(n)] == ["item", "item", "item"]
    assert [c.text() for c in children(n)] == ["1", "2", "3"]
    assert force(n) == [1, 2, 3]


def test_unlabelled_rules_are_not_in_the_labelled_tree():
    item = adapt(lambda v: int(v.slice()), regex(re.compile(r"\d+")))                 # no label
    lst = label("list", adapt(lambda arr: arr.slice(), sepby(item, literal(","))))
    n = _parse(lst, "1,2")
    assert children(n) == []
    assert force(n) == [1, 2]


def test_walk_is_depth_first_in_source_order():
    src = '{"a": [1, 2], "b": 3}'
    tree = _parse(json_parser.parse_json, src)
    assert [n.text() for n in walk(tree)] == [
        src, src, '"a": [1, 2]', '"a"', '[1, 2]', '1', '2', '"b": 3', '"b"', '3',
    ]


def test_select_matches_descendants_by_name_path():
    src = '{"a": 2, "b": [1, 2, 2], "c": {"d": null}}'
    tree = _parse(json_parser.parse_json, src)
    assert [n.text() for n in select(tree, "string")] == ['"a"', '"b"', '"c"', '"d"']
    assert [n.text() for n in select(tree, "object", "object", "string")] == ['"d"']
    assert [n.text() for n in select(tree, "list", "a JSON value")] == ["1", "2", "2"]
    # a path step is a descendant match, so it does not need to be a child
    assert [n.text() for n in select(tree, "object", "a JSON value")] == [
        "2", "[1, 2, 2]", "1", "2", "2", '{"d": null}', "null"]


def test_select_matches_any_of_a_nodes_names_and_excludes_the_start():
    src = '[1]'
    tree = _parse(json_parser.parse_json, src)
    lst = select(tree, "list")[0]
    assert lst.names == ("list", "a JSON value")
    assert select(tree, "a JSON value")[0] is lst
    assert select(lst, "list") == []           # descendants only, like XPath's .//


def test_select_does_not_repeat_a_node_reachable_two_ways():
    src = '{"a": {"b": 1}}'
    tree = _parse(json_parser.parse_json, src)
    # The inner object is a descendant of both "object" matches.
    assert [n.text() for n in select(tree, "object", "member")] == ['"a": {"b": 1}', '"b": 1']


# -- the tasks the tree is for ---------------------------------------------

def test_json_edit_by_span_without_touching_the_grammar():
    src = '{"a": 2, "b": [1, 2, 2], "c": {"d": null}}'
    tree = _parse(json_parser.parse_json, src)
    members = {force(k): v for k, v in map(children, select(tree, "member"))}
    two = children(members["b"])[1]
    assert two.text() == "2" and two.span == (18, 19)
    assert src[:two.span[0]] + "9" + src[two.span[1]:] == '{"a": 2, "b": [1, 9, 2], "c": {"d": null}}'
    assert force(tree) == {"a": 2.0, "b": [1.0, 2.0, 2.0], "c": {"d": None}}


def test_markdown_bold_spans_skip_the_one_inside_code():
    text = "Some **bold** and *italic* text, with `**bold**` as code and **bold** again."
    tree = _parse(md.parse_inline, text)
    bolds = select(tree, "bold span")
    assert [b.span for b in bolds] == [(5, 13), (61, 69)]
    last = bolds[-1]
    assert text[:last.span[0]] + "**strong**" + text[last.span[1]:] == \
        "Some **bold** and *italic* text, with `**bold**` as code and **strong** again."
    assert force(tree)[-2] == md.Bold([md.Text("bold")])


# -- reparse: two stages in one tree ---------------------------------------

def _word_list():
    word = label("word", adapt(lambda v: v.slice().upper(), regex(re.compile(r"[a-z]+"))))
    words = adapt(lambda arr: arr.slice(), sepby(word, literal(" ")))
    # Outer stage: a quoted line. Inner stage: the words inside the quotes.
    quoted = label("quoted", adapt(
        lambda t: t[1],
        reparse(lambda m: m.slice()[1:-1], entire(words), regex(re.compile(r'"[^"]*"'))),
    ))
    return quoted


def test_reparse_gives_outer_and_inner_values_and_forces_through():
    n = _parse(_word_list(), '"ab cd"')
    outer, inner = n.value          # raw: the outer match and the inner Node
    assert outer.slice() == '"ab cd"' and isinstance(inner, Node)
    assert force(n) == ["AB", "CD"]


def test_reparse_inner_nodes_sit_under_the_outer_node_with_their_own_store():
    n = _parse(_word_list(), '"ab cd"')
    words = children(n)
    assert [w.name for w in words] == ["word", "word"]
    assert [w.span for w in words] == [(0, 2), (3, 5)]          # coordinates of the derived text
    assert words[0].store is not n.store and words[0].store.data == "ab cd"
    assert [w.text() for w in words] == ["ab", "cd"]
    assert n.span == (0, 7) and n.text() == '"ab cd"'


def test_reparse_inner_failure_is_rebased_to_the_outer_start_keeping_frames():
    src = 'xx "ab 12"'
    r = chain(literal("xx "), _word_list())(start_of(src))
    assert r.is_error()
    frames = []
    e = r.get_error()
    while e is not None:
        frames.append(e)
        e = e.cause
    assert all(f.offset == (3, len(src)) for f in frames)        # every frame at the quoted rule's start
    assert frames[0].error == "Failed to parse quoted"
    assert "(at offset 3 of the reparsed text)" in frames[-1].error
    assert "column 4" in format_error(r.get_error(), src)


def test_reparse_with_locate_places_inner_frames_in_the_outer_store():
    # Outer: the whole line. Inner: words, each a Node over the line, so a
    # word's index locates to its span in the line.
    word = label("word", adapt(lambda v: v.slice(), regex(re.compile(r"[a-z]+|[0-9]+"))))
    lexed = entire(zero_or_more(either(word, regex(re.compile(r" +")))))
    def is_letters(tok):
        return force(tok).isalpha()
    letters_only = entire(zero_or_more(matches(is_letters)))
    def words(arr):
        return [n for n in arr.slice() if isinstance(n, Node)]
    def locate(toks, i):
        return toks[i].span[0] if i < len(toks) else toks[-1].span[1]
    src = "ab cd 12 ef"
    r = reparse(words, letters_only, lexed, locate=locate)(start_of(src))
    assert r.is_error()
    assert r.get_error().offset[0] == 6                      # the "12" token, located in the line
    assert "column 7" in format_error(r.get_error(), src)


# -- the markdown example: block and inline stages in one tree -----------

MD_DOC = """\
# Title

Some **bold** and *italic* text, with `**bold**` as code.

- first item
- second item
  - nested item with **bold**
- third item

## Subsection

A paragraph that wraps
onto a second line with **bold** again.
"""


def _md_tree(doc):
    return _parse(md.parse_document, doc)


def test_markdown_tree_has_blocks_and_inlines_over_the_file():
    tree = _md_tree(MD_DOC)
    assert [n.name for n in children(tree)] == ["header", "paragraph", "list", "header", "paragraph"]
    para = select(tree, "paragraph")[-1]
    assert para.span == (MD_DOC.index("A paragraph"), len(MD_DOC))
    assert para.text() == "A paragraph that wraps\nonto a second line with **bold** again.\n"
    bold = select(para, "bold span")[0]
    assert bold.store.data is MD_DOC
    assert bold.span == (MD_DOC.rfind("**bold**"), MD_DOC.rfind("**bold**") + 8) and bold.text() == "**bold**"
    assert [n.name for n in children(para)] == ["text", "bold span", "text"]


def test_markdown_nested_list_items_are_nodes():
    tree = _md_tree(MD_DOC)
    lists = select(tree, "list")
    assert [MD_DOC[slice(*l.span)].splitlines()[0] for l in lists] == ["- first item", "  - nested item with **bold**"]
    inner_item = select(lists[1], "item")[0]
    assert inner_item.text() == "  - nested item with **bold**\n"
    assert select(inner_item, "bold span")[0].text() == "**bold**"


def test_markdown_tree_locates_the_fourth_bold_in_the_source():
    """
    The task from the srcmap notes: change the **bold** in the Subsection
    paragraph, and nothing else, when the string appears four times (one
    inside a code span). Every coordinate needed is in the tree, and
    nothing in the grammar was written for this.
    """
    doc = MD_DOC
    tree = _md_tree(doc)
    para = select(tree, "paragraph")[-1]
    bold = select(para, "bold span")[0]
    lo, hi = bold.span
    assert doc[lo:hi] == "**bold**" and lo == doc.rfind("**bold**")
    out = doc[:lo] + "**strong**" + doc[hi:]
    assert out.count("**bold**") == 3 and "`**bold**`" in out
    assert out.splitlines()[-1] == "onto a second line with **strong** again."

    # Across the line wrap: the leading text's span covers the newline in the file.
    lead = select(para, "text")[0]
    assert lead.text() == "A paragraph that wraps\nonto a second line with "

    # A header rename through its text node: the "## " is not in the span.
    header = select(tree, "header")[-1]
    lo, hi = select(header, "text")[0].span
    assert doc[lo:hi] == "Subsection" and doc[lo - 3:lo] == "## "

    # The forced AST is the one the example always produced: the newline became a space.
    assert force(para) == md.Paragraph([
        md.Text("A paragraph that wraps onto a second line with "), md.Bold([md.Text("bold")]), md.Text(" again."),
    ])


# -- reparse in place --------------------------------------------------------

def test_reparse_over_a_view_runs_in_place_in_the_outer_coordinates():
    word = label("word", regex(re.compile(r"[a-z]+")))
    rhs = regex(re.compile(r"[a-z]+=([a-z ]+)"), group=1)
    src = "x=ab cd"
    tree = _parse(label("line", adapt(lambda t: t, reparse(lambda v: v, entire(sepby(word, literal(" "))), rhs))), src)
    assert isinstance(tree.value, Reparsed)
    words = select(tree, "word")
    assert [(w.span, w.text()) for w in words] == [((2, 4), "ab"), ((5, 7), "cd")]
    assert all(w.store.data is src for w in words)
    built = force(tree)
    assert built.outer.slice() == "ab cd" and [w.slice() for w in built.inner] == ["ab", "cd"]


def test_reparse_in_place_sees_end_of_input_at_the_window_edge():
    rhs = regex(re.compile(r"\[([a-z]+)\]"), group=1)
    src = "[abc]def"
    # `entire` inside the window is satisfied at the window's edge, not the file's.
    r = reparse(lambda v: v, entire(regex(re.compile(r"[a-z]+"))), rhs)(start_of(src))
    assert not r.is_error() and r.get_tree()[1].index == 5
    # A failure inside the window reports a file offset with no re-basing.
    r = reparse(lambda v: v, entire(regex(re.compile(r"[a-z]"))), rhs)(start_of(src))
    assert r.is_error() and r.get_error().offset[0] == 2


def test_reparse_finds_an_earlier_stages_store_for_a_view():
    # Stage 1 lexes words over the file; stage 2 over the tokens picks one
    # and reparses its text, a view of the file, in place.
    word = label("word", regex(re.compile(r"[a-z]+ ?")))
    lexed = entire(zero_or_more(word))
    letter = label("letter", regex(re.compile(r"[a-z]")))
    second = chain(kind("word"), reparse(lambda tok: tok.value, entire(zero_or_more(letter)), kind("word")))
    src = "ab cd"
    tree = _parse(label("doc", adapt(lambda t: t, reparse(lambda ba: ba.slice(), second, lexed))), src)
    letters = select(tree, "letter")
    assert [(l.span, l.text()) for l in letters] == [((3, 4), "c"), ((4, 5), "d")]
    assert letters[0].store is select(tree, "word")[0].store


def test_kind_matches_a_labelled_node_and_source_span_follows_tokens_to_the_file():
    tok = label("tok", regex(re.compile(r"[a-z]+ ?")))
    lexed = entire(zero_or_more(tok))
    pair = label("pair", chain(kind("tok"), kind("tok")))
    src = "ab cd ef"
    tree = _parse(label("doc", adapt(lambda t: t, reparse(lambda ba: ba.slice(), chain(pair, kind("tok")), lexed))), src)
    p = select(tree, "pair")[0]
    assert p.span == (0, 2) and source_span(p) == (0, 6)          # token indices, then the file
    # A stage-2 failure is located at the token by default.
    r = reparse(lambda ba: ba.slice(), chain(pair, kind("nope")), lexed)(start_of(src))
    assert r.is_error() and r.get_error().offset[0] == 6
