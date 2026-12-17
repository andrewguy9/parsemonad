"""
A Markdown-to-AST parser covering a deliberately small subset of
CommonMark: headers, paragraphs, bullet lists (nested), and inline spans
(bold, italic, code, links). Unlike calculator.py -- which parses
straight into an executable thunk with no intermediate representation --
this example builds a real tree of dataclass nodes, the shape most
people mean by "parse this into an AST."

Two grammar layers, run in sequence:

  - Block grammar: splits the document into headers/paragraphs/list
    items by structure alone (leading `#`s, `-`/`*` bullets,
    indentation, blank-line-separated paragraphs). Runs over the
    document a *line at a time* rather than character by character --
    Markdown's block structure is fundamentally line-oriented.
  - Inline grammar: runs over each block's raw text to find bold,
    italic, code, and link spans -- ordinary recursive-descent parsing
    over `str`, the same shape as the JSON example.

The two are joined by `reparse`, so the inline parse of a block is part
of the block's rule rather than a call hidden in its builder: the raw
parse tree holds the inline Nodes under the block Nodes, each with its
span, and `parse_markdown` is `force` over that tree. See
`parse_document` and the `_tree` demo at the bottom.

Recursive nesting shows up at both layers: a list item can contain
another (nested) list, and a bold span can contain a nested italic span
(`**bold with *italic* inside**`) -- both handled the same way `lazy` is
used everywhere else in this library, for exactly the same reason
(the parser isn't fully built yet at the point it needs to refer to
itself).

Known limitation -- overlapping/competing `*`/`**` runs: `***bold italic
mix***` (three stars, not nested `**bold *italic***`) does not reliably
parse as `Bold(Italic(...))`. This isn't a bug to fix so much as a
boundary of what parsemonad's combinators can express today: `italic`
has no way to know it's being called from inside `bold`'s "keep going
until my closing `**`" loop, so it can greedily consume straight through
characters that `bold` needed left alone for its own close -- a rule
only ever sees the rules it's built *from*, never any context its
caller is holding.

Hutton & Meijer's paper (the one `parsemonad` descends from -- see the
README's Design notes) has a mechanism for exactly this, introduced for
a harder version of the same problem (Gofer's indentation-sensitive
offside rule, paper section 8): a *reader* monad threaded alongside the
parser (`ReaderM`), with `env` to read a piece of caller-supplied
context and `setenv` to run an inner parser with that context
temporarily replaced -- e.g. `bold` could `setenv`-scope "the active
closing delimiter is `**`" down into the `inline_atom`s it calls, and
`italic` could check that context before deciding to match a `*` at
all. `parsemonad` has no such reader/context primitive yet -- every
combinator here only ever receives a `Position`, never caller-supplied
context -- so this is a real, precedented gap, not solved here. Real
CommonMark instead resolves it with a dedicated two-pass algorithm
(collect every `*`-run on a line onto a flat delimiter stack, then
match delimiters against each other by a separate set of rules), a
different technique from either option above. Non-overlapping cases
(an italic span fully inside a bold span, or vice versa) work
correctly; it's only three-or-more adjacent identical delimiters that
hit this.

Run this file directly to see a small document parsed into its AST:

    python3 examples/markdown_ast.py
"""
import re
from dataclasses import dataclass
from typing import Callable, List, Union

from parsemonad import (
    ParseError, ParseResult, adapt, between, chain, either, entire, eof,
    label, lazy, literal, many_till, matches, one_or_more, optional, regex,
    reparse, start_of, zero_or_more,
)

#######################
# Inline grammar: AST #
#######################

@dataclass
class Text:
    text: str

@dataclass
class Bold:
    children: List["Inline"]

@dataclass
class Italic:
    children: List["Inline"]

@dataclass
class Code:
    text: str

@dataclass
class Link:
    children: List["Inline"]
    url: str

Inline = Union[Text, Bold, Italic, Code, Link]

##########################
# Inline grammar: parser #
##########################
# inline_atom = code | bold | italic | link | plain_text
# Each of bold/italic/link parses more inline_atoms as its contents
# (via `many_till`, which checks for its own closing delimiter before
# each atom), which is what allows `**bold with *italic* inside**` to nest.

code_span = label("code span", adapt(
    lambda ba: Code(ba.slice()),
    between(literal("`"), regex(re.compile(r"[^`]+")), literal("`")),
))


def make_inline_atom() -> Callable:
    return either(code_span, bold, italic, link, plain_text, stray_char)
inline_atom = lazy(make_inline_atom)

bold = label("bold span", adapt(
    lambda t: Bold(t[1][0].slice()),
    chain(literal("**"), many_till(inline_atom, literal("**"))),
))

# A single `*` that is NOT immediately followed by another `*` -- so an
# unterminated `**bold` never falls through to italic reinterpreting its
# own `**` as one empty italic span (open on the first `*`, close on the
# second). `either` already gives `bold` first refusal on a real `**`;
# this excludes the case where `bold` failed to find a closing `**`
# anywhere and italic would otherwise still match the same two characters.
italic_delim = regex(re.compile(r"\*(?!\*)"))

italic = label("italic span", adapt(
    lambda t: Italic(t[1][0].slice()),
    chain(italic_delim, many_till(inline_atom, italic_delim)),
))

link = label("link", adapt(
    lambda parts: Link(parts[1][0].slice(), parts[2].slice()),
    chain(
        literal("["),
        many_till(inline_atom, literal("]")),
        between(literal("("), regex(re.compile(r"[^)]+")), literal(")")),
    ),
))

# Plain text: runs up to the next special character (`*`, `` ` ``, `[`,
# `]`), so every other inline_atom alternative gets first refusal at each
# position -- plain_text is deliberately last in `either`, and must not
# accidentally swallow a character one of the others would otherwise start
# on. `]` is included so a `link`'s `many_till(inline_atom, literal("]"))` can
# actually see its own closing bracket as a terminator, rather than
# plain_text greedily consuming straight through it.
plain_text = label("text", adapt(lambda s: Text(s.slice()), regex(re.compile(r"[^*`\[\]]+"))))

# Last resort: a single special character (`*`, `` ` ``, `[`, `]`) that
# didn't start a real span -- an unmatched `*` or stray `]` -- is just
# literal text, not a hard failure. Tried only after every real span
# alternative above has already had first refusal at this position.
stray_char = label("text", adapt(lambda s: Text(s.slice()), regex(re.compile(r"."))))

parse_inline = adapt(lambda ba: ba.slice(), zero_or_more(inline_atom))

# The inline grammar as the block grammar runs it: over a block's whole
# text, all of which it must account for. (It always can: `stray_char`
# accepts any single character the real spans refused.)
inline_all = entire(parse_inline)


def parse_inline_text(s: str) -> List[Inline]:
    """Runs the inline grammar over one block's raw text (a header's or paragraph's content)."""
    result = parse_inline(start_of(s))
    value, remaining = result.get_value()
    assert remaining.remaining_len() == 0, f"inline grammar left unparsed text: {s[remaining.index:]!r}"
    return value


######################
# Block grammar: AST #
######################

@dataclass
class Header:
    level: int
    children: List[Inline]

@dataclass
class Paragraph:
    children: List[Inline]

@dataclass
class ListItem:
    children: List[Inline]
    sublist: "BulletList | None" = None

@dataclass
class BulletList:
    items: List[ListItem]

Block = Union[Header, Paragraph, BulletList]

#########################
# Block grammar: parser #
#########################
# Each block rule matches whole lines, then hands the block's text to the
# inline grammar with `reparse`: the block's raw value and the inline
# parse's value arrive together, `(lines, inlines)`, and the inline Nodes
# sit under the block's Node in the parse tree. Their spans are in the
# coordinates of the text `derive` made (a header's content after the
# `#`s; a paragraph's lines joined with single spaces; a bullet's content
# after the marker), which is why those derivations are written as
# named functions below: anyone mapping an inline span back to the
# source needs to know them, and they are all there is to know.
# Markdown's block structure is fundamentally line-oriented and
# indentation-sensitive -- whether a line continues a paragraph, starts
# a list item, or nests one list inside another depends on comparing
# whole lines, not individual characters. So this layer runs over
# Position[List[str]] (the document split into lines) using the
# array/sequence primitive `matches` (a predicate per whole line)
# instead of the str-oriented regex/literal used above for inline
# spans -- the same primitive any BoundedArray-based grammar uses
# elsewhere in parsemonad, just applied to whole lines as the elements.

HEADER_RE = re.compile(r"^(#{1,6}) (.*)$")
BULLET_RE = re.compile(r"^( *)[-*] (.*)$")


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def _header_match(line: str):
    return HEADER_RE.match(line)


def _bullet_match(line: str):
    return BULLET_RE.match(line)


def _is_header_line(line: str) -> bool:
    return _header_match(line) is not None


def _is_bullet_line(line: str) -> bool:
    return _bullet_match(line) is not None


def _is_plain_line(line: str) -> bool:
    return not _is_blank(line) and not _is_header_line(line) and not _is_bullet_line(line)


def _header_level(line: str) -> int:
    return len(_header_match(line).group(1))


def _header_text(line: str) -> str:
    return _header_match(line).group(2)


def _paragraph_text(lines) -> str:
    return " ".join(lines.slice())


header_line = label("header", adapt(
    lambda t: Header(_header_level(t[0]), t[1]),
    reparse(_header_text, inline_all, matches(_is_header_line)),
))

blank_line = matches(_is_blank)

paragraph = label("paragraph", adapt(
    lambda t: Paragraph(t[1]),
    reparse(_paragraph_text, inline_all, one_or_more(matches(_is_plain_line))),
))


def _bullet_indent(line: str) -> int:
    return len(_bullet_match(line).group(1))


def _bullet_text(line: str) -> str:
    return _bullet_match(line).group(2)


def make_bullet_list_at(indent: int) -> Callable:
    """
    A BulletList whose items' bullets ("-"/"*") sit at exactly `indent`
    spaces. Every item may be followed by a nested BulletList, indented
    *some* amount deeper than `indent` -- Markdown doesn't mandate a
    fixed indent width per level, so the nested list's own indent is
    discovered from whatever the next line actually uses (via
    `make_nested_list`), not assumed to be `indent` plus a fixed step.
    `lazy` defers building each nested parser until an item is actually
    being parsed, since this grammar mentions itself before the inner
    parser exists.
    """
    def is_bullet_at_indent(line: str) -> bool:
        return _is_bullet_line(line) and _bullet_indent(line) == indent

    def make_item() -> Callable:
        return label("item", adapt(
            lambda parts: ListItem(parts[0][1], parts[1]),
            chain(
                reparse(_bullet_text, inline_all, matches(is_bullet_at_indent)),
                optional(lazy(lambda: make_nested_list(indent)), lambda: None),
            ),
        ))
    item = lazy(make_item)

    return label("list", adapt(lambda ba: BulletList(ba.slice()), one_or_more(item)))


def make_nested_list(parent_indent: int) -> Callable:
    """
    A BulletList nested under a parent item at `parent_indent`: peeks
    the next line, and if it's a bullet indented deeper than
    `parent_indent`, commits to a list at exactly *that* line's indent
    (so every sibling at this nesting level must line up with the
    first one). If the next line isn't a deeper bullet, this isn't a
    nested list at all -- the caller's `optional` falls back to `None`
    without consuming anything.
    """
    def parses_nested(p):
        if p.remaining_len() == 0:
            return ParseResult(None, p)
        line = p.store.data[p.index]
        if _is_bullet_line(line) and _bullet_indent(line) > parent_indent:
            return make_bullet_list_at(_bullet_indent(line))(p)
        return ParseResult(ParseError("not a deeper bullet", (p.index, len(p.store))), p)
    return parses_nested


top_level_bullet_list = make_bullet_list_at(0)

block = label("a block", either(header_line, top_level_bullet_list, paragraph))

blocks = adapt(
    lambda ba: [b for b in ba.slice() if b is not None],
    zero_or_more(either(adapt(lambda _: None, one_or_more(blank_line)), block)),
)

parse_document = label("document", adapt(lambda parts: parts[0], chain(blocks, eof)))


def parse_markdown(source: str) -> List[Block]:
    """Splits `source` into lines and runs the block grammar over Position[List[str]]."""
    lines = source.split("\n")
    result = parse_document(start_of(lines))
    value, remaining = result.get_value()
    assert remaining.remaining_len() == 0, f"block grammar left unparsed lines: {lines[remaining.index:]!r}"
    return value


if __name__ == "__main__":
    doc = """\
# Title

Some **bold** and *italic* text, with a [link](http://example.com) and `code`.

- first item
- second item
  - nested item
  - another nested item
- third item

## Subsection

Another paragraph here.
"""
    for block in parse_markdown(doc):
        print(block)

    # The same parse, unforced: every labelled rule with the text it
    # consumed. Block spans are line numbers; inline spans are offsets
    # into the block's text (see the note above the block grammar).
    print()
    from parsemonad import children
    tree, _ = parse_document(start_of(doc.split("\n"))).get_tree()

    def _tree(node, depth=0):
        print(f"{'  ' * depth}{node.name:10} {node.span[0]:>3}:{node.span[1]:<3} {node.text()!r}")
        for child in children(node):
            _tree(child, depth + 1)
    _tree(tree)

