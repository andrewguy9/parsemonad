"""
# Markdown to AST Example

A parser for a deliberately small subset of CommonMark:

* headers
* paragraphs
* bullet lists (nested)
* block quotes
* inline spans (bold, italic, code, links)

Unlike calculator.py, which parses straight into an executable thunk,
this example builds a real tree of dataclass nodes -- the shape most
people mean by "parse this into an AST." It is one grammar over the
file, and because every rule is `adapt`ed and labelled, the parse is
also a tree of Nodes, every one with its place in the file;
`parse_markdown` is `get_value` over that tree. Run this file to see
both.

## Example rules

### Header

A header begins with a run of `#` characters followed by a space. The
header's title is inline content to the end of the line.

### Bullet lists

A bullet item is its marker, `- ` or `* `, then inline content, then
an optional nested list indented deeper. Nesting at both layers -- a
list item holding a list, a bold span holding an italic one -- goes
through `lazy`, for the same reason `lazy` is used everywhere else in
this library: the rule isn't fully built yet at the point it needs to
refer to itself.

### Paragraph

A paragraph is inline content in which a newline followed by a line
that continues the paragraph is a soft break. So the inline grammar
knows what ends a paragraph (a blank line, a header, a bullet, a
quote). That knowledge is in one regex, `PARA_TEXT`, and stated once
more where a paragraph begins.

### Block quotes

A block quote is a run of lines that all begin with the prefix `> `.
Between the prefixes is a document in its own right: headers, lists,
more quotes. It is the one block whose content is not a contiguous
range of the file, because the prefixes sit in the middle of it.

Writing a second set of rules that know about the `> ` prefix would
be unreasonable, so the quote rule uses `reparse`. It collects the
lines of the block, then projects their content with `project`, which
drops the prefixes and keeps the source map; `reparse` runs the whole
block grammar over that projection from offset 0. Nothing in the
block grammar knows it is inside a quote. `source_segments` on any
Node inside gives the ranges of the file it came from, with the
prefixes skipped, and all of the arithmetic to map back to the outer
file's offsets is done by the library.

## Limitations and bugs

overlapping/competing `*`/`**` runs: `***bold italic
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
all. `parsemonad` has that primitive now (`get_context`/`with_context`);
this example does not use it, so the gap is left as it was found. Real
CommonMark instead resolves it with a dedicated two-pass algorithm
(collect every `*`-run on a line onto a flat delimiter stack, then
match delimiters against each other by a separate set of rules), a
different technique from either option above. Non-overlapping cases
(an italic span fully inside a bold span, or vice versa) work
correctly; it's only three-or-more adjacent identical delimiters that
hit this.

Run this file directly to see a small document parsed into its AST and
its tree:

    python3 examples/markdown_ast.py
"""
import re
from dataclasses import dataclass
from typing import Callable, List, Union

from parsemonad import (
    ParseError, ParseResult, adapt, between, chain, children, either, eof,
    label, lazy, literal, many_till, one_or_more, optional, project, regex,
    reparse, select, source_segments, start_of, zero_or_more,
)

#######
# AST #
#######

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

@dataclass
class BlockQuote:
    children: List["Block"]

Block = Union[Header, Paragraph, BulletList, BlockQuote]

##################
# Inline grammar #
##################

# Plain text in a header or bullet stops at the end of the line. In a
# paragraph it also runs through a newline that continues the paragraph:
# one not followed by a blank line, a header or a bullet.
LINE_TEXT = r"[^*`\[\]\n]+"
PARA_TEXT = r"(?:[^*`\[\]\n]|\n(?![ \t]*(?:\n|$))(?!#{1,6} )(?! *[-*] )(?!>))+"

def make_inline(text_pat: str) -> Callable:
    """The inline grammar, with `text_pat` as what plain text may run over."""
    def make_atom() -> Callable:
        return either(code_span, bold, italic, link, plain_text, stray_char)
    atom = lazy(make_atom)
    code_span = label("code span", adapt(
        lambda ba: Code(ba.slice()),
        between(literal("`"), regex(re.compile(r"[^`\n]+")), literal("`")),
    ))
    bold = label("bold span", adapt(
        lambda t: Bold(t[1][0].slice()),
        chain(literal("**"), many_till(atom, literal("**"))),
    ))
    italic_delim = regex(re.compile(r"\*(?!\*)"))
    italic = label("italic span", adapt(
        lambda t: Italic(t[1][0].slice()),
        chain(italic_delim, many_till(atom, italic_delim)),
    ))
    link = label("link", adapt(
        lambda parts: Link(parts[1][0].slice(), parts[2].slice()),
        chain(
            literal("["),
            many_till(atom, literal("]")),
            between(literal("("), regex(re.compile(r"[^)\n]+")), literal(")")),
        ),
    ))
    plain_text = label("text", adapt(lambda s: Text(s.slice().replace("\n", " ")), regex(re.compile(text_pat))))
    stray_char = label("text", adapt(lambda s: Text(s.slice()), regex(re.compile(r"[^\n]"))))
    return adapt(lambda ba: ba.slice(), zero_or_more(atom))

inline_line = make_inline(LINE_TEXT)      # to the end of the line
inline_para = make_inline(PARA_TEXT)      # across soft breaks
parse_inline = inline_para

#################
# Block grammar #
#################

eol = regex(re.compile(r"\n|$"))
blank_line = regex(re.compile(r"[ \t]*\n"))

header = label("header", adapt(
    lambda t: Header(len(t[0]), t[1]),
    chain(regex(re.compile(r"(#{1,6}) "), group=1), inline_line, eol),
))

# A paragraph may not begin on a line that starts another block. This is
# the same knowledge as PARA_TEXT's lookaheads, stated a second time.
not_block_start = regex(re.compile(r"(?!#{1,6} | *[-*] |>)"))

paragraph = label("paragraph", adapt(
    lambda t: Paragraph(t[1]),
    chain(not_block_start, inline_para, eol),
))

def make_bullet_list_at(indent: int) -> Callable:
    """A BulletList whose bullets sit at exactly `indent` spaces; see markdown_ast."""
    bullet = regex(re.compile(" " * indent + r"[-*] "))
    def make_item() -> Callable:
        return label("item", adapt(
            lambda parts: ListItem(parts[1], parts[3]),
            chain(bullet, inline_line, eol, optional(lazy(lambda: make_nested_list(indent)), lambda: None)),
        ))
    item = lazy(make_item)
    return label("list", adapt(lambda ba: BulletList(ba.slice()), one_or_more(item)))

DEEPER_BULLET = re.compile(r"( +)[-*] ")

def make_nested_list(parent_indent: int) -> Callable:
    """Peeks the next line; a bullet indented deeper than `parent_indent` starts a nested list at that indent."""
    def parses_nested(p):
        m = DEEPER_BULLET.match(p.store.data, p.index)
        if m and len(m.group(1)) > parent_indent:
            return make_bullet_list_at(len(m.group(1)))(p)
        return ParseResult(ParseError("not a deeper bullet", (p.index, len(p.store))), p)
    return parses_nested

# A block quote: one or more `>` lines. The rule's value is the lines'
# content (the regex group, a view of the file per line); `project` joins
# those views into the quoted document and remembers where each came
# from; `document_body` -- the whole block grammar -- parses that from
# offset 0. CommonMark's lazy continuation lines are not supported: every
# line of a quote carries its `>`.
quote_line = regex(re.compile(r"> ?([^\n]*(?:\n|$))"), group=1)
blockquote = label("blockquote", adapt(
    lambda r: BlockQuote(r.inner),
    reparse(lambda lines: project(lines.slice()), lazy(lambda: document_body), one_or_more(quote_line)),
))
block = label("a block", either(header, make_bullet_list_at(0), blockquote, paragraph))
blocks = adapt(
    lambda ba: [b for b in ba.slice() if b is not None],
    zero_or_more(either(adapt(lambda _: None, one_or_more(blank_line)), block)),
)
document_body = adapt(lambda t: t[0], chain(blocks, eof))
parse_document = label("document", document_body)

def parse_markdown(source: str) -> List[Block]:
    result = parse_document(start_of(source))
    assert not result.is_error(), result.get_error()
    value, remaining = result.get_value()
    assert remaining.remaining_len() == 0, f"unparsed input: {source[remaining.index:]!r}"
    return value

def parse_inline_text(s: str) -> List[Inline]:
    value, remaining = inline_para(start_of(s)).get_value()
    assert remaining.remaining_len() == 0, f"inline grammar left unparsed text: {s[remaining.index:]!r}"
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

> A quoted **bold
> span** and a list:
> - one
> - two
"""
    for block in parse_markdown(doc):
        print(block)

    # The same parse, unforced: every labelled rule and where it is in the
    # file. Inside the block quote a Node's own span is an offset into the
    # projected text; its file bounds come from source_segments, and when
    # it crosses a dropped `> ` the pieces are listed after the bounds.
    print()
    tree, _ = parse_document(start_of(doc)).get_tree()

    def _tree(node, depth=0):
        segs = source_segments(node)
        where = f"{segs[0][0]}:{segs[-1][1]}"
        if len(segs) > 1:                       # the bounds, then the pieces inside them
            where += " [" + " ".join(f"{lo}:{hi}" for lo, hi in segs) + "]"
        local = "" if node.store is tree.store else f"  (local {node.span[0]}:{node.span[1]})"
        print(f"{'  ' * depth}{node.name:10} {where:9} {node.text()!r}{local}")
        for child in children(node):
            _tree(child, depth + 1)
    _tree(tree)

    # Inside the quote, spans are offsets into the projected text (the
    # lines with their `> ` dropped). source_segments maps them back to
    # the file, skipping the prefixes.
    print()
    quoted_bold = select(select(tree, "blockquote")[0], "bold span")[0]
    print("bold span in the quote:", quoted_bold.span, repr(quoted_bold.text()))
    for lo, hi in source_segments(quoted_bold):
        print(f"  file {lo}:{hi} {doc[lo:hi]!r}")
