# parsemonad

`parsemonad` is a parser combinator library for Python: build a parser
for a real grammar out of small, typed, composable pieces — instead of a
hand-rolled recursive-descent function or a regex you're afraid to
touch — and get a real, multi-frame error trace for free when input
doesn't match. A JSON parser, complete with recursive grammar rules,
forward references, and structured error reporting, is about 30 lines
(see below).

**You need this because parsing beats validating.** A validator looks at
a `dict` (or a string, or a blob of bytes) and returns `bool` — and
every function downstream still holds the same unstructured `dict`, so
it has to re-check the same invariants, forever, because the type
system doesn't remember that the check ever happened. A parser instead
*refines* untrusted input into a real type: once `parsemonad` has parsed
something as a `JsonValue`, you have a `JsonValue` — a `Union[None,
bool, float, str, List[JsonValue], Dict[str, JsonValue]]` — not a `dict`
you're trusting out of habit. This is Alexis King's ["Parse, don't
validate"](https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/),
and the older "make illegal states unrepresentable" principle it builds
on: push the checking to the boundary, once, and let the type checker
carry the guarantee everywhere past that point instead of re-deriving it
by convention at every call site.

`parsemonad` is built for that boundary. It's ordinary generic
functions all the way down, so a type checker follows a grammar end to
end: `mypy` knows `json_number` produces a `float`, `json_object`
produces a `Dict[str, JsonValue]`, and flags it if a combinator is wired
to the wrong shape — no `Any` gap where the parser stops being able to
tell you anything. And when parsing fails, you don't get a single flat
"parse error at position 12" that leaves you re-deriving what actually
went wrong; you get a stack trace, in the same sense a language runtime
gives you one — from the top-level construct that failed, down through
every named grammar rule in progress, to the exact token that broke and
where it is in the source:

```
Failed to parse JSON
  caused by: Failed to parse a JSON value
  caused by: Failed to parse list
  caused by: Failed to parse a JSON value at line 1, column 6
[1,2,]
     ^
```

And a parse does not throw away the input on its way to the value. The
builders you give `adapt` are not run during the parse: the result is a
tree of `Node`s, one per rule, each holding its builder, the raw pieces
the rule matched, and the exact range of input it consumed.
`get_value()` runs the builders and gives you the value the grammar
describes; `get_tree()` gives the tree itself, there to be looked at.
So every parser written with `parsemonad` is also a source map of its
input, with no provenance code in the grammar at all — the JSON parser
below can tell you which `2` in `[1, 2, 2]` a value came from, and let
you edit that one in place (see
[The parse tree](#the-parse-tree-provenance-for-free)).

## Install

```
pip install parsemonad
```

For development (running the test suite):

```
pip install -e ".[dev]"
pytest
```

Changes between releases, and what to adjust when upgrading, are in
[CHANGELOG.md](CHANGELOG.md).

## How it works

That trace isn't bolted on after the fact — it falls out of how the
library decides whether a failed alternative should be silently retried
or treated as a hard error. Most parser-combinator libraries either
backtrack unconditionally, which quietly swallows real errors deep
inside a grammar and reports the wrong thing, or bolt on backtracking
control with a flag that every combinator has to remember to forward
correctly. `parsemonad` takes the approach from Parsec (and the Hutton &
Meijer paper it's ultimately descended from) instead: whether a branch
failure is "just try the next alternative" or "this is a real error,
stop" is decided by comparing *positions* — did the failing branch
consume any input before it died — recomputed fresh at each decision
point, not threaded by hand through every wrapper.

- **Position-based backtracking, not a flag.** `either`, `zero_or_more`,
  and `optional` decide whether to swallow a branch's failure or
  propagate it as a hard error by comparing where a branch started
  against where its failure landed (`made_progress`). No `backtrackable`
  field to thread through every combinator that wraps an error — nothing
  to forget, because nothing is being carried.
- **`Store`/`Position` split.** A parse's backing sequence (`Store`) is
  separate from the live cursor into it (`Position`, a cheap
  `(store, index)` pair, directly comparable). Combinators thread a
  `Position` at every step, not a resliced copy of the input.
- **Errors are a chain, not a single message.** `ParseError.cause` lets a
  failure be presented as a stack of frames, from the exact point of
  failure outward to the top-level construct being parsed — like a
  language's real stack trace, not a single "parse failed" message.
  `label(name, parser)` adds a named frame at grammar boundaries worth
  naming to a person reading the error (`label("a JSON value", ...)`).
- **Building is deferred.** `adapt(bld, parser)` does not call `bld`. It
  returns a `Node` that remembers `bld`, what `parser` matched, and the
  span of input that was. The raw result of a parse is therefore a
  concrete syntax tree mirroring the grammar, with a position at every
  rule and nothing discarded; `get_value()` folds it into the value. The
  same `label` names that frame an error name the nodes of that tree,
  so the vocabulary you navigate a parse by is the one you debug it by.

## Example: a JSON parser in ~30 lines

```python
import re
from typing import Callable, Dict, List, Union
from parsemonad import (
    BoundedString, ParseResult, Position, adapt, chain, either, eof, label,
    lazy, literal, many_till, offset_to_location, regex, sepby, start_of,
)

json_null = adapt(lambda _: None, literal("null"))
json_true = adapt(lambda _: True, literal("true"))
json_false = adapt(lambda _: False, literal("false"))
json_boolean = either(json_true, json_false)

json_number = adapt(lambda s: float(s.slice()), regex(re.compile(r'-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?')))

json_string_body = regex(re.compile(r'(?:[^"\\]+|\\.)*'))
json_string = label("string", adapt(
    lambda t: "".join(chunk.slice() for chunk in t[1][0].slice()),
    chain(literal('"'), many_till(json_string_body, literal('"')))))

# Explicit forward declaration for recursive types.
JsonValue = Union[None, bool, float, str, List['JsonValue'], Dict[str, 'JsonValue']]
def make_json_value() -> Callable[[Position[str]], ParseResult[JsonValue, str]]:
    return label("a JSON value", either(
        json_null, json_boolean, json_number, json_string, json_list, json_object,
    ))
json_value = lazy(make_json_value)

json_list = label("list", adapt(lambda t: t[1].slice(),
                  chain(literal("["), sepby(json_value, literal(",")), literal("]"))))

json_object_kv = label("member", adapt(lambda kv: (kv[0], kv[2]), chain(json_string, literal(":"), json_value)))
json_object = label("object", adapt(lambda t: dict(t[1].slice()),
                    chain(literal("{"), sepby(json_object_kv, literal(",")), literal("}"))))

parse_json = label("JSON", adapt(lambda parts: parts[0], chain(json_value, eof)))
```

`json_value` is defined recursively (a JSON value can contain a list of
JSON values), so the *parser* has to be built lazily
(`lazy(make_json_value)`; this is about constructing the grammar, not
about deferring the values it builds, which every `adapt` does) —
`json_list`/`json_object` aren't assigned yet at the point `make_json_value`
is *defined*, only by the time it's first *called*.

> This toy grammar doesn't skip whitespace between tokens (real JSON
> parsers usually wrap each token in a whitespace-skipping combinator) —
> kept minimal here to keep the example focused on error messages, not
> JSON's full grammar. `{"a":1,"b":[1,2,3]}` parses; `{"a": 1}` with a
> space does not.

### What the error messages look like

```python
result = parse_json(start_of('{"a":1,"b":[1,2,3]}'))
value, _ = result.get_value()
print(value)  # {'a': 1.0, 'b': [1.0, 2.0, 3.0]}

result = parse_json(start_of("[1,2,]"))
result.is_error()  # True
```

Walking `.cause` from the outermost frame down to the innermost —
exactly what `label` and `chain`/`many_till`'s automatic error-chaining
produce with no extra code — turns `[1,2,]`'s failure into a real stack
trace instead of a single flat message:

```
Failed to parse JSON
  caused by: Failed to parse a JSON value
  caused by: Failed to parse list
  caused by: Failed to parse a JSON value at line 1, column 6
[1,2,]
     ^
```

Every combinator that adds grammar-level context (`label`, mainly) wraps
the error it received instead of replacing it, so nothing is lost: the
top frame names the construct that ultimately failed (`JSON`), each
`caused by` layer names the grammar construct that was being attempted
at that point (`a JSON value`, `list`), and the deepest frame — the one
that gets a source-line caret — is exactly where parsing stopped making
progress. `offset_to_location` turns that deepest frame's absolute
offset into a 1-indexed `(line, column)` pair for the person reading it.

### The parse tree: provenance for free

Nothing in `parse_json` above records positions, and no builder was
written with provenance in mind. Yet the raw result of the parse is a
tree that knows exactly where every value came from, because `adapt`
defers the build. `get_tree()` gives that tree; `get_value()` gives the
built value:

```python
from parsemonad import children, force, select, start_of

src = '{"a":2,"b":[1,2,2],"c":{"d":null}}'
tree, _ = parse_json(start_of(src)).get_tree()

# Which 2 is root["b"][1]?
members = {force(k): v for k, v in map(children, select(tree, "member"))}
two = children(members["b"])[1]
two.span     # (14, 15)
two.text()   # '2'
force(two)   # 2.0

# Edit that one in place, leaving every other byte of the document alone.
src[:two.span[0]] + "9" + src[two.span[1]:]
# '{"a":2,"b":[1,9,2],"c":{"d":null}}'

force(tree)  # {'a': 2.0, 'b': [1.0, 2.0, 2.0], 'c': {'d': None}}
```

The tree is navigated by the names `label` gives rules. `children(node)`
is the labelled nodes directly below `node`, looking through the
unlabelled plumbing between them (the adapts inside `tok`, punctuation,
a builder that only reshapes a tuple); `walk(node)` is the labelled tree
depth first in source order; `select(node, *names)` matches a path of
label names by descent, like XPath's `//`. Labelling a rule is therefore
part of designing a grammar, not only its error messages: an unlabelled
rule is still parsed and still built, but it does not appear as a node
you can ask for. The one grammar change the example above needed was
`label("member", ...)` on the key/value rule, so keys pair with values.
Every `Node` also has `.names` (a label over an `either` stacks onto the
branch's node rather than wrapping it, so a list is one node named both
`list` and `a JSON value`), `.span`, `.text()`, and `.value`, the raw
pieces the rule matched, for anyone debugging a grammar.

Two consequences of building late are worth knowing. Builders run when
you `force`, not during the parse, so a builder cannot steer the parse
by raising, and should not read `get_context`, whose scope has ended by
then; use the value specs (`is_a`, `keys`) or a parser for checks that
must fail a branch. And a build runs at most once: `force` caches on the
node, and returns containers unchanged when nothing inside them was a
node, so forcing a tree twice is free and forcing a tree with no adapts
in it is the identity.

**Two grammars, one tree.** Some input is one language inside another:
a lexer's tokens inside a file, a Markdown document inside the `> `
lines of a block quote, a header inside the file that `#include`s it.
`reparse(derive, inner, parser)` runs the outer grammar, hands what it
found to `derive`, which returns the inner grammar's input, and runs
`inner` over that input from offset 0, as if it were the whole world.
Written as a rule rather than as a call inside a builder, the inner
grammar's Nodes hang under the outer rule's in the tree, are found by
`children`/`select`, and are forced with the rest. `examples/lexer_parser.py`
is a lexer feeding a parser this way; `examples/markdown_ast.py` parses
block quotes this way, collecting the `> ` lines, dropping the prefixes
with `project`, and running the ordinary block grammar over the result,
so nothing in that grammar knows it is inside a quote. Only content
that is not a contiguous range of the file needs this; a header or a
paragraph is parsed where it lies.

**Coordinates.** A Node's `span` is relative to its `store`, the input
its rule ran over, so a Node inside a quote has offsets into the
prefix-free text. Every Store made by `reparse` carries the source map
back to its parent, `pieces`, built from what `derive` returned: one
run for a window of earlier input, one run per view for a `project`,
one per token for a list of Nodes. So relative and absolute are two
readings of one Node, and nothing is stored twice:

```python
tree, _ = parse_document(start_of(doc)).get_tree()
bold = select(select(tree, "blockquote")[0], "bold span")[0]
bold.span              # (9, 22)        in the quote's text
bold.text()            # '**bold\nspan**'
source_segments(bold)  # [(221, 228), (230, 236)]   the runs of the file it came from
source_span(bold)      # (221, 236)                 their hull, with the dropped "> " inside it
```

`source_segments` is the shape an editor or a provenance tool wants: a
list of `(lo, hi)` ranges of the original, which together are exactly
the Node's text, and which an edit to that Node writes back to without
touching the bytes between them. For a Node over the file itself the
list has one entry and is its span.

**Universes.** A Store whose offsets translate into its parent's is in
the parent's *universe*; the file is the universe of its windows,
projections and token lists. A Store that `derive` hands over whole,
`Store(text, name="util.h")` for an included file, is a universe of
its own: its offsets are its own, and all that is recorded is which
range of the outer input brought it in. `source_segments` stops at the
universe by default and `origins(node)` goes on through each enclosing
one, innermost first, the way a compiler says "in file included from".

**Errors are placed the same way.** A `ParseError` carries the Store its
offset is into, as a Node carries the Store its span is into, and an
error from an inner grammar is never rewritten on the way out:
`source_span`, `origins` and `format_error` place it through the same
maps when asked, and `made_progress` maps it into the Store it is being
compared in. A failure in an included file formats against the header's
text with an `included from` line, and counts as a committed failure
for `either`, since the branch consumed the directive to get there.

Everything built on top of a span -- turning an edit to a node into a
patch on the original, tracking it through later edits -- is
deliberately left to the caller. `parsemonad`'s job ends at producing a
tree that knows where it came from, in the coordinates of whatever it
parsed, and at saying how those coordinates relate to the original.

## API

### Core types

| Name | Description |
|---|---|
| `Store(data, parent=None, pieces=None, name=None)` | The backing sequence (`str`/`list`) a parse runs over, and its place among the inputs of a staged parse. Constructed once per parse by `start_of`; `reparse` makes one per stage, with the stage before it as `parent` and `pieces` as the source map to it: `(lo, hi, parent_lo, parent_hi)` per run of this input that came from one range of the parent's. The root's map is the identity. `to_parent(i)` and `to_child(j)` are the two directions; `segments(lo, hi)` the parent ranges of a span. Coordinates are relative to a Store, and each Store belongs to a `universe`: itself if it has no parent, else its parent's, except that `reparse` makes a Store handed to it by `derive` a universe of its own. A window or projection is in its parent's universe; an included file is a new one. `name` is descriptive, for `origins` and `format_error`. |
| `Position(store, index)` | A cursor into a `Store`, comparable when two positions share a store. |
| `start_of(data, name=None)` | Wraps `data` in a fresh `Store` and returns a `Position` at its start — the usual way to begin a parse. `name` names the universe, for `origins`. |
| `ParseError(error, offset, cause=None, generic=False, store=None)` | A failure: a message, an `(start, end)` offset into `store`, and an optional `cause` (the more specific error this one wraps). `store` is the Store the offset is into, as a Node's `store` is for its `span`: an error from a stage `reparse` ran keeps that stage's Store and coordinates, and `source_span`, `origins` and `format_error` place it through the source maps on demand. |
| `ParseResult(v, remaining)` | The result of running a parser: either a success value or a `ParseError`, plus the resulting `Position`. `.is_success()` / `.is_error()` / `.get_error()`; `.get_value()` gives `(built value, remaining)`; `.get_tree()` gives `(raw tree, remaining)`, the Node tree with every build still deferred. |
| `made_progress(start, err)` | True if `err` reflects real progress past `start` — the position comparison `either`/`zero_or_more`/`optional` use to decide whether to swallow a failure or propagate it. |
| `offset_of(position)` | The absolute `(start, end)` offset for a `Position`. |
| `offset_to_location(bounded_string, index)` | Converts an absolute index into a 1-indexed `(line, column)` pair, for presenting an error to a person. |

### The parse tree

| Name | Description |
|---|---|
| `Node` | What `adapt` returns: `.bld`, `.value` (the raw pieces the rule matched, which may hold Nodes), `.span` (the `(start, end)` range of input consumed), `.store`, `.names` (the labels on this rule, innermost first) and `.name` (the innermost). `.text()` is the consumed input; `force(node)` builds. |
| `Span` | `Tuple[int, int]`: a `Node.span`. The same shape as an error's offset but a different thing: a genuine extent of input, `(i, i)` for a rule that consumed nothing. |
| `force(x)` | Performs every deferred build in `x`, children first, caching on each Node; tuples, arrays and dicts are rebuilt around their forced contents only if something inside changed. |
| `children(node)` | The labelled Nodes directly below `node`, in source order, looking through unlabelled Nodes. |
| `walk(node)` | `node` and every labelled Node below it, depth first, in source order. |
| `select(node, *names)` | The Nodes below `node` matching a path of label names, each step a descendant of the last, deduplicated, in source order. |

### String primitives

| Name | Description |
|---|---|
| `literal(expected)` | Matches exact text `expected` at the start of the input. |
| `regex(pattern, group=0)` | Matches a compiled regex; returns the matched text (or a specific group) as a `BoundedString`. |
| `regex_match(pattern)` | Like `regex`, but returns the raw `re.Match` object instead of a `BoundedString`. |
| `BoundedString(s, start=None, end=None)` | A self-contained, sliceable view of a matched string — the value type primitives return, independent of any `Position`. |

### Array/sequence primitives

| Name | Description |
|---|---|
| `matches(pred)` | Matches a single item satisfying `pred`. |
| `match_one` | Matches a single item unconditionally (fails only at end of input). |
| `match_while(pred)` | Matches items while `pred` holds, zero or more. |
| `match_until(condition, reducer, initial)` | Accumulates items with `reducer` until `condition` on the accumulator holds. |
| `BoundedArray(l, start=None, end=None)` | A self-contained, sliceable/indexable view of matched items — the array analogue of `BoundedString`. |
| `BoundedObject(obj, ba=None)` | A view into a `dict` for incremental processing of key-value pairs. |

### Value specs

| Name | Description |
|---|---|
| `is_a(t)` | A value-level spec: the value itself if `isinstance(v, t)`, else raises `ParseError`. |
| `keys(name, req, opt={})` | clojure.spec's `s/keys`: validates a fixed, order-independent set of keys directly against a `dict`, raising a `ParseError` (with chained `.cause`) on the first missing/invalid key. |

### Generic combinators

| Name | Description |
|---|---|
| `chain(*parsers)` | Runs parsers in sequence, threading the position through each; combines results into a tuple. |
| `either(*parsers)` | Tries alternatives in order; stops at the first success, or the first failure that made real progress. |
| `zero_or_more(parser)` | Repeats `parser` zero or more times; a failure with real progress propagates instead of ending the loop. |
| `one_or_more(parser)` | Like `zero_or_more`, but fails if zero matches occur. |
| `optional(parser, bottom)` | `parser`, or `bottom()` if it fails without progress. A failure with progress still propagates. |
| `many_till(element_parser, end_parser)` | Zero or more `element_parser`s up to and including `end_parser`, checked first at every position; gives `(elements, end_value)`. Parsec's `manyTill`. |
| `sepby1(element_parser, separator_parser)` | One or more `element_parser`s separated by `separator_parser`; separators are discarded. Ends quietly where a separator-then-element step fails without consuming input, and propagates where it fails after consuming. Hutton & Meijer's `sepby1`. For a bracketed list write `chain(open, sepby(p, sep), close)`. |
| `sepby(element_parser, separator_parser)` | Like `sepby1`, but succeeds with an empty result instead of failing when nothing matches. |
| `between(open_parser, inside_parser, close_parser)` | Parses `inside_parser` bracketed by `open_parser`/`close_parser`, keeping only the inside value. |
| `chainl1(p, op)` | One or more `p`s separated by `op`, folded left-associatively using the combining function each `op` match returns. |
| `chainr1(p, op)` | Like `chainl1`, but folds right-associatively. |
| `chainl(p, op, default)` / `chainr(p, op, default)` | Like `chainl1`/`chainr1`, but return `default` instead of failing when `p` doesn't match at all. |
| `entire(parser)` | Requires `parser` to consume all remaining input. |
| `reparse(derive, inner, parser)` | Runs `parser`, then runs `inner` over a fresh Store of `derive(value)` from offset 0; gives `Reparsed(outer, inner)`. Two-stage parsing as one rule, so the second stage's Nodes sit under the first's in the parse tree. The new Store's source map comes from what `derive` returned: a view (`BoundedString`/`BoundedArray`) of an input already parsed is one piece; a `Projection` keeps its pieces; a list of Nodes from one Store is one piece per token; a `Store` (`Store(text, name="util.h")`) is a new universe whose one piece records the range `parser` consumed, as "included from"; anything else is a universe of its own with no map in. A failure in `inner` is returned as it is, in the inner Store with that Store on it, and placed through the maps when compared or formatted. |
| `project(views)` | The concatenation of several views of one input, with the source map saying where each run came from, as a `Projection(data, pieces, source)` for `reparse`. Block-quote lines with their `> ` dropped, say. |
| `kind(name)` | Over a list of Nodes from an earlier stage, matches one that `label(name, ...)` produced. |
| `source_segments(x, into=None)` | The ranges of its universe (or of `into`) a Node covers, through every stage's source map: one range usually, several when its text crossed something a projection dropped. For a `ParseError`, the point it failed at. |
| `source_span(x, into=None)` | Where a Node or a `ParseError` is in its universe (or in `into`) as one range, the hull of `source_segments`. |
| `origins(x)` | Where a Node or a `ParseError` is, universe by universe, innermost first: `[(Store(util.h), (7, 14)), (Store(main.c), (7, 25))]` for a declaration in an included header. |
| `eof` | Succeeds only at the end of input; use as the last step of a top-level `chain(...)`. |
| `adapt(bld, parser)` | Transforms a successful parse's value with `bld`, deferred: returns a `Node` holding `bld`, the value and the span, built by `force`. |
| `label(name, parser)` | Wraps a failure with a named frame (`"Failed to parse {name}"`), chaining the original as `.cause`; on success, names the `Node` so it can be found with `children`/`select`. |
| `lazy(get_parser)` | Defers building a parser until first use — needed for recursive grammars. |
| `uncurry(f)` | Converts an `f(a, b, ...)` into `f((a, b, ...))`, for feeding `chain`'s tuple results into ordinary functions. |

### Building an expression parser: `chainl1`/`chainr1`

`chainl1`/`chainr1` exist because operator precedence and associativity —
the thing every arithmetic/logic-expression grammar needs — is otherwise
easy to get subtly wrong (left-recursive grammars don't terminate; naive
right-recursive ones associate the wrong way). `op` returns a *function*,
not just a token, so the fold happens automatically:

```python
import re
from parsemonad import adapt, chainl1, either, literal, regex, start_of

nat = adapt(lambda s: int(s.slice()), regex(re.compile(r"\d+")))
addop = either(
    adapt(lambda _: (lambda a, b: a + b), literal("+")),
    adapt(lambda _: (lambda a, b: a - b), literal("-")),
)
expr = chainl1(nat, addop)

expr(start_of("1-2-3")).get_value()[0]  # -4, i.e. (1-2)-3, not 1-(2-3)
```

An operator matching but its required operand failing — `"1+2+x"` — is a
real, propagated error pointing at `x`, not a silent "the expression
ended before the `+`." The same care that motivates `either`'s
`made_progress` check (see "How it works," above) applies here: once `op` has
matched, the operand that follows is mandatory, not optional to
backtrack past.

### Whitespace, comments, and other lexical noise

`parsemonad` has no built-in notion of whitespace or comments — no
combinator assumes text input at all, deliberately, so it stays equally
usable for binary formats, fixed-width records, or anything else where
"skip insignificant bytes" doesn't mean "skip spaces." Skipping
insignificant input between tokens composes from what's already here,
with a helper you write yourself:

```python
import re
from parsemonad import adapt, chain, regex, start_of

def token(skip, parser):
    """Runs parser, then discards whatever skip matches afterward."""
    return adapt(lambda pair: pair[0], chain(parser, skip))

ws = regex(re.compile(r"\s*"))
number = token(ws, regex(re.compile(r"\d+")))  # skips trailing whitespace

number(start_of("42   rest")).get_value()  # (BoundedString("42"), Position at index 5)
```

`skip` is just another parser — pass a whitespace/comment parser for a
text grammar, a fixed-width padding parser for a binary one, or
`adapt(lambda _: None, literal(""))` to make `token` a no-op. Wrapping
every token-level parser this way is enough to make a whitespace-blind
grammar (like the JSON example above) tolerant of whitespace between
tokens, without `parsemonad` itself taking a position on what
"insignificant" means.

See `examples/json_parser.py` for the full JSON grammar above with this
pattern applied throughout — it parses ordinary formatted JSON (spaces,
tabs, newlines between tokens) as well as the compact form, with the same
error-message quality either way.

### Formatting errors and building a REPL

Every grammar ends up writing the same few lines to actually look at what
it produced: walk `.cause`, print each frame, draw a caret under the
deepest one — and often a tiny `input()` loop around that to poke at the
grammar interactively. `parsemonad` provides these directly, so that
boilerplate doesn't have to be rewritten per grammar:

```python
from parsemonad import format_error, format_result, repl

# format_result runs a parser against a source string and formats the
# outcome -- repr(value) on success, or the full .cause stack with a
# source-line caret on failure -- as a string (print/log/assert on it
# yourself; it doesn't print for you).
print(format_result(parse_json, '[1,2,]'))
# Failed to parse JSON
#   caused by: Failed to parse a JSON value
#   caused by: Failed to parse list
#   caused by: Failed to parse a JSON value at line 1, column 6
# [1,2,]
#      ^

# format_error does the same, but takes a ParseError directly, for when
# you already have one from elsewhere.

# repl(parser) is a minimal interactive loop: reads a line, parses it,
# prints format_result's output, repeats until EOF/Ctrl-C/:q.
repl(parse_json)
```

`examples/json_parser.py` uses both directly (`python3 examples/json_parser.py
--repl` for the interactive prompt) rather than hand-rolling its own
formatter, and `format_error`/`format_result` are what's actually under
the hood of every error transcript shown earlier in this README.

## Beyond text: parsing a `dict` into a record

Everything above parses `str`. But "parse, don't validate" applies just
as much to a `dict` you got from `json.load` or an API payload — you
want a real `UserRecord`, not a `dict` every caller re-checks — and
`parsemonad`'s error-chaining (`ParseError`, `.cause`) is just as useful
there, even though a `dict`'s keys have no sequence for a `Position` to
walk. This is the same shape as Clojure's
[`clojure.spec`](https://clojure.org/guides/spec): `s/keys` validates
(and conforms) a fixed, known set of keys directly against a map,
order-independent, which is a different job from `s/map-of`'s "process
an open-ended, homogeneous sequence of entries" (that's what
`BoundedObject` is for). `is_a`/`keys` are the `s/keys` analogue: value-level
specs, `Callable[[Any], A]` that raise `ParseError` (with a chained
`.cause`) instead of returning `ParseResult`, since there's no remaining
`Position` to hand back.

```python
from parsemonad import ParseError, is_a, keys

UserRecord = keys("UserRecord",
    req={"name": is_a(str), "age": is_a(int)},
    opt={"email": is_a(str)})

UserRecord({"name": "Ada", "age": 36})  # {'name': 'Ada', 'age': 36}
UserRecord({"age": 36, "name": "Ada"})  # order doesn't matter: same result

UserRecord({"name": "Ada", "age": "thirty-six"})
# ParseError: UserRecord: bad value for 'age'
#   caused by: expected int, got 'thirty-six'
```

Every `ParseError` `keys`/`is_a` raise carries a `(0, 0)` offset — a
deliberate stand-in for "no position." A `dict` has no source text to
point a caret at, so `format_error` (which needs a real `str` and real
offsets) doesn't apply here — only `ParseError.cause` does, walked by
hand as shown above. That's the actual boundary of what carries over
from text parsing to structured data: the *shape* of composable,
chained failure, not the source-position machinery that's specific to
sequences.

## Deprecated combinators

### `until`

`until(terminator, element_parser, separator_parser=None)` is deprecated
and warns when constructed. It still behaves as it did, and will be
removed in a later release. Don't use it in new grammars, for four
reasons:

1. **It was two combinators in one.** "Elements up to a closer" (a string
   body, the inside of `**bold**`) and "a separated list inside brackets"
   are different shapes, and the literature keeps them apart: Parsec's
   `manyTill p end` for the first, Hutton & Meijer's
   `bracket open (p \`sepby\` sep) close` for the second.
2. **It named the terminator without consuming it**, so every caller had
   to name it a second time in the `between` that did consume it:
   `between(open, until(close, p, sep), close)`.
3. **It discarded the separators and the terminator.** A grammar that
   wants to keep them (to build a lossless tree, or to report where a
   comma was) could not.
4. **It decided commitment by a flag, not by position.** Everything else
   in the library judges a failed attempt by `made_progress`: did it
   consume input. `until`, and the first versions of `sepby1`,
   `chainl1` and `chainr1`, instead committed on "the separator
   succeeded", which for a zero-width separator meant committing to
   nothing and then failing on the element after it. Those three are now
   the paper's compositions over `chain` and `zero_or_more` and judge by
   position; see the design notes.

Each use has a direct replacement, and the replacements report the same
error positions (the message differs: where `until` said what element it
expected, the closer now says what closer it expected):

```python
# a run of elements up to a closer: the closer is consumed and returned
between(literal('"'), until(literal('"'), chunk), literal('"'))
chain(literal('"'), many_till(chunk, literal('"')))          # -> ('"', (chunks, '"'))

# a separated list inside brackets
between(literal("["), until(literal("]"), item, literal(",")), literal("]"))
chain(literal("["), sepby(item, literal(",")), literal("]"))  # -> ("[", items, "]")

# the same list, keeping the separators
chain(literal("["), optional(chain(item, zero_or_more(chain(literal(","), item))), lambda: None), literal("]"))
```

## Design notes

`parsemonad` grew out of a concrete bug: a parser combinator that decides
"has this branch tried and failed, or is it still in progress" purely
from *whether it consumed input*, the way Parsec's `<|>` does, rather
than requiring every combinator to remember and forward a flag. Three
migrations shaped the current design:

1. Splitting a parse's backing sequence (`Store`) from its live cursor
   (`Position`) — replacing "reslice the input at every step" with "pass
   a cheap `(store, index)` pair," which also gave every combinator a
   real absolute position with no fallback cases to special-case.
2. Replacing a `ParseError.backtrackable` flag — which had to be set
   correctly by `chain` and forwarded correctly by every wrapper in
   between, and broke twice in practice when a new wrapper forgot to —
   with `made_progress(start, err)`, computed fresh at each decision
   point from two positions that are always available anyway.
3. Making `adapt` lazy. It began as a note at the bottom of the module
   ("bld functions could be lazy") and became the answer to a question
   from a sibling project about provenance: how does an edit to a parsed
   value find its way back to the input? The first attempts added
   position-carrying wrappers (`spanned`, `adapt_spanned`) that every
   rule wanting a span had to opt into, and the grammars that used them
   grew builders that did arithmetic on spans. Deferring the build made
   all of that unnecessary. The parser already knows the extent of every
   rule — the `Position` it was handed and the one it returned — and
   `adapt` was the one place that threw it away. Keeping it, and keeping
   the raw pieces alongside the builder, turns every parse into a
   concrete syntax tree for free; `force` is the fold that was being run
   eagerly before. As with the other two migrations, the move was from
   carrying something by hand to reading it off what is already there.

`chainl1`/`chainr1`/`sepby1`/`sepby` come from Hutton & Meijer's
["Monadic Parser
Combinators"](https://www.cs.nott.ac.uk/~pszgmh/monparsing.pdf) (1996) —
the paper this whole approach descends from — ported onto `Position`/
`made_progress` instead of the paper's list-of-results model. They are
written as the paper writes them, as compositions over `chain` and
`zero_or_more` (`sepby1 p sep = do {x <- p; xs <- many (do {sep; p});
return (x:xs)}`), so that the one rule about commitment lives in one
place: a step that fails without consuming input is an ordinary end of
the sequence, and a step that fails after consuming input propagates.

That rule took three versions to get right, and the history is worth
recording. The first port gated "the element after a matched separator
failed" on `made_progress` measured from *before* the separator, which
only worked because every separator in the first tests consumed input.
A zero-width separator exposed it, and the fix at the time was to make
the element after any matched separator mandatory, judged by a flag
("the separator succeeded") rather than by position. That fix had a
consequence nobody checked: a zero-width separator always succeeds, so
the element after it was always mandatory, so `sepby1(p, literal(""))`
could not succeed on any input at all, and neither could `chainl1` with
a zero-width operator. The paper's semantics give the right answer:
`sepby1 p (return ()) == many1 p`. A separator that consumed nothing has
committed to nothing, and the element "after" it failing just means the
sequence is over. The compositions above make that fall out of `chain`
and `zero_or_more` without a special case, which is the same argument
the first design note makes for `made_progress` over a `backtrackable`
flag. `until`, which was built the flag way, is deprecated (see above).

### Where the ideas come from

The library descends from one paper, but not every idea in it does, and
the newer ones lean on other traditions. This is the map.

| Idea in `parsemonad` | Lines up with | What differs |
|---|---|---|
| The combinator vocabulary: `chain`, `either`, `zero_or_more`, `one_or_more`, `sepby1`, `chainl1`, `chainr1`, `between` | Hutton & Meijer, ["Monadic Parser Combinators"](https://www.cs.nott.ac.uk/~pszgmh/monparsing.pdf) (1996), and Hutton's ["Monadic Parsing in Haskell"](https://www.cs.tufts.edu/~nr/cs257/archive/graham-hutton/monadic-parsing-jfp.pdf) (1998) | Written as the paper writes them, over `chain` and `zero_or_more`, but on a `Position` rather than the paper's list-of-results model. |
| `get_context` / `with_context`, the reader monad | The paper's offside rule, section 8, "the parameterised state-reader monad": an environment the parser reads but does not thread | Same idea, used for the same kind of thing (layout, indentation). |
| `made_progress`: commitment decided by whether a branch consumed input | Leijen & Meijer, ["Parsec: Direct Style Monadic Parser Combinators for the Real World"](https://www.cs.tufts.edu/~nr/cs257/archive/daan-leijen/parsec.pdf) (2001), whose results are tagged `Consumed` or `Empty` | Parsec carries the fact as a tag on every result; here it is computed at each decision point by comparing two Positions that are always available. Hutton & Meijer's choice operator has no such notion: it concatenates both alternatives' results. |
| The `Store` / `Position` split: one input object per parse, cursors compared by identity | Own. The nearest kin is Parsec's and Megaparsec's parser state, which pairs the remaining input with a source position | Those keep the remaining input in the state; here the input is never resliced, and the Store exists to give the comparison in `made_progress` something to be relative to. |
| Lazy `adapt`: the parse result is a `Node` tree with spans, and `force` is the fold that builds values | Lossless concrete syntax trees: Roslyn's [red-green trees](https://ericlippert.com/2012/06/08/red-green-trees/) and rust-analyzer's [rowan](https://rust-lang.github.io/rust-analyzer/syntax/index.html), where the full-fidelity tree is primary and the typed view is derived | Hutton & Meijer build values eagerly through `return` and bind, and nothing remembers where a value came from. Here the builders are the typed view, deferred. |
| Labelled rules as the navigation vocabulary: `children`, `walk`, `select` | tree-sitter's named nodes, where only rules the grammar names appear in the tree a consumer walks | Here the same `label` names an error frame and a tree node, so the names that explain a failure are the names you navigate by. |
| Staged grammars: a parser over a list of an earlier grammar's `Node`s, matched by `kind` | Parsec being polymorphic over its token stream, so a parser can run over a lexer's tokens as readily as over characters | Hutton & Meijer argue the opposite in section 7, that `token` and `junk` make a separate lexer unnecessary. Both are available here; `examples/json_parser.py` is the one-grammar way and `examples/lexer_parser.py` the staged way. |
| Projections: a stage's input assembled from pieces of an earlier one, with a source map per Store (`project`, `Store.pieces`, `source_segments`) | Source maps as compilers keep them through translation phases (C's line splicing before tokenizing), and [tree-sitter-markdown](https://github.com/tree-sitter-grammars/tree-sitter-markdown), whose inline grammar runs over included ranges of the file | Here the map is built from the views the outer grammar already produced, so the derivation is never computed after the fact. A block quote is the motivating case: its content is not a range of the file. Blocks that are a range (headers, paragraphs) are parsed where they lie, in one grammar. |
| An inner stage's errors placed in the outer input | Megaparsec's `region` combinator (since 5.3.0), which rewrites the errors a wrapped parser raises as they pass | Here nothing is rewritten: an error keeps its Store and coordinates like a Node, and is placed through the Stores' source maps when compared or formatted. |
| Whitespace skipped around a token and excluded from its span (`tok`) | The convention in [pest](https://pest.rs) and [chumsky](https://github.com/zesterer/chumsky): padding belongs to the rule outside, the span to the rule inside | Only a convention here; the paper's `token` combinator skips trailing junk and gives it no span, because it has no spans. |

So the lineage is: the vocabulary and the reader monad from Hutton &
Meijer; the commitment rule from Parsec's semantics, by a different
mechanism; the Store and Position split our own; and the parse tree and
staging closer to the lossless-tree and tree-sitter traditions than to
anything in the monadic parsing papers, which build values eagerly and
parse in one pass. The one idea that runs through all of it is the
first design note's: read a fact off what the parse already has, a
Position, a span, a label, rather than carry it by hand.

## License

MIT
