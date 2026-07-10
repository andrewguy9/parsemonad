# parsemonad

A Parsec-style parser combinator library for Python with position-based
backtracking and stack-trace-style error messages.

Most Python parser-combinator libraries either backtrack unconditionally
(silently swallowing real errors deep inside a grammar) or bolt on
backtracking control with a flag that every combinator has to remember to
forward correctly. `parsemonad` takes the Parsec approach instead:
whether a failure should be treated as "just try the next alternative" or
"this is a real error, stop" is decided by comparing *positions* — did
the failing branch consume anything before it died — recomputed fresh at
each decision point, not carried by hand through every wrapper.

## Install

```
pip install parsemonad
```

For development (running the test suite):

```
pip install -e ".[dev]"
pytest
```

## Why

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

## Example: a JSON parser in ~30 lines

```python
import re
from typing import Callable, Dict, List, Union
from parsemonad import (
    BoundedString, ParseResult, Position, adapt, between, either, eof, label,
    lazy, literal, chain, offset_to_location, regex, start_of, until,
)

json_null = adapt(lambda _: None, literal("null"))
json_true = adapt(lambda _: True, literal("true"))
json_false = adapt(lambda _: False, literal("false"))
json_boolean = either(json_true, json_false)

json_number = adapt(lambda s: float(s.slice()), regex(re.compile(r'-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?')))

json_string_open = literal('"')
json_string_body = regex(re.compile(r'(?:[^"\\]+|\\.)*'))
json_string_close = literal('"')
json_string = label("string", between(
    json_string_open,
    adapt(lambda ba: "".join(chunk.slice() for chunk in ba.slice()),
          until(json_string_close, json_string_body)),
    json_string_close))

# Explicit forward declaration for recursive types.
JsonValue = Union[None, bool, float, str, List['JsonValue'], Dict[str, 'JsonValue']]
def make_json_value() -> Callable[[Position[str]], ParseResult[JsonValue, str]]:
    return label("a JSON value", either(
        json_null, json_boolean, json_number, json_string, json_list, json_object,
    ))
json_value = lazy(make_json_value)

json_list_elems = until(literal("]"), json_value, literal(","))
json_list = label("list", adapt(lambda ba: ba.slice(),
                  between(literal("["), json_list_elems, literal("]"))))

json_object_kv = adapt(lambda kv: (kv[0], kv[2]), chain(json_string, literal(":"), json_value))
json_object_elems = adapt(lambda kvs: dict(kvs.slice()), until(literal("}"), json_object_kv, literal(",")))
json_object = label("object", between(literal("{"), json_object_elems, literal("}")))

parse_json = label("JSON", adapt(lambda parts: parts[0], chain(json_value, eof)))
```

`json_value` is defined recursively (a JSON value can contain a list of
JSON values), so it has to be built lazily (`lazy(make_json_value)`) —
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
exactly what `label` and `chain`/`until`'s automatic error-chaining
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

## API

### Core types

| Name | Description |
|---|---|
| `Store(data)` | The one backing sequence (`str`/`list`) a whole parse runs over. Constructed once per parse. |
| `Position(store, index)` | A cursor into a `Store` — `(store, index)`, comparable when two positions share a store. |
| `start_of(data)` | Wraps `data` in a fresh `Store` and returns a `Position` at its start — the usual way to begin a parse. |
| `ParseError(error, offset, cause=None, generic=False)` | A failure: a message, an absolute `(start, end)` offset, and an optional `cause` (the more specific error this one wraps). |
| `ParseResult(v, remaining)` | The result of running a parser: either a success value or a `ParseError`, plus the resulting `Position`. `.is_success()` / `.is_error()` / `.get_value()` / `.get_error()`. |
| `made_progress(start, err)` | True if `err` reflects real progress past `start` — the position comparison `either`/`zero_or_more`/`optional` use to decide whether to swallow a failure or propagate it. |
| `offset_of(position)` | The absolute `(start, end)` offset for a `Position`. |
| `offset_to_location(bounded_string, index)` | Converts an absolute index into a 1-indexed `(line, column)` pair, for presenting an error to a person. |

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

### Generic combinators

| Name | Description |
|---|---|
| `chain(*parsers)` | Runs parsers in sequence, threading the position through each; combines results into a tuple. |
| `either(*parsers)` | Tries alternatives in order; stops at the first success, or the first failure that made real progress. |
| `zero_or_more(parser)` | Repeats `parser` zero or more times; a failure with real progress propagates instead of ending the loop. |
| `one_or_more(parser)` | Like `zero_or_more`, but fails if zero matches occur. |
| `optional(parser, bottom)` | `parser`, or `bottom()` if it fails without progress. A failure with progress still propagates. |
| `until(terminator, element_parser, separator_parser=None)` | Repeatedly parses `element_parser` (optionally separated by `separator_parser`) until `terminator` matches (peeked, not consumed). |
| `between(open_parser, inside_parser, close_parser)` | Parses `inside_parser` bracketed by `open_parser`/`close_parser`, keeping only the inside value. |
| `entire(parser)` | Requires `parser` to consume all remaining input. |
| `eof` | Succeeds only at the end of input; use as the last step of a top-level `chain(...)`. |
| `adapt(bld, parser)` | Transforms a successful parse's value with `bld`. |
| `label(name, parser)` | Wraps a failure with a named frame (`"Failed to parse {name}"`), chaining the original as `.cause`. |
| `lazy(get_parser)` | Defers building a parser until first use — needed for recursive grammars. |
| `uncurry(f)` | Converts an `f(a, b, ...)` into `f((a, b, ...))`, for feeding `chain`'s tuple results into ordinary functions. |

## Design notes

`parsemonad` grew out of a concrete bug: a parser combinator that decides
"has this branch tried and failed, or is it still in progress" purely
from *whether it consumed input*, the way Parsec's `<|>` does, rather
than requiring every combinator to remember and forward a flag. Two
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

## License

MIT
