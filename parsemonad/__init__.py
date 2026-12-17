import warnings
from collections.abc import Generator, Sized
from typing import Any, Callable, Dict, Generic, Iterator, List, NamedTuple, Optional, Set, Type, TypeVar, Tuple, Union

__all__ = [
    # core types
    "Store", "Position", "start_of", "ParseError", "ParseResult",
    "made_progress", "offset_of", "offset_to_location",
    # string primitives
    "literal", "regex", "regex_match", "BoundedString",
    # array/sequence primitives
    "matches", "match_one", "match_while", "match_until",
    "BoundedArray", "BoundedObject",
    # value specs
    "is_a", "keys",
    # generic combinators
    "chain", "either", "zero_or_more", "one_or_more", "optional",
    "many_till", "between", "entire", "reparse", "Reparsed", "kind", "source_span", "eof", "adapt", "label", "lazy", "uncurry",
    # deferred building
    "Span", "Node", "force", "children", "walk", "select",
    "sepby1", "sepby", "chainl1", "chainl", "chainr1", "chainr",
    # context (reader monad)
    "get_context", "with_context",
    # diagnostics
    "format_error", "format_result", "repl",
    # deprecated: see "Deprecated combinators" in the README
    "until",
]

############
# TypeVars #
############

# Type variables which are not constrained.
# Use these to define generic inputs and outputs of parsers.
A = TypeVar("A")
B = TypeVar("B")
C = TypeVar("C")
D = TypeVar("D")
E = TypeVar("E")
F = TypeVar("F")

# Type variables to represent sequences of some kind.
# Use these to define input sequences to sized-parsers.
XS = TypeVar("XS", bound=Sized)
YS = TypeVar("YS", bound=Sized)

######################
# Utility Functions #
######################

from typing import TypeVar, overload
@overload
def uncurry(f: Callable[[A, B], F]) -> Callable[[tuple[A, B]], F]: ...
@overload
def uncurry(f: Callable[[A, B, C], F]) -> Callable[[tuple[A, B, C]], F]: ...
@overload
def uncurry(f: Callable[[A, B, C, D], F]) -> Callable[[tuple[A, B, C, D]], F]: ...
@overload
def uncurry(f: Callable[[A, B, C, D, E], F]) -> Callable[[tuple[A, B, C, D, E]], F]: ...
def uncurry(f):
    def g(args):
        return f(*args)
    return g

####################
# ParseMonad Types #
####################
# An absolute offset range [lo, hi) into whatever backing sequence a
# Bounded* view shares. Every Bounded* type stores absolute start/end
# against one shared backing string/list, so a primitive can always report
# an absolute range here with no extra bookkeeping and no need for
# combinators to know how to compute one. Combinators only ever compare or
# pass through this pair of ints, never inspect XS itself.
Offset = Tuple[int, int]

# The absolute [start, end) range of the backing sequence that one parser
# call consumed: `start` is the Position it began at, `end` the Position it
# returned. Structurally the same pair of ints as Offset, but a different
# thing -- Offset is "from here to the end of the input" and is only used
# to report where an error happened; a Span is a genuine extent of input,
# and it is what every Node records about the rule that produced it. A
# parser that consumed nothing has a Span of (i, i).
Span = Tuple[int, int]

class ParseError(Exception):
    """
    `cause`, when present, is the more specific error this one wraps —
    innermost/most-specific error at the bottom of the chain, following the
    same direction as Python's `raise X from Y`. Combinators that add their
    own grammar-level context (e.g. `label`) set `cause` to the error they
    received rather than discarding it, so a failure can be presented as a
    stack of frames from the exact point of failure outward to the
    top-level construct that was being parsed.

    `generic`, when True, marks that this error carries no information
    beyond "none of several equally-valid options matched" — `either`'s
    own placeholder failure when every branch failed without progress at
    the same offset, and no branch's specific complaint is any more true
    than another's (see `either`'s docstring). `label` uses this to decide
    whether to chain the wrapped error as `cause` (the normal case — it
    adds real information) or absorb it and become the leaf itself (the
    generic case — an extra "caused by: No alternative matched" under an
    already-accurate "Failed to parse a JSON value" says nothing new).

    Whether a repeater/alternative combinator (`either`, `zero_or_more`,
    `optional`) treats a failure as "just didn't match here, move on" or
    as a hard error to propagate is decided by `made_progress`, comparing
    the position a branch started at against where its failure landed —
    not by a flag stored on the error. Earlier versions of this library
    carried that as a `backtrackable` field here, requiring every
    combinator that wrapped an error to remember to forward it correctly;
    see the project's design notes for why that broke twice in practice
    and was replaced.
    """
    def __init__(self, error: str, offset: Offset, cause: Optional['ParseError'] = None, generic: bool = False):
        self.error = error
        self.offset = offset
        self.cause = cause
        self.generic = generic
        super().__init__(f"{error} at {offset}")

class ParseResult(Generic[A, XS]):
    """
    `remaining` is always a `Position[XS]`, not a bare `XS` -- `XS` here
    names the backing sequence type (e.g. `str`, `List[T]`), matching the
    `BXS` convention every combinator signature in this file uses
    (`Callable[[Position[BXS]], ParseResult[A, BXS]]`). `Position` is
    defined later in this file; quoted as a forward reference here.
    """
    def __init__(self, v: A | ParseError, remaining: 'Position[XS]'):
        self.v = v
        self.remaining = remaining
    def is_error(self) -> bool:
        return isinstance(self.v, ParseError)
    def is_success(self) -> bool:
        return not self.is_error()
    def get_error(self) -> 'ParseError':
        if self.is_error():
            return self.v  # type: ignore
        raise ValueError("Not an error")
    def get_tree(self) -> Tuple[A, 'Position[XS]']:
        """
        The raw value and the remaining Position. The raw value of a parse
        that used `adapt` is a tree of Nodes, every build still deferred:
        see `force`, `children` and `select`.
        """
        if self.is_success():
            return self.v, self.remaining  # type: ignore
        raise ValueError("Not a success")
    def get_value(self) -> Tuple[Any, 'Position[XS]']:
        """The built value and the remaining Position: `get_tree` with every deferred build performed."""
        v, remaining = self.get_tree()
        return force(v), remaining
    def __repr__(self) -> str:
        if self.is_success():
            return f"ParseSuccess:{self.v})"
        else:
            return f"ParseError:{self.v}"

##########################
# Store / Position Types #
##########################
# These split what BoundedString/BoundedArray/BoundedObject conflate today:
# a backing sequence that's constant for a whole parse, and a cursor into it
# that's rebuilt at every combinator step. Store is the former; Position is
# the latter. Combinators take a Position as their argument instead of a
# Bounded* view directly -- BoundedString/BoundedArray/BoundedObject remain
# exactly as they are for their other role, holding a self-contained
# *matched value* that outlives the parse.

BXS = TypeVar("BXS", bound=Sized)

class Store(Generic[BXS]):
    """
    The one backing sequence a whole parse runs over -- a raw str/list,
    never resliced. Every Position produced during a parse holds a
    reference to the same Store instance; that shared identity is what
    makes two Positions comparable at all (see Position.__eq__). Two
    Store instances are never compared to each other -- there's exactly
    one per parse, constructed once at the entry point (see start_of).

    A staged parse has one Store per stage: `reparse` makes the next
    stage's Store from the value the stage before it produced, and
    records that Store as `parent`. So from any Store the chain of
    inputs leads back to the original, and a view of an earlier stage's
    input can be parsed in place over the Store that holds it.
    """
    def __init__(self, data: BXS, parent: Optional['Store'] = None):
        self.data = data
        self.parent = parent

    def __len__(self) -> int:
        return len(self.data)
    def slice(self, lo: int, hi: int) -> BXS:
        """The one place a sub-sequence is ever materialized from the backing data."""
        return self.data[lo:hi]  # type: ignore[index]
    def __repr__(self) -> str:
        return f"Store({self.data!r})"

class Position(Generic[BXS]):
    """
    A cursor into a Store: how far into the backing sequence a parse has
    gotten, nothing else. Two Positions are only meaningfully comparable
    when they reference the *same* Store (`is`-identity, not structural
    equality of the underlying data) -- comparing Positions from unrelated
    parses is a programming error, not a meaningful "false."

    `end` is where the input stops for this parse: the Store's length
    normally, or less when `reparse` runs an inner grammar over a window
    of the outer input in place. Every primitive reads its input bound
    from `end`, never from the Store's length, so a parse inside a window
    sees end-of-input at the window's edge while its Positions, spans and
    error offsets stay in the Store's own coordinates.
    """
    def __init__(self, store: Store[BXS], index: int, end: Optional[int] = None):
        if end is None:
            end = len(store)
        if not (0 <= index <= end <= len(store)):
            raise ValueError("Position index out of range for its Store")
        self.store = store
        self.index = index
        self.end = end
    def advance(self, n: int) -> 'Position[BXS]':
        return Position(self.store, self.index + n, self.end)
    def remaining_len(self) -> int:
        return self.end - self.index
    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Position)
                and self.store is other.store
                and self.index == other.index)
    def __repr__(self) -> str:
        return f"Position({self.index}/{self.end})"

def start_of(data: BXS) -> Position[BXS]:
    """Wraps raw data in a fresh Store and returns a Position at its start -- the usual way to begin a parse."""
    return Position(Store(data), 0)


#############################
# String matching Functions #
#############################

class BoundedString:
    def __init__(self,
                 s: str,
                 start: Optional[int] = None,
                 end: Optional[int] = None):
        self.s = s
        self.start = start if start is not None else 0
        self.end = end if end is not None else len(s)
        if self.start < 0 or self.end > len(s) or self.start > self.end:
            raise ValueError("Invalid bounds for BoundedString")

    def __len__(self) -> int:
        return self.end - self.start
    def slice(self) -> str:
        return self.s[self.start:self.end]
    def advance(self, n: int) -> 'BoundedString':
        if n < 0 or self.start + n > self.end:
            raise ValueError("Cannot advance beyond bounds")
        return BoundedString(self.s, self.start + n, self.end)
    def split_at(self, n: int) -> Tuple['BoundedString', 'BoundedString']:
        if n < 0 or self.start + n > self.end:
            raise ValueError("Cannot split beyond bounds")
        left = BoundedString(self.s, self.start, self.start + n)
        right = BoundedString(self.s, self.start + n, self.end)
        return left, right
    def startswith(self, prefix: str) -> bool:
        if len(prefix) > len(self):
            return False
        return self.s.startswith(prefix, self.start, self.end)
    def __repr__(self) -> str:
        return f"BoundedStr {self.start}:{self.end} '{self.slice()[0:10]}...'"
    def __str__(self) -> str:
        return self.slice()

Location = Tuple[int, int] # (line_number, column), both 1-indexed.

def offset_to_location(bs: BoundedString, index: int) -> Location:
    """
    Converts an absolute character index into `bs`'s backing string into a
    1-indexed (line_number, column) pair, for presenting a ParseError.offset
    to a person. This is presentation logic, not parsing logic: it is not
    used anywhere in the combinators or primitives above, and takes the
    original source text as an explicit argument rather than relying on
    anything the parser core tracks.
    """
    if index < 0 or index > len(bs.s):
        raise ValueError("index out of range for the given BoundedString's source")
    line = bs.s.count("\n", 0, index) + 1
    last_newline = bs.s.rfind("\n", 0, index)
    column = index - last_newline # last_newline is -1 when there's no prior "\n", giving column = index + 1.
    return line, column

def literal(expected: str
            ) -> Callable[[Position[str]], ParseResult[BoundedString, str]]:
    """
    Returns a parser that matches the expected text at the start of the input Position.
    On mismatch, returns an error message and consumes no input.
    """
    def parses_literal(p: Position[str]) -> ParseResult[BoundedString, str]:
        if p.store.data.startswith(expected, p.index, p.end):
            selected = BoundedString(p.store.data, p.index, p.index + len(expected))
            return ParseResult(selected, p.advance(len(expected)))
        return ParseResult(ParseError(f'Expected "{expected}"', (p.index, len(p.store))), remaining=p)
    return parses_literal

import re
def regex_match(pat: re.Pattern,
          ) -> Callable[[Position[str]], ParseResult[re.Match, str]]:
    """
    Returns a parser that matches the given regex pattern at the start of the input Position.
    The re.Match object is returned with the remaining input.
    On mismatch, returns a ParseError.

    Note that because of how Pattern.match works, the '^' anchor is implicit, and should not be included in your patterns.
    """
    if pat.pattern.startswith('^'):
        pass # raise ValueError("Regex pattern should not start with '^', it is implicit.")
    def parses_regex_match(p: Position[str]) -> ParseResult[re.Match, str]:
        m = pat.match(p.store.data, p.index, p.end)
        if m:
            return ParseResult(m, p.advance(m.end() - p.index))
        return ParseResult(ParseError(f"Regex '{pat.pattern}' did not match.", (p.index, len(p.store))), p)
    return parses_regex_match

def regex(pat: re.Pattern,
          group: int = 0,
          ) -> Callable[[Position[str]], ParseResult[BoundedString, str]]:
    """
    Returns a parser that matches the given regex pattern at the start of the input Position.
    The BoundedString for the specified group is returned, along with the remaining input.

    On mismatch, returns a ParseError.
    Note that because of how Pattern.match works, the '^' anchor is implicit, and should not be included in your patterns.
    """
    match_parser = regex_match(pat)
    def parses_regex(p: Position[str]) -> ParseResult[BoundedString, str]:
        result = match_parser(p)
        if result.is_error():
            return ParseResult(result.get_error(), p)
        m, remaining = result.get_tree()
        start, end = m.span(group)
        return ParseResult(BoundedString(p.store.data, start, end), remaining)
    return parses_regex

############################
# Array matching functions #
############################

T = TypeVar('T')
# TODO it BoundedArray had an iterator, we could remove slice calls in list comprehensions, or in some test evaluations.
class BoundedArray(Generic[T]):
    def __init__(self,
                 l: Optional[List[T]] = None,
                 start: Optional[int] = None,
                 end: Optional[int] = None):
        self.l = l if l is not None else []
        self.start = start if start is not None else 0
        self.end = end if end is not None else len(self.l)
        if self.start < 0 or self.end > len(self.l) or self.start > self.end:
            raise ValueError("Invalid bounds for BoundedArray")

    def __len__(self) -> int:
        return self.end - self.start
    def slice(self) -> List[T]:
        return self.l[self.start:self.end]
    def advance(self, n: int) -> 'BoundedArray[T]':
        if n < 0 or self.start + n > self.end:
            raise ValueError("Cannot advance beyond bounds")
        return BoundedArray(self.l, self.start + n, self.end)
    def split_at(self, n: int) -> Tuple['BoundedArray[T]', 'BoundedArray[T]']:
        if n < 0 or self.start + n > self.end:
            raise ValueError("Cannot split beyond bounds")
        left = BoundedArray(self.l, self.start, self.start + n)
        right = BoundedArray(self.l, self.start + n, self.end)
        return left, right
    def __repr__(self) -> str:
        return f"[{self.start}:{self.end}]({str(self.slice())})"
    def __str__(self) -> str:
        return str(self.slice())
    def __getitem__(self, index):
        if isinstance(index, int):
            if index < 0: # Negative index
                index += self.end - self.start
            if not (0 <= index < self.end - self.start):
                raise IndexError("index out of range")
            return self.l[self.start + index]
        elif isinstance(index, slice):
            # Translate slice relative to this view
            length = self.end - self.start
            start, stop, step = index.indices(length)
            if step != 1:
                raise ValueError("slicing with step is not supported")
            return BoundedArray(self.l, self.start + start, self.start + stop)
        else:
            raise TypeError("indices must be integers or slices")

def match_while(pred: Callable[[T], bool]) -> Callable[[Position[List[T]]], ParseResult[BoundedArray[T], List[T]]]:
    def parses_while(p: Position[List[T]]) -> ParseResult[BoundedArray[T], List[T]]:
        n = 0
        while p.index + n < p.end and pred(p.store.data[p.index + n]):
            n += 1
        matched = BoundedArray(p.store.data, p.index, p.index + n)
        return ParseResult(matched, p.advance(n))
    return parses_while

def match_until(
        condition: Callable[[B], bool],
        reducer: Callable[[B, A], B],
        initial: Callable[[], B]
) -> Callable[[Position[List[A]]], ParseResult[BoundedArray[A], List[A]]]:
    def parses_until(p: Position[List[A]]) -> ParseResult[BoundedArray[A], List[A]]:
        acc = initial()
        remaining_len = p.remaining_len()
        for n in range(remaining_len):
            a = p.store.data[p.index + n]
            acc = reducer(acc, a)
            if condition(acc):
                break
        else:
            # Condition never met; consume all input.
            n = remaining_len
        selected = BoundedArray(p.store.data, p.index, p.index + n)
        return ParseResult(selected, p.advance(n))
    return parses_until

def matches(pred: Callable[[T], bool]) -> Callable[[Position[List[T]]], ParseResult[T, List[T]]]:
    def parses_with_pred(p: Position[List[T]]) -> ParseResult[T, List[T]]:
        if p.remaining_len() == 0:
            return ParseResult(ParseError("Unexpected end of input", (p.index, len(p.store))), p)
        x = p.store.data[p.index]
        if pred(x):
            return ParseResult(x, p.advance(1))
        else:
            return ParseResult(ParseError(f"{x} did not matched expectations for {pred.__name__}", (p.index, len(p.store))), p)
    return parses_with_pred

def match_one(p: Position[List[T]]) -> ParseResult[T, List[T]]:
    if p.remaining_len() == 0:
        return ParseResult(ParseError("Unexpected end of input", (p.index, len(p.store))), p)
    x = p.store.data[p.index]
    return ParseResult(x, p.advance(1))

##################
# Object Parsers #
##################

K = TypeVar('K')
V = TypeVar('V')
class BoundedObject(Generic[K, V]):
    """
    A view into a dictionary which allows for incremental processing of key-value pairs.
    """
    def __init__(self,
                 obj: Dict[K, V],
                 ba: Optional[BoundedArray[Tuple[K, V]]] = None,
    ):
        self.obj = obj # Keep unused.
        if ba is None:
            items = list(obj.items())
            ba = BoundedArray(items)
            self.ba = ba
        else:
            self.ba = ba

    def __len__(self) -> int:
        return len(self.ba)
    def slice(self) -> List[Tuple[K, V]]:
        return self.ba.slice()
    def advance(self, n: int) -> 'BoundedObject[K, V]':
        return BoundedObject(self.obj, self.ba.advance(n))
    def split_at(self, n: int) -> Tuple['BoundedObject[K, V]', 'BoundedObject[K, V]']:
        left, right = self.ba.split_at(n)
        return BoundedObject(self.obj, left), BoundedObject(self.obj, right)
    def __repr__(self) -> str:
        return f"BoundedObject {self.ba.start}:{self.ba.end} '{self.slice()[0:3]}...'"
    def __str__(self) -> str:
        return str(self.slice())
    def __getitem__(self, index):
        return self.ba[index]
# TODO this is not parser-ific
    def __iter__(self) -> Generator[K, None, None]:
        for k, v in self.obj.items():
            yield k

################
# Value Specs  #
################
# A dict's keys aren't a sequence -- there's no Position to walk a cursor
# through, no "next token," nothing to backtrack over -- so the
# Position-threading combinators above don't apply. What still carries
# over is ParseError's .cause chain: a spec here is Callable[[Any], A]
# that raises ParseError (with chained .cause) instead of returning
# ParseResult, since there's no remaining Position to hand back. This is
# clojure.spec's s/keys: validate a fixed, known set of keys directly
# against a dict, order-independent -- a different job from BoundedObject
# above, which is the s/map-of analogue for an open-ended, homogeneous
# sequence of entries.

def is_a(t: Type[A]) -> Callable[[Any], A]:
    """A value-level spec: the value itself, if isinstance(v, t), else a ParseError."""
    def spec(v: Any) -> A:
        if not isinstance(v, t):
            raise ParseError(f"expected {t.__name__}, got {v!r}", (0, 0))
        return v
    spec.__name__ = t.__name__
    return spec

def keys(name: str,
         req: Dict[str, Callable[[Any], Any]],
         opt: Dict[str, Callable[[Any], Any]] = {},
         ) -> Callable[[Any], Dict[str, Any]]:
    """
    clojure.spec's s/keys: every key in req must be present in the dict
    and pass its spec; keys in opt are checked only if present. The
    (0, 0) offset on every ParseError here is a deliberate stand-in for
    "no position" -- a dict has no source text for format_error's caret
    math, so only ParseError.cause is meaningful for a spec failure, not
    format_error/format_result (both string-only).
    """
    def spec(d: Any) -> Dict[str, Any]:
        if not isinstance(d, dict):
            raise ParseError(f"{name}: expected a dict, got {d!r}", (0, 0))
        out = {}
        for k, value_spec in {**req, **opt}.items():
            if k not in d:
                if k in req:
                    raise ParseError(f"{name}: missing required key {k!r}", (0, 0))
                continue
            try:
                out[k] = value_spec(d[k])
            except ParseError as e:
                raise ParseError(f"{name}: bad value for {k!r}", (0, 0), cause=e) from e
        return out
    return spec

#######################
# Generic Combinators #
#######################

# TODO and - run same XS on multiple parsers
# TODO or - run same XS on multiple parsers

@overload
def chain(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[Tuple[A,B], BXS]]: ...
@overload
def chain(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[Tuple[A,B,C], BXS]]: ...
@overload
def chain(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
    parser4: Callable[[Position[BXS]], ParseResult[D, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[Tuple[A,B,C,D], BXS]]: ...
@overload
def chain(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
    parser4: Callable[[Position[BXS]], ParseResult[D, BXS]],
    parser5: Callable[[Position[BXS]], ParseResult[E, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[Tuple[A,B,C,D,E], BXS]]: ...
def chain(
        *parsers,
    ):
    """
    Returns a parser that applies each parser in sequence, passing the remaining position from one to the next.
    If any parser fails, returns its error.
    If all parsers succeed, combines their results using the builder function `bld`.
    On success returns the combined result and the remaining position from the last parser.

    The first parser's failure is returned exactly as reported. Once at
    least one parser in the chain has already succeeded, a later parser's
    failure means the chain as a whole has made a commitment by that
    point: `made_progress`, which is what an enclosing `either`/
    `zero_or_more` actually checks, will correctly report progress since
    `chain` always rewinds to its own starting position `s` on failure
    (see `return ParseResult(err, s)` below) while the failure's own
    offset reflects how far the failing step got.
    """
    def parses_chain(p):
        current = p
        results = []
        for parser in parsers:
            result = parser(current)
            if result.is_error():
                return ParseResult(result.get_error(), p)
            value, remaining = result.get_tree()
            results.append(value)
            current = remaining
        combined = tuple(results)
        return ParseResult(combined, current)
    return parses_chain

def offset_of(p: Position[BXS]) -> Offset:
    """
    The absolute Offset for a Position: always a genuine position in the
    original backing sequence, unconditionally -- unlike the old
    `getattr(s, 'start', 0)` duck-typing this replaced, every Position
    always has a real `.index` and a real `Store`, so there's no fallback
    case left to handle.
    """
    return (p.index, len(p.store))

def _deepest_offset(err: ParseError) -> int:
    """
    The start offset of the innermost (most specific) cause in `err`'s
    chain. A wrapper like `label` reports its *own* offset as
    `offset_of(p)` -- `p` being the position `label` itself started at,
    not the position its wrapped parser's failure actually reached. That
    number is a genuine absolute position (never a relative-to-remainder
    fallback), but it's the wrong one for "how far did parsing get": it's
    always `label`'s own starting position, which by construction can
    never be past the position an enclosing `either` started a branch at.
    The real "how far did it get" signal is at the bottom of the `cause`
    chain, where the primitive that actually failed reports where it died.
    """
    while err.cause is not None:
        err = err.cause
    return err.offset[0]

def made_progress(start: Position[BXS], err: ParseError) -> bool:
    """
    True if `err` -- a failure produced by trying a branch starting at
    `start` -- reflects real progress past `start`, i.e. the branch
    consumed at least one item before failing, rather than failing
    immediately at its own starting position.

    This is the Parsec-style way to decide whether an enclosing
    `either`/`zero_or_more`/`optional` should silently move past this
    failure or propagate it as a hard error: recompute the answer fresh
    from two positions that are always available anyway -- where a branch
    started, and where its failure says it got to -- rather than trusting
    a flag that would have to be forwarded correctly by every wrapper
    between where a failure occurred and where this decision is made.

    Compares against `_deepest_offset(err)`, not `err.offset` directly --
    a `label`-wrapped error's own offset is where `label` started, not
    where the wrapped parser's failure actually reached (see
    `_deepest_offset`'s docstring). Every offset in the chain is a
    genuine absolute position, so this is still a plain position
    comparison once you're reading the right one -- just via a walk to
    the bottom of `.cause` rather than the top-level field.
    """
    return _deepest_offset(err) > start.index

@overload
def either(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
) -> Callable[[Position[BXS]], ParseResult[A, BXS]]: ...
@overload
def either(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
) -> Callable[[Position[BXS]], ParseResult[Union[A, B], BXS]]: ...
@overload
def either(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
) -> Callable[[Position[BXS]], ParseResult[Union[A, B, C], BXS]]: ...
@overload
def either(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
    parser4: Callable[[Position[BXS]], ParseResult[D, BXS]],
) -> Callable[[Position[BXS]], ParseResult[Union[A, B, C, D], BXS]]: ...
@overload
def either(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
    parser4: Callable[[Position[BXS]], ParseResult[D, BXS]],
    parser5: Callable[[Position[BXS]], ParseResult[E, BXS]],
) -> Callable[[Position[BXS]], ParseResult[Union[A, B, C, D, E], BXS]]: ...
@overload
def either(
    parser1: Callable[[Position[BXS]], ParseResult[A, BXS]],
    parser2: Callable[[Position[BXS]], ParseResult[B, BXS]],
    parser3: Callable[[Position[BXS]], ParseResult[C, BXS]],
    parser4: Callable[[Position[BXS]], ParseResult[D, BXS]],
    parser5: Callable[[Position[BXS]], ParseResult[E, BXS]],
    parser6: Callable[[Position[BXS]], ParseResult[F, BXS]],
) -> Callable[[Position[BXS]], ParseResult[Union[A, B, C, D, E, F], BXS]]: ...
def either(
    *parsers,
):
    """
    Returns a consuming-parser that tries each parser in order.
    The return type is the union of the individual parser return types (via overloads).

    A branch that made real progress before failing (see `made_progress`
    — i.e. it committed to matching, via `chain`, and then failed partway
    through) is not a candidate to silently move past: it propagates
    immediately as either's result, and no later branches are tried.

    If every branch fails without progress, either does not guess at
    which branch's error is most relevant — the branches are mutually
    exclusive alternatives, not degrees of the same attempt, so no single
    branch's specific complaint is actually more true than any other's.
    It reports its own generic "no alternative matched" error instead.
    Wrap the whole `either(...)` in `label(name, ...)` to give that
    generic failure a meaningful name (e.g. `label("a JSON value",
    either(...))`).
    """
    def pares_either(p: Position[BXS]) -> ParseResult[object, BXS]:
        assert len(parsers) > 0
        for parser in parsers:
            result = parser(p)
            if result.is_success():
                return result
            err = result.get_error()
            if made_progress(p, err):
                return ParseResult(err, p)
        return ParseResult(ParseError("No alternative matched", offset_of(p), generic=True), p)
    return pares_either

def entire(
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
        """
        Returns a parser that wraps a consuming-parser.
        If the consuming-parser fails, return its error.
        If the consuming-parser consumes all input and succeeds, returns its result, and empty remaining input.
        If the consuming-parser succeeds but does not consume all input, returns an error.
        """
        def parses_entire(p: Position[BXS]) -> ParseResult[A, BXS]:
            result = parser(p)
            if result.is_error():
                return ParseResult(result.get_error(), p)
            value, remaining = result.get_tree()
            if remaining.remaining_len() != 0:
                # Every Position has a real absolute offset via offset_of,
                # so entire() doesn't need a relative-to-remainder
                # fallback here.
                return ParseResult(ParseError(f"Expected to consume all input, but {remaining.remaining_len()} items remain.", offset_of(remaining)), p)
            return ParseResult(value, remaining)
        return parses_entire


def _rebase_error(err: ParseError, to_outer: Callable[[int], int], end: int, annotate: bool) -> ParseError:
    """
    Copies `err`'s chain with every frame's offset moved to the outer
    Store by `to_outer`. With `annotate`, the deepest frame's message
    keeps its own offset, for when `to_outer` cannot place it precisely.
    """
    frames: List[ParseError] = []
    e: Optional[ParseError] = err
    while e is not None:
        frames.append(e)
        e = e.cause
    rebuilt: Optional[ParseError] = None
    for f in reversed(frames):
        msg = f.error
        if rebuilt is None and annotate:
            msg = f"{msg} (at offset {f.offset[0]} of the reparsed text)"
        rebuilt = ParseError(msg, (to_outer(f.offset[0]), end), rebuilt, f.generic)
    assert rebuilt is not None
    return rebuilt


def reparse(
        derive: Callable[[A], D],
        inner: Callable[[Position[D]], ParseResult[B, D]],
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        locate: Optional[Callable[[D, int], int]] = None,
        ) -> Callable[[Position[BXS]], ParseResult['Reparsed', BXS]]:
    """
    Runs `parser`, then runs `inner` over `derive(value)`, and gives
    `Reparsed(outer=value, inner=inner_value)`. This is two-stage
    parsing as one rule: a lexer feeding a parser, or a line-oriented
    block grammar whose blocks' text is parsed again by a character-
    oriented inline grammar. Written as a rule rather than as a call
    inside a builder, the second stage's Nodes hang under the first
    stage's in the parse tree, are found by `children`/`select`, and are
    forced with it.

    `derive` receives `parser`'s raw value; use `force` on it if it holds
    Nodes. It returns the input for `inner`. If that is a view of the
    outer input (a BoundedString or BoundedArray over the same data, as
    a regex group or a consumed token is), `inner` runs in place, over
    that window of the same Store: its Nodes' spans and its errors are
    in the outer coordinates already, and no `locate` is needed.
    Otherwise (a lexer's token list, say) `inner` runs over a fresh
    Store of the derived input.

    The inner Nodes' spans are in the derived Store's coordinates, and
    their `.store` says which Store that is. `inner` need not consume
    all of the derived input; wrap it in `entire` if it must.

    If `inner` fails over a fresh Store, its offsets are into that Store
    and mean nothing in the outer one, so the failure is re-based.
    `locate(derived, i)` gives the outer index for derived index `i`,
    and every frame is placed by it. When the derived input is a list of
    Nodes (a lexer's tokens), the default `locate` is where token `i`
    begins, by `source_span`. Otherwise, without `locate`, every frame
    is placed at `parser`'s start and the deepest frame's message keeps
    the inner offset.
    """
    def parses_reparse(p: Position[BXS]) -> ParseResult['Reparsed', BXS]:
        result = parser(p)
        if result.is_error():
            return result
        value, remaining = result.get_tree()
        derived = derive(value)
        if isinstance(derived, (BoundedString, BoundedArray)):
            # A window of an input already parsed: this stage's, or an
            # earlier stage's reached through the Nodes in `value`. Parse
            # it in place, over that Store. The inner Nodes and any error
            # are in that input's coordinates already.
            store = _store_over(_backing(derived), p.store)
            inner_result = inner(Position(store, derived.start, derived.end))
            if inner_result.is_error():
                return ParseResult(inner_result.get_error(), p)
            inner_value, _ = inner_result.get_tree()
            return ParseResult(Reparsed(value, inner_value), remaining)
        store = Store(derived, parent=p.store)
        inner_result = inner(Position(store, 0))
        if inner_result.is_error():
            err = inner_result.get_error()
            where = locate
            if where is None and isinstance(derived, list) and derived and all(isinstance(t, Node) for t in derived):
                where = _locate_tokens
            if where is None:
                rebased = _rebase_error(err, lambda i: p.index, len(p.store), annotate=True)
            else:
                rebased = _rebase_error(err, lambda i: where(derived, i), len(p.store), annotate=False)
            return ParseResult(rebased, p)
        inner_value, _ = inner_result.get_tree()
        return ParseResult(Reparsed(value, inner_value), remaining)
    return parses_reparse

class Reparsed(NamedTuple):
    """What `reparse` gives: the first stage's value and the second's."""
    outer: Any
    inner: Any

def _locate_tokens(tokens: List['Node'], i: int) -> int:
    """Where index `i` of a token list is in the source the tokens are over."""
    if i < len(tokens):
        return source_span(tokens[i])[0]
    return source_span(tokens[-1])[1] if tokens else 0

def kind(name: str) -> Callable[[Position[List['Node']]], ParseResult['Node', List['Node']]]:
    """
    Over a list of Nodes (an earlier stage's tokens or lines), matches
    one Node that a `label(name, ...)` rule produced, and gives it.
    """
    def is_kind(tok: Any) -> bool:
        return isinstance(tok, Node) and name in tok.names
    is_kind.__name__ = f"a {name!r} token"
    return matches(is_kind)

def source_span(node: 'Node') -> 'Span':
    """
    Where a Node is in the original input, whichever stage made it. A
    Node parsed in place, or over the input itself, spans itself. A Node
    over a list of earlier Nodes (a parser over a lexer's tokens, a block
    grammar over lines) spans from the first Node it consumed to the
    last, in their source, recursively. A Node that consumed nothing
    spans the point where the next Node begins.
    """
    lo, hi = node.span
    data = node.store.data
    if isinstance(data, list) and data and all(isinstance(t, Node) for t in data):
        if hi > lo:
            return (source_span(data[lo])[0], source_span(data[hi - 1])[1])
        return (_locate_tokens(data, lo),) * 2
    return (lo, hi)

def _backing(view: Any) -> Any:
    """The sequence a BoundedString/BoundedArray is a window of."""
    return view.s if isinstance(view, BoundedString) else view.l

def _store_over(data: Any, store: Store) -> Store:
    """
    The Store holding `data`: this one, or an ancestor of it. A window
    of an input no stage parsed gets a fresh Store.
    """
    st: Optional[Store] = store
    while st is not None:
        if st.data is data:
            return st
        st = st.parent
    return Store(data)


def eof(p: Position[BXS]) -> ParseResult[None, BXS]:
    """
    Succeeds, consuming nothing, only when `p` is at the end of its Store.
    Fails otherwise.

    Unlike `entire`, this is a primitive, not a combinator wrapping another
    parser — so use it as the last step of a `chain`, e.g.
    `chain(json_value, eof)`, to require that a parser consumed all of its
    input. The failure's offset is always a real absolute position, the
    same as `literal`/`regex`/`matches` report, via `offset_of`.
    """
    if p.remaining_len() == 0:
        return ParseResult(None, p)
    return ParseResult(ParseError(f"Expected end of input, but {p.remaining_len()} items remain.", offset_of(p)), p)

# TODO whats funny about is we are measuring the length of the output, not the input.
# TODO zero_or_more is doing matches and adapt. Except that it takes a parser not a predicate/functor pair.
def zero_or_more(
    parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
) -> Callable[[Position[BXS]], ParseResult[BoundedArray[A], BXS]]:
    """
    Returns a sized-parser that wraps an input sized-parser.
    As long as the wrapped parser succeeds and the input is not exhausted, repeatedly
    applies it to the remaining input. Returns the results in a list along with the remaining input.

    A failure from the wrapped parser that made no progress (the ordinary
    case: it just didn't match here — see `made_progress`) ends the loop
    without failing zero_or_more itself, so be careful to use it only when
    that is the desired behavior.

    A failure that made real progress before dying (the wrapped parser
    committed via `chain` and then failed partway through) is NOT treated
    as "no more elements" — it propagates as zero_or_more's own failure,
    with the triggering error attached as `cause`. This is what makes
    something like "match a separator, then commit to an element" report a
    real error at the point a comma is followed by garbage, instead of
    silently deciding the list ended right before the comma.

    Uses `made_progress` compared against `current` -- the position at
    the start of *this* iteration's attempt, not `p` where zero_or_more
    as a whole began -- since that's the position the failing attempt
    actually started from.
    """
    def parse_zero_or_more(p: Position[BXS]) -> ParseResult[BoundedArray[A], BXS]:
        results: List[A] = []
        current = p
        while current.remaining_len() > 0:
            result = parser(current)
            if result.is_error():
                err = result.get_error()
                if made_progress(current, err):
                    return ParseResult(err, p)
                break
            value, remaining = result.get_tree()
            if remaining == current:
                # Parser matched but didn't consume anything. Position
                # defines __eq__ (same Store, same index), so this is a
                # clean equality check, not a length-comparison
                # workaround.
                break
            results.append(value)
            current = remaining
        b_results = BoundedArray(results)
        return ParseResult(b_results, current)
    return parse_zero_or_more

# TODO whats funny about is we are measuring the length of the output, not the input.
def one_or_more(
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
) -> Callable[[Position[BXS]], ParseResult[BoundedArray[A], BXS]]:
    """
    Returns a sized-parser that wraps an input sized-parser.
    As long as the wrapped parser succeeds and the input is not exhaused, repeatedly
    applies it to the remaining input. Collects returns the results in a list along with the remaining input.

    If the input parser fails on the first attempt, returns an error.
    Unlike zero_or_more, the output of bld must be Sized so we know if one or
    more elements are present.

    If the wrapped parser fails with real progress partway through (see
    zero_or_more), that failure propagates as-is rather than being
    replaced by the generic "got zero" message below, since it's a more
    specific, more useful error than one_or_more could construct itself.
    """
    pzom = zero_or_more(parser)
    def parses_one_or_more(p: Position[BXS]) -> ParseResult[BoundedArray[A], BXS]:
        result = pzom(p)
        if result.is_error():
            return result # a failure with real progress from zero_or_more; propagate as-is.
        value, remaining = result.get_tree()
        if len(value) == 0:
            return ParseResult(ParseError("Expected one or more matches, got zero.", offset_of(p)), p)
        return ParseResult(value, remaining)
    return parses_one_or_more

# TODO it seems weird to need a bottom function. But we can't make a success parseresult without a value.
def optional(
        parser: Callable[[Position[BXS]], ParseResult[B, BXS]],
        bottom: Callable[[], B],
) -> Callable[[Position[BXS]], ParseResult[B, BXS]]:
    """
    Returns a consuming-parser that wraps an input consuming-parser.
    If the input parser returns an error that made no progress (see
    `made_progress`), returns the result of calling `bottom`, with
    original input (consumes nothing).

    Otherwise returns the result of the input parser, and the remaining input.
    This parser never fails on a no-progress inner failure, so be careful
    to use it only when that is the desired behavior. A failure that made
    real progress (the wrapped parser committed via `chain` and then
    failed) propagates as optional's own failure instead: the wrapped
    parser matched enough to no longer be "optional," so this is a real
    error, not evidence the optional thing is simply absent.
    """
    def parse_optional(p: Position[BXS]) -> ParseResult[B, BXS]:
        result = parser(p)
        if result.is_success():
            return result
        err = result.get_error()
        if made_progress(p, err):
            return result
        return ParseResult(bottom(), p)
    return parse_optional

#####################
# Deferred building #
#####################
# `adapt` does not call its builder. It returns a Node: the builder, the
# value the wrapped parser produced, and the Span of input the rule
# consumed. Since `chain` returns tuples of its parts' values and the
# repetition combinators return arrays of them, the raw result of a parse
# is a tree of Nodes down to the BoundedString leaves, which are views
# onto the input: a concrete syntax tree mirroring the grammar, with a
# position at every rule and nothing discarded. `force` is the fold that
# performs the builds, children first, giving the value the grammar's
# builders describe. Until then the tree is there to be looked at.

class Node(Generic[A]):
    """
    A build that has not happened yet. `bld` is the builder `adapt` was
    given, `value` is what the wrapped parser produced (it may contain
    Nodes from inner adapts), `span` is the [start, end) range of the Store
    the rule consumed, `store` is that Store, and `names` are the names of
    the `label`s directly around this rule, innermost first (empty for an
    unlabelled rule). `force(node)` performs the build and caches it;
    `node.span`, `node.text()` and the structure under `node.value` are
    available without building anything.
    """
    __slots__ = ("bld", "value", "span", "store", "names", "_built")
    _UNBUILT = object()

    def __init__(self, bld: Callable[[Any], A], value: Any, span: Span, store: Store, names: Tuple[str, ...] = ()):
        self.bld = bld
        self.value = value
        self.span = span
        self.store = store
        self.names = names
        self._built = Node._UNBUILT

    @property
    def name(self) -> Optional[str]:
        """The innermost label's name, or None for an unlabelled rule."""
        return self.names[0] if self.names else None

    def text(self) -> Any:
        """The input this rule consumed, as a slice of the Store's data."""
        return self.store.data[self.span[0]:self.span[1]]

    def force(self) -> A:
        return force(self)

    def __repr__(self) -> str:
        tag = "/".join(self.names) if self.names else getattr(self.bld, "__name__", "adapt")
        return f"Node({tag!s} {self.span[0]}:{self.span[1]})"


def _identity(v):
    return v


def force(x: Any) -> Any:
    """
    Performs every deferred build in `x`: a Node becomes its builder
    applied to its forced value (cached on the Node); the tuples, lists,
    arrays and dicts the combinators produce are rebuilt around their
    forced contents; anything else is returned as is. A value containing
    no Nodes is returned unchanged, same object.
    """
    if isinstance(x, Node):
        if x._built is Node._UNBUILT:
            x._built = x.bld(force(x.value))
        return x._built
    if isinstance(x, tuple):
        forced = tuple(force(v) for v in x)
        if all(a is b for a, b in zip(forced, x)):
            return x
        return type(x)(*forced) if hasattr(x, "_fields") else forced
    if isinstance(x, list):
        forced = [force(v) for v in x]
        return x if all(a is b for a, b in zip(forced, x)) else forced
    if isinstance(x, BoundedArray):
        forced = [force(v) for v in x.l]
        return x if all(a is b for a, b in zip(forced, x.l)) else BoundedArray(forced, x.start, x.end)
    if isinstance(x, dict):
        forced = {k: force(v) for k, v in x.items()}
        return x if all(forced[k] is v for k, v in x.items()) else forced
    return x


def _nodes_in(x: Any) -> List[Node]:
    if isinstance(x, Node):
        return [x]
    if isinstance(x, (tuple, list)):
        return [n for v in x for n in _nodes_in(v)]
    if isinstance(x, BoundedArray):
        return _nodes_in(x.slice())
    if isinstance(x, dict):
        return _nodes_in(list(x.values()))
    return []


def _named_in(nodes: List[Node]) -> List[Node]:
    out: List[Node] = []
    for n in nodes:
        out += [n] if n.names else _named_in(_nodes_in(n.value))
    return out


def children(node: Node) -> List[Node]:
    """
    The labelled Nodes directly under `node`, in source order. Unlabelled
    Nodes (the adapts inside `tok`, punctuation, a builder that only
    reshapes a tuple) are looked through: their labelled descendants are
    `node`'s children. Labelled rules are the structure of the tree; the
    rest is plumbing, still there under `node.value` for anyone debugging
    a grammar.
    """
    return _named_in(_nodes_in(node.value))


def walk(node: Node) -> Iterator[Node]:
    """`node` and every labelled Node below it, depth first, in source order."""
    yield node
    for child in children(node):
        yield from walk(child)


def select(node: Node, *names: str) -> List[Node]:
    """
    The Nodes below `node` matching a path of label names, in source order.
    Each name matches a labelled descendant (not only a child) of the
    previous match, like XPath's `//`: `select(tree, "object", "string")`
    gives every string anywhere inside an object. A Node with several
    labels matches any of them.
    """
    found = [node]
    for name in names:
        seen: Set[int] = set()
        step: List[Node] = []
        for n in found:
            for d in walk(n):
                if d is not n and name in d.names and id(d) not in seen:
                    seen.add(id(d))
                    step.append(d)
        found = step
    return found


def adapt(
        bld: Callable[[A], B],
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        ) -> Callable[[Position[BXS]], ParseResult['Node[B]', BXS]]:
    """
    Returns a parser that wraps an input consuming-parser.
    If the input parser fails, return its error.
    If the input parser succeeds, returns a Node that will apply `bld` to
    its output when forced (see `force`), along with the remaining input.
    """
    def parses_adapt(p: Position[BXS]) -> ParseResult['Node[B]', BXS]:
        result = parser(p)
        if result.is_error():
            return ParseResult(result.get_error(), p)
        value, remaining = result.get_tree()
        return ParseResult(Node(bld, value, (p.index, remaining.index), p.store), remaining)
    return parses_adapt

def label(
        name: str,
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    """
    Returns a parser that wraps an input consuming-parser with a
    grammar-level name (e.g. "list", "object", "JSON").

    If the input parser fails, returns a new ParseError with `cause` set to
    the original error, so failures can be presented as a stack of frames
    from the innermost (most specific) cause outward to each enclosing
    construct that was being parsed when it failed. Nothing is discarded:
    the wrapped error is always reachable via `.cause`.

    Only use `label` at grammar boundaries worth naming for a person
    reading the error (a JSON list, a JSON object, ...) — it is not meant
    to wrap every combinator call.

    `label`'s own offset is always `offset_of(p)` -- a genuine absolute
    position. This is also why `made_progress` walks to the deepest
    `.cause` rather than reading an error's own top-level offset: `label`'s
    offset is where `label` itself started, not where the wrapped parser's
    failure actually landed.

    If the wrapped error is `generic` (e.g. `either`'s own "no alternative
    matched" placeholder — see `ParseError.generic`), `label` does not
    chain it as `cause`. `label` itself already supplies the one thing the
    generic error was missing — a name for what was being attempted — so
    stacking a contentless "caused by: No alternative matched" underneath
    an already-accurate "Failed to parse a JSON value" would just repeat
    the same fact twice. `label` becomes the leaf in that case.
    """
    def parses_label(p: Position[BXS]) -> ParseResult[A, BXS]:
        result = parser(p)
        if result.is_error():
            child = result.get_error()
            cause = None if child.generic else child
            wrapped = ParseError(f"Failed to parse {name}", offset_of(p), cause=cause)
            return ParseResult(wrapped, p)
        value, remaining = result.get_tree()
        if isinstance(value, Node):
            value.names = value.names + (name,)
            return result
        return ParseResult(Node(_identity, value, (p.index, remaining.index), p.store, names=(name,)), remaining)
    return parses_label

def lazy(get_parser: Callable[[], Callable[[Position[BXS]], ParseResult[A, BXS]]]
) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    def parse_lazy(p: Position[BXS]) -> ParseResult[A, BXS]:
        # Only here do we call the supplier to get the real parser.
        return get_parser()(p)
    return parse_lazy

##################################
# Context (a reader-monad layer) #
##################################
# Every combinator above only ever receives a Position -- how far a
# parse has gotten -- with no way for an inner parser to know anything
# about the caller that invoked it. That's fine for context-free
# grammars, but some real grammars are only ambiguous *because* of that:
# e.g. one parser (say, a "bold" span looking for a closing "**") calling
# a more general inner parser (any "inline span") that has no way to
# know it should leave the outer parser's own closing delimiter alone.
#
# Hutton & Meijer solve exactly this class of problem (via Gofer's
# indentation-sensitive offside rule, section 8 of the paper this
# library descends from -- see the README's Design notes) with a second,
# independent monad layered over the parser monad: a *reader*, carrying
# a piece of state that can be read (`env`) but is only ever changed by
# an enclosing combinator temporarily rescoping it for one inner parser
# (`setenv`), never by the parser itself. `get_context`/`with_context`
# below are that same shape, implemented as a stack live only for the
# duration of a single top-level parse rather than as a second monad
# threaded through every combinator's type -- so no existing combinator
# above had to change shape to gain this.
_context_stack: List[Any] = []

def get_context(default: Any = None) -> Any:
    """
    Returns the innermost context established by an enclosing
    `with_context`, or `default` if no `with_context` is currently
    active. This is `env` in Hutton & Meijer's terms: read-only from
    here -- only `with_context` ever pushes a new value.
    """
    if not _context_stack:
        return default
    return _context_stack[-1]

def with_context(
        ctx: Any,
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    """
    Returns a parser that runs `parser` with `ctx` as the innermost
    context `get_context` will see, for the extent of that one call --
    this is `setenv` in Hutton & Meijer's terms. Always pops back to the
    enclosing context afterward, success or failure, so a failed or
    partial inner parse can never leak its context outward.

    A grammar rule (e.g. `bold`) uses this to scope a piece of
    information down into the *general* parsers it calls (e.g.
    `inline_atom`) without those parsers needing to know about `bold`
    specifically -- `inline_atom` just calls `get_context()` and reacts
    if something is there, the same rule working whichever caller set it.
    """
    def parses_with_context(p: Position[BXS]) -> ParseResult[A, BXS]:
        _context_stack.append(ctx)
        try:
            return parser(p)
        finally:
            _context_stack.pop()
    return parses_with_context

def until(
    terminator: Callable[[Position[BXS]], ParseResult[B, BXS]],
    element_parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
    separator_parser: Optional[Callable[[Position[BXS]], ParseResult[C, BXS]]] = None,
    ) -> Callable[[Position[BXS]], ParseResult[BoundedArray[A], BXS]]:
    """
    Deprecated. See "Deprecated combinators" in the README for the full
    account; in short, `until` was two combinators in one, named its
    terminator without consuming it (so every caller named it a second
    time), discarded the separators and the terminator, and decided
    commitment by a flag rather than by position like everything else
    here. Each use has a direct replacement:

        until(close, p)            ->  many_till(p, close)   # returns (elements, close_value) and consumes close
        between(open, until(close, p, sep), close)
                                   ->  chain(open, sepby(p, sep), close)

    The replacements report the same error positions. `until` keeps its
    old behaviour until it is removed, and warns when constructed.
    """
    warnings.warn(
        "parsemonad.until is deprecated: use many_till(p, close) for a run of "
        "elements up to a closer, or chain(open, sepby(p, sep), close) for a "
        "separated list. See 'Deprecated combinators' in the README.",
        DeprecationWarning, stacklevel=2)
    def parses_until(p: Position[BXS]) -> ParseResult[BoundedArray[A], BXS]:
        results: List[A] = []
        current = p
        first = True
        while True:
            term_result = terminator(current)
            if term_result.is_success():
                break
            if not first and separator_parser is not None:
                sep_result = separator_parser(current)
                if sep_result.is_error():
                    return ParseResult(sep_result.get_error(), p)
                _, current = sep_result.get_tree()
            elem_result = element_parser(current)
            if elem_result.is_error():
                return ParseResult(elem_result.get_error(), p)
            value, remaining = elem_result.get_tree()
            if separator_parser is None and remaining == current:
                # No separator to force progress, and the element matched
                # without consuming anything: without this guard, the loop
                # would spin forever re-matching the same zero-width
                # element at the same position, never reaching terminator
                # or end of input. Whatever's left isn't the terminator
                # (checked above) and can't be made progress on -- a real
                # failure, not a silent stop, since the caller (typically
                # `between`) still expects the terminator to follow.
                # Position defines __eq__ (same Store, same index), so
                # this is a clean equality check.
                wrapped = ParseError("Made no progress before end of input", offset_of(current))
                return ParseResult(wrapped, p)
            current = remaining
            results.append(value)
            first = False
        return ParseResult(BoundedArray(results), current)
    return parses_until

def many_till(
    element_parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
    end_parser: Callable[[Position[BXS]], ParseResult[B, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[Tuple[BoundedArray[A], B], BXS]]:
    """
    Returns a parser for zero or more `element_parser`s up to and
    including `end_parser`, giving `(elements, end_value)`. Parsec's
    `manyTill p end`:

        manyTill p end = scan
          where scan = (end >> return []) <|> (do {x <- p; xs <- scan; return (x:xs)})

    `end_parser` is tried first at every position, so an element parser
    that could also match the closer (a "any character" fallback, say)
    never gets the chance to swallow it. The closer is consumed and its
    value returned, so a grammar names it once:

        chain(literal('"'), many_till(string_chunk, literal('"')))

    Once `end_parser` has failed without consuming input there is no
    alternative left but an element, so an element failure always
    propagates; there is no quiet stop, the sequence ends only at the
    closer. An `end_parser` failure that did consume input propagates
    too, as it would from `either`. An element that matches without
    consuming anything cannot be repeated to reach the closer and is
    reported as a failure rather than looping forever.
    """
    def parses_many_till(p: Position[BXS]) -> ParseResult[Tuple[BoundedArray[A], B], BXS]:
        results: List[A] = []
        current = p
        while True:
            end_result = end_parser(current)
            if end_result.is_success():
                end_value, remaining = end_result.get_tree()
                return ParseResult((BoundedArray(results), end_value), remaining)
            end_err = end_result.get_error()
            if made_progress(current, end_err):
                return ParseResult(end_err, p)
            elem_result = element_parser(current)
            if elem_result.is_error():
                return ParseResult(elem_result.get_error(), p)
            value, remaining = elem_result.get_tree()
            if remaining == current:
                return ParseResult(ParseError("Made no progress before end of input", offset_of(current)), p)
            results.append(value)
            current = remaining
    return parses_many_till

def sepby1(
    element_parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
    separator_parser: Callable[[Position[BXS]], ParseResult[C, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[BoundedArray[A], BXS]]:
    """
    Returns a sized-parser that parses one or more `element_parser`s
    separated by `separator_parser`, whose results are discarded. From
    Hutton & Meijer section 4.2:

        sepby1 p sep = do {x <- p; xs <- many (do {sep; p}); return (x:xs)}

    and it is implemented as exactly that composition over `chain` and
    `zero_or_more`, so it inherits their judgement of every attempt: a
    `sep`-then-`p` step that fails without consuming input ends the
    sequence quietly (an ordinary "no more elements"), and one that fails
    after consuming input (a separator was matched and the element after
    it was malformed) propagates as a real error. A zero-width separator
    therefore commits to nothing, and `sepby1(p, literal(""))` is
    `one_or_more(p)`, as in the paper.

    With a specific closing token after the sequence, write the paper's
    `bracket`: `chain(open, sepby(p, sep), close)`. The closer fails at the
    first position the sequence could not continue from, which is the
    same error position the deprecated `until` reported.

    To keep the separators as well, write the composition directly:
    `chain(p, zero_or_more(chain(sep, p)))`.
    """
    both = chain(element_parser, zero_or_more(chain(separator_parser, element_parser)))
    def parses_sepby1(p: Position[BXS]) -> ParseResult[BoundedArray[A], BXS]:
        result = both(p)
        if result.is_error():
            return result
        (first, more), remaining = result.get_tree()
        return ParseResult(BoundedArray([first] + [e for _, e in more.slice()]), remaining)
    return parses_sepby1

def sepby(
    element_parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
    separator_parser: Callable[[Position[BXS]], ParseResult[C, BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[BoundedArray[A], BXS]]:
    """
    Like `sepby1`, but succeeds with an empty result instead of failing
    when `element_parser` doesn't match at all.
    """
    p1 = sepby1(element_parser, separator_parser)
    def parses_sepby(p: Position[BXS]) -> ParseResult[BoundedArray[A], BXS]:
        result = p1(p)
        if result.is_success():
            return result
        err = result.get_error()
        if made_progress(p, err):
            return result
        return ParseResult(BoundedArray([]), p)
    return parses_sepby

def between(
        open_parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        inside_parser: Callable[[Position[BXS]], ParseResult[B, BXS]],
        close_parser: Callable[[Position[BXS]], ParseResult[C, BXS]],
) -> Callable[[Position[BXS]], ParseResult[B, BXS]]:
    """
    Returns a consuming-parser that parses an element between open and close tokens.
    """
    combined = chain(
        open_parser,
        inside_parser,
        close_parser
    )
    inside = adapt(uncurry(lambda open, inside, close: inside), combined)
    return inside

def chainl1(
    p: Callable[[Position[BXS]], ParseResult[A, BXS]],
    op: Callable[[Position[BXS]], ParseResult[Callable[[A, A], A], BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    """
    Parses one or more `p`s separated by `op`, and folds them left-
    associatively using the combining function each `op` match returns --
    `p1 op1 p2 op2 p3` becomes `op2(op1(p1, p2), p3)`, exactly the shape
    a left-associative binary operator (`+`, `-`, function application)
    needs. From Hutton & Meijer, "Monadic Parser Combinators," section 4.3:

        chainl1 p op = p >>= rest
          where rest x = (do {f <- op; y <- p; rest (f x y)}) +++ return x

    `op` returning a *function* rather than e.g. an operator symbol is
    what lets this fold immediately instead of building an intermediate
    list of `(op, operand)` pairs for the caller to walk afterward --
    typically `op` is `adapt(lambda _: operator.add, literal("+"))` or
    similar, discarding the matched token and keeping only what it means.

    Each step is the sequence `chain(op, p)`, judged the way `either` and
    `zero_or_more` judge any attempt: if it fails without consuming input
    the chain is over and the fold so far is the result; if it fails after
    consuming input (an operator was matched and the operand after it was
    malformed) the failure propagates. That is the paper's `+++` with
    `first`, and it means a zero-width `op` commits to nothing, so
    `chainl1(p, op)` with an `op` that always matches without consuming is
    just `one_or_more(p)` folded.
    """
    def fold_left(parts):
        acc, rest = parts
        for f, y in rest.slice():
            acc = f(acc, y)
        return acc
    return adapt(fold_left, chain(p, zero_or_more(chain(op, p))))

def chainl(
    p: Callable[[Position[BXS]], ParseResult[A, BXS]],
    op: Callable[[Position[BXS]], ParseResult[Callable[[A, A], A], BXS]],
    default: A,
    ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    """Like `chainl1`, but returns `default` (consuming nothing) instead of failing if `p` doesn't match at all."""
    p1 = chainl1(p, op)
    def parses_chainl(pos: Position[BXS]) -> ParseResult[A, BXS]:
        result = p1(pos)
        if result.is_success():
            return result
        err = result.get_error()
        if made_progress(pos, err):
            return result
        return ParseResult(default, pos)
    return parses_chainl

def chainr1(
    p: Callable[[Position[BXS]], ParseResult[A, BXS]],
    op: Callable[[Position[BXS]], ParseResult[Callable[[A, A], A], BXS]],
    ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    """
    Like `chainl1`, but folds right-associatively: `p1 op1 p2 op2 p3`
    becomes `op1(p1, op2(p2, p3))` -- the shape a right-associative binary
    operator (exponentiation, cons-style list construction) needs.
    Hutton & Meijer section 4.3 write it recursively:

        chainr1 p op = p >>= rest
          where rest x = (do {f <- op; y <- chainr1 p op; return (f x y)}) +++ return x

    Here it parses the same flat sequence `chainl1` does and folds it from
    the right when forced, so the `op`-then-operand steps are judged by
    whether they consumed input exactly as in `chainl1`.
    """
    def fold_right(parts):
        x, rest = parts
        pairs = rest.slice()                       # x f1 y1 f2 y2 ...  ->  f1(x, f2(y1, y2))
        operands = [x] + [y for _, y in pairs]
        acc = operands[-1]
        for (f, _), y in zip(reversed(pairs), reversed(operands[:-1])):
            acc = f(y, acc)
        return acc
    return adapt(fold_right, chain(p, zero_or_more(chain(op, p))))

def chainr(
    p: Callable[[Position[BXS]], ParseResult[A, BXS]],
    op: Callable[[Position[BXS]], ParseResult[Callable[[A, A], A], BXS]],
    default: A,
    ) -> Callable[[Position[BXS]], ParseResult[A, BXS]]:
    """Like `chainr1`, but returns `default` (consuming nothing) instead of failing if `p` doesn't match at all."""
    p1 = chainr1(p, op)
    def parses_chainr(pos: Position[BXS]) -> ParseResult[A, BXS]:
        result = p1(pos)
        if result.is_success():
            return result
        err = result.get_error()
        if made_progress(pos, err):
            return result
        return ParseResult(default, pos)
    return parses_chainr

##########################################
# Diagnostics: formatting, REPLs on top  #
##########################################
# Every grammar built with this library ends up writing the same few
# lines to actually look at what it produced: walk ParseError.cause,
# print each frame, draw a caret under the deepest one, and often a tiny
# input()-loop wrapped around that to poke at the grammar interactively.
# These are specific to string-backed parsers (they need BoundedString
# and offset_to_location, both string-only), unlike the combinators
# above, which stay generic over any Position[BXS].

def format_error(err: ParseError, source: str) -> str:
    """
    Formats `err` -- and its full `.cause` chain -- as a multi-line
    string: one line per frame, outermost first, each `caused by`-
    prefixed except the first, with the deepest (most specific) frame
    getting a `line, column` position and a source-line caret underneath
    the whole thing.

    `source` must be the same string `err` was produced against -- the
    caret and line/column are computed from `err`'s absolute offsets
    into it, via `offset_to_location`.
    """
    frames: List[ParseError] = []
    e: Optional[ParseError] = err
    while e is not None:
        frames.append(e)
        e = e.cause
    deepest = frames[-1]

    lines = []
    for i, frame in enumerate(frames):
        prefix = "" if i == 0 else "  caused by: "
        if frame is deepest:
            line, col = offset_to_location(BoundedString(source), frame.offset[0])
            lines.append(f"{prefix}{frame.error} at line {line}, column {col}")
        else:
            lines.append(f"{prefix}{frame.error}")

    lo, hi = deepest.offset
    lines.append(source)
    lines.append((" " * lo) + ("^" * max(1, hi - lo)))
    return "\n".join(lines)

def format_result(parser: Callable[[Position[str]], ParseResult[A, str]], source: str) -> str:
    """
    Runs `parser` against `source` and formats the outcome as a string:
    `repr(value)` on success, or `format_error(...)` on failure. Returns
    a string rather than printing so the caller decides what to do with
    it -- print it, log it, assert against it in a test.
    """
    result = parser(start_of(source))
    if result.is_success():
        value, _ = result.get_value()
        return repr(value)
    return format_error(result.get_error(), source)

def repl(parser: Callable[[Position[str]], ParseResult[A, str]], prompt: str = "parse> ") -> None:
    """
    Runs an interactive read-eval-print loop: reads a line, parses it
    with `parser`, prints the result via `format_result`, and repeats
    until end-of-input (Ctrl-D), Ctrl-C, or a line consisting of `:q` or
    `:quit`. Blank lines are skipped rather than parsed.

    A minimal way to poke at a grammar while developing it -- `repl(my_parser)`
    is the whole setup.
    """
    print("Type input to parse, :q to quit.")
    while True:
        try:
            source = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if source.strip() in (":q", ":quit"):
            break
        if not source.strip():
            continue
        print(format_result(parser, source))

# Cool ideas:
# 1. We could make the error type polymorphic so you can have richer error types.
# 2. We could have a better BoundedString printer that shows context around the error.
# 3. We could have a way to combine errors from multiple parsers, to provide stack trace like info.
# (Lazy bld functions, once the first idea here, are now how adapt works: see "Deferred building".)
