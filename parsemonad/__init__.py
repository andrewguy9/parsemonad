import warnings
from collections.abc import Generator, Sized
from typing import Any, Callable, Dict, Generic, Iterator, List, NamedTuple, Optional, Sequence, Set, Type, TypeVar, Tuple, Union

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
    "many_till", "between", "entire", "reparse", "Reparsed", "project", "Projection", "kind", "source_span", "source_segments", "origins", "eof", "adapt", "label", "lazy", "uncurry",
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

# TODO Do we want to have two Tuple[int, int] types which are doing similar jobs?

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
    A failure to parse. Parsers are recursive, so a failure comes up the
    parse stack as a chain of ParseErrors, each wrapping the one below
    it as `cause`.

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
    `store` is the Store `offset` is into, exactly as a Node's `store`
    is the Store its `span` is into. An error made inside a stage that
    `reparse` ran keeps that stage's Store and its own coordinates; it is
    never rewritten on the way out. Where it is in the file, or in the
    file that included that one, is read off the Stores' source maps
    when asked -- `source_span(err)`, `origins(err)`, `format_error` --
    and `made_progress` maps it into the Store it is being compared in.
    None only for an error made with no parse position (the value specs).
    """
    def __init__(self, error: str, offset: Offset, cause: Optional['ParseError'] = None, generic: bool = False,
                 store: Optional['Store'] = None):
        self.error = error
        self.offset = offset
        self.cause = cause
        self.generic = generic
        self.store = store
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
    A Store is one input a parse runs over -- a single `str` or `list`,
    never resliced -- together with a coordinate system for it. Every
    Position in a parse holds a reference to the same Store instance,
    and that shared identity is what makes two Positions comparable at
    all (see Position.__eq__). A plain parse has one Store, made once
    at the entry point by `start_of`.

    In the simple case the whole input is one string, and Store offsets
    are just offsets into it:

    ```
    0123456 <- offsets
    1+(2*3)
    ```

    The open paren is at 2 and the close at 6; the two offsets compare,
    and `(2, 7)` is a span.

    A staged parse has one Store per stage. When nesting parsers it is
    easier to write rules that only have to think about their own
    container -- the inside of a pair of quotes, say -- so `reparse`
    builds a new Store for the next stage from the value the stage
    before it produced, and records the stage before it as `parent`.
    The new Store's data is a new contiguous sequence (a regex needs
    one), its offsets start at 0, and `pieces` is the source map back:
    a list of `(lo, hi, parent_lo, parent_hi)`, one per run of this
    input that came from one range of the parent's. The root's map is
    the identity. A window of the parent is one piece:

    ```
    0123456
    1+(2*3)
    ------- -> store1 (the file)
       ---  -> store2 (the window), offsets 0:3, pieces [(0, 3, 3, 6)]
    ```

    Store2's offsets `0:3` convert back to store1's `3:6` and forward
    again; `to_parent` and `to_child` are the two directions, and
    `segments` maps a whole span. A projection that dropped something is
    several pieces -- the content of a block quote with its `> ` prefixes
    gone is a new string, and each run of it came from one range of the
    file:

    ```
    file (store1):    > 1+(2\n> *3)\n
                      0123456789012
    quote (store2):   1+(2\n*3)\n          one new string, offsets 0:9
    pieces:           [(0, 5, 2, 7), (5, 9, 9, 13)]
    ```

    A token list is one piece per token, each a run of length 1 standing
    for the token's whole range in the text it was lexed from.

    A `reparse` may also bring in input that is not any part of the
    parent: in C, an `#include` directive inserts another file into the
    middle of a parse. Such a Store is still a child -- `parent` is set,
    and its one piece records the directive's range, so an error in the
    header can be attributed back to the file that included it -- but
    its offsets mean nothing in the parent's text. We say each such
    input is a *universe*: a Store's `universe` is itself if it has no
    parent, its parent's otherwise, except that `reparse` makes a Store
    handed to it by `derive` a universe of its own. Coordinates:

    * same universe, same Store: comparable as they are;
    * same universe, different Stores: comparable once converted
      through the pieces;
    * different universes: never comparable.

    `name` is descriptive only -- a file name, for `origins` and
    `format_error` to report; they say `input` without one -- and may be
    given to any Store. `source_segments` translates a Node's or an
    error's span up to its universe; `origins` goes on through each
    enclosing universe when reporting provenance.
    """
    def __init__(self, data: BXS, parent: Optional['Store'] = None,
                 pieces: Optional[List[Tuple[int, int, int, int]]] = None,
                 name: Optional[str] = None):
        self.data = data
        self.parent = parent
        self.pieces = pieces if pieces is not None else [(0, len(data), 0, len(data))]
        self.name = name
        # A root is a universe of its own. A child is in its parent's unless
        # `reparse` says otherwise (a Store `derive` returned, a text with
        # no map back): universe-hood is set there, not inferred from a name.
        self.universe: Store = self if parent is None else parent.universe

    def __len__(self) -> int:
        return len(self.data)

    def slice(self, lo: int, hi: int) -> BXS:
        """The one place a sub-sequence is ever materialized from the backing data."""
        return self.data[lo:hi]  # type: ignore[index]

    def to_parent(self, i: int) -> int:
        """
        The parent offset for offset `i` of this input. Inside a piece
        whose runs are the same length it is the matching offset; inside
        a piece standing for a whole range (a token) it is the range's
        start; at the end of the input it is the end of the last piece.
        """
        for lo, hi, plo, phi in self.pieces:
            if lo <= i < hi:
                return plo + (i - lo) if hi - lo == phi - plo else plo
        return self.pieces[-1][3] if self.pieces else 0

    def to_child(self, j: int) -> int:
        """
        The offset of this input for parent offset `j`: the matching
        offset inside a piece, or the start of the next piece when `j`
        falls in something this input dropped, or the end when nothing
        follows.
        """
        for lo, hi, plo, phi in self.pieces:
            if j < plo:
                return lo
            if plo <= j < phi:
                return lo + (j - plo) if hi - lo == phi - plo else lo
        return self.pieces[-1][1] if self.pieces else 0

    def segments(self, lo: int, hi: int) -> List[Tuple[int, int]]:
        """
        The parent ranges that `lo:hi` of this input came from, in
        order, adjacent ranges merged. An empty range is a point.
        """
        if hi <= lo:
            at = self.to_parent(lo)
            return [(at, at)]
        out: List[Tuple[int, int]] = []
        for clo, chi, plo, phi in self.pieces:
            if chi <= lo or clo >= hi:
                continue
            if chi - clo == phi - plo:
                seg = (plo + max(lo, clo) - clo, plo + min(hi, chi) - clo)
            else:
                seg = (plo, phi)
            if out and out[-1][1] == seg[0]:
                out[-1] = (out[-1][0], seg[1])
            else:
                out.append(seg)
        return out

    def __repr__(self) -> str:
        return f"Store({self.name})" if self.name is not None else f"Store({self.data!r})"

class Position(Generic[BXS]):
    """
    A cursor into a Store: how far into the backing sequence a parse has
    gotten, nothing else. Two Positions are only meaningfully comparable
    when they reference the *same* Store (`is`-identity, not structural
    equality of the underlying data) -- comparing Positions from unrelated
    parses is a programming error, not a meaningful "false."
    """
    def __init__(self, store: Store[BXS], index: int):
        if not (0 <= index <= len(store)):
            raise ValueError("Position index out of range for its Store")
        self.store = store
        self.index = index
    def advance(self, n: int) -> 'Position[BXS]':
        return Position(self.store, self.index + n)
    def remaining_len(self) -> int:
        return len(self.store) - self.index
    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Position)
                and self.store is other.store
                and self.index == other.index)
    def __repr__(self) -> str:
        return f"Position({self.index}/{len(self.store)})"

def start_of(data: BXS, name: Optional[str] = None) -> Position[BXS]:
    """
    Wraps raw data in a fresh Store and returns a Position at its start --
    the usual way to begin a parse. `name` names the universe (a file
    name, say) for `origins` to report.
    """
    return Position(Store(data, name=name), 0)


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
        if p.store.data.startswith(expected, p.index):
            selected = BoundedString(p.store.data, p.index, p.index + len(expected))
            return ParseResult(selected, p.advance(len(expected)))
        return ParseResult(ParseError(f'Expected "{expected}"', (p.index, len(p.store)), store=p.store), remaining=p)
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
        m = pat.match(p.store.data, p.index)
        if m:
            return ParseResult(m, p.advance(m.end() - p.index))
        return ParseResult(ParseError(f"Regex '{pat.pattern}' did not match.", (p.index, len(p.store)), store=p.store), p)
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
        while p.index + n < len(p.store) and pred(p.store.data[p.index + n]):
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
            return ParseResult(ParseError("Unexpected end of input", (p.index, len(p.store)), store=p.store), p)
        x = p.store.data[p.index]
        if pred(x):
            return ParseResult(x, p.advance(1))
        else:
            return ParseResult(ParseError(f"{x} did not matched expectations for {pred.__name__}", (p.index, len(p.store)), store=p.store), p)
    return parses_with_pred

def match_one(p: Position[List[T]]) -> ParseResult[T, List[T]]:
    if p.remaining_len() == 0:
        return ParseResult(ParseError("Unexpected end of input", (p.index, len(p.store)), store=p.store), p)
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

    Compares the deepest frame's offset, not `err.offset` directly -- a
    `label`-wrapped error's own offset is where `label` started, not
    where the wrapped parser's failure actually reached; the primitive
    that failed, at the bottom of the `cause` chain, says how far the
    branch got. Every offset in the chain is a
    genuine absolute position, so this is still a plain position
    comparison once you're reading the right one -- just via a walk to
    the bottom of `.cause` rather than the top-level field. When the
    deepest frame is in another Store (it came out of a stage `reparse`
    ran), its offset is mapped into `start`'s Store first; a frame in
    another universe altogether counts as progress, since the branch
    consumed its input to get there.
    """
    deepest = err
    while deepest.cause is not None:
        deepest = deepest.cause
    if deepest.store is None or deepest.store is start.store:
        return deepest.offset[0] > start.index
    # The failure is in another Store: a stage `reparse` ran. In another
    # universe (an included file, a derived text with no map back), the
    # branch consumed its input to get there, so this is progress.
    # Otherwise place it in `start`'s Store through the source maps.
    if deepest.store.universe is not start.store.universe:
        return True
    where = _offset_in(deepest.offset[0], deepest.store, start.store)
    return where is None or where > start.index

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
        return ParseResult(ParseError("No alternative matched", offset_of(p), generic=True, store=p.store), p)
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
                return ParseResult(ParseError(f"Expected to consume all input, but {remaining.remaining_len()} items remain.", offset_of(remaining), store=remaining.store), p)
            return ParseResult(value, remaining)
        return parses_entire


def _ancestors(store: Store) -> List[Store]:
    out: List[Store] = []
    st: Optional[Store] = store
    while st is not None:
        out.append(st)
        st = st.parent
    return out

def _offset_in(i: int, src: Store, dst: Store) -> Optional[int]:
    """
    Offset `i` of `src` as an offset of `dst`, through the source maps:
    up from `src` to the nearest Store that is `dst` or one of its
    ancestors, then down into `dst`. None if the two share no ancestor.
    """
    down = _ancestors(dst)
    st: Optional[Store] = src
    while st is not None and st not in down:
        i = st.to_parent(i)
        st = st.parent
    if st is None:
        return None
    for child in reversed(down[:down.index(st)]):
        i = child.to_child(i)
    return i

class Projection(NamedTuple):
    """
    An input for the next stage made from pieces of an earlier one: the
    sequence to parse, the pieces it came from (`(lo, hi, src_lo,
    src_hi)` as `Store.pieces`), and the earlier input they are ranges
    of. `project` builds one from views; build one by hand for a
    transform that is not a concatenation of views.
    """
    data: Any
    pieces: List[Tuple[int, int, int, int]]
    source: Any

def project(views: Sequence[Union[BoundedString, BoundedArray]]) -> Projection:
    """
    The concatenation of `views`, all windows of one input, with the
    source map that says where each run of it came from. The next
    stage parses the projection from offset 0; `source_segments` on its
    Nodes gives the ranges of the original they cover.
    """
    views = list(views)
    if not views:
        raise ValueError("project() needs at least one view")
    source = _backing(views[0])
    if any(_backing(v) is not source for v in views):
        raise ValueError("project() views must all be windows of one input")
    pieces: List[Tuple[int, int, int, int]] = []
    parts = []
    at = 0
    for v in views:
        n = len(v)
        pieces.append((at, at + n, v.start, v.end))
        parts.append(v.slice())
        at += n
    data = "".join(parts) if isinstance(source, str) else [x for part in parts for x in part]
    return Projection(data, pieces, source)

def _tokens_store(tokens: List['Node']) -> Optional[Store]:
    """A Store over a list of Nodes from one Store, each token one piece."""
    parent = tokens[0].store
    if any(t.store is not parent for t in tokens):
        return None
    pieces = [(i, i + 1, t.span[0], t.span[1]) for i, t in enumerate(tokens)]
    return Store(tokens, parent, pieces)

def reparse(
        derive: Callable[[A], Any],
        inner: Callable[[Position[Any]], ParseResult[B, Any]],
        parser: Callable[[Position[BXS]], ParseResult[A, BXS]],
        ) -> Callable[[Position[BXS]], ParseResult['Reparsed', BXS]]:
    """
    Parse something, then parse what you found with a different grammar.

    Some input is really two languages, one inside the other. A block
    quote in Markdown is a run of `> ` lines, and between the prefixes
    is a whole Markdown document. A C file is text, and the tokens a
    lexer finds in it are the input to the parser proper. An `#include`
    line names another file that has to be parsed in the middle of this
    one. In each case there is an outer grammar that finds the thing,
    and an inner grammar that should be able to parse its content as if
    that content were the whole input -- a grammar for quoted Markdown
    should not have to know about `> `, and a parser over tokens should
    not have to know about whitespace.

    `reparse(derive, inner, parser)` is that in one rule. It runs
    `parser` (the outer grammar), hands its raw value to `derive`,
    which returns the inner grammar's input, and runs `inner` over that
    input from offset 0. The value is `Reparsed(outer, inner)`: what the
    outer grammar found and what the inner grammar made of it.

        quote_line = regex(re.compile(r"> ?([^\n]*\n)"), group=1)
        blockquote = adapt(
            lambda r: BlockQuote(r.inner),
            reparse(lambda lines: project(lines.slice()), document, one_or_more(quote_line)),
        )

    Here `one_or_more(quote_line)` is the outer grammar; `derive` joins
    the lines' content with `project`, dropping the prefixes; and
    `document`, the ordinary block grammar, is the inner one. Nothing
    in `document` knows it is inside a quote.

    Why a rule and not a call inside a builder? Because then the inner
    grammar's Nodes hang under the outer rule's Node in the parse tree:
    `children`/`select` find them, `force` builds them with the rest,
    and -- the part you cannot get by hand -- every one of them, and
    every error from the inner grammar, can say where it is in the
    original file. The inner grammar ran over a fresh Store at offset 0,
    but that Store knows where its input came from, so `source_span`,
    `source_segments` and `origins` translate inner positions back
    without the grammar author doing any arithmetic. A bold span that
    crosses two quoted lines maps to two ranges of the file; an error in
    an included header reports "in util.h, included from main.c".

    What `derive` returns decides how the inner input maps back:

    - a `BoundedString`/`BoundedArray` -- a window of input already
      parsed, like a regex group or a token's text -- maps as one run;
    - a `Projection` from `project(views)` -- content assembled from
      several ranges, like quote lines with their prefixes dropped --
      maps run by run;
    - a list of Nodes from one Store -- a lexer's tokens -- maps each
      token to its range in the text;
    - a `Store` -- `Store(text, name="util.h")` for an included file --
      is a new universe: its offsets are its own, and all that is
      recorded is which range of the outer input brought it in;
    - anything else is a new universe with no map in.

    `inner` need not consume all of its input; wrap it in `entire` if it
    must. If `inner` fails, the error comes back as it is, with the
    inner Store on it, and is placed through the maps when compared or
    formatted; a failure in another universe counts as progress for
    `either`, since the outer grammar consumed its input to get there.
    """
    def parses_reparse(p: Position[BXS]) -> ParseResult['Reparsed', BXS]:
        result = parser(p)
        if result.is_error():
            return result
        value, remaining = result.get_tree()
        derived = derive(value)
        store: Optional[Store] = None
        if isinstance(derived, (BoundedString, BoundedArray)):
            over = _store_over(_backing(derived), p.store)
            store = Store(derived.slice(), over, [(0, len(derived), derived.start, derived.end)])
        elif isinstance(derived, Projection):
            over = _store_over(derived.source, p.store)
            store = Store(derived.data, over, list(derived.pieces))
        elif isinstance(derived, list) and derived and all(isinstance(t, Node) for t in derived):
            store = _tokens_store(derived)
        elif isinstance(derived, Store):
            store = Store(derived.data, p.store, [(0, len(derived), p.index, remaining.index)], derived.name)
            store.universe = store
        if store is None:
            store = Store(derived, p.store, [(0, len(derived), p.index, remaining.index)])
            store.universe = store
        inner_result = inner(Position(store, 0))
        if inner_result.is_error():
            return ParseResult(inner_result.get_error(), p)
        inner_value, _ = inner_result.get_tree()
        return ParseResult(Reparsed(value, inner_value), remaining)
    return parses_reparse

class Reparsed(NamedTuple):
    """What `reparse` gives: the first stage's value and the second's."""
    outer: Any
    inner: Any

def kind(name: str) -> Callable[[Position[List['Node']]], ParseResult['Node', List['Node']]]:
    """
    Over a list of Nodes (an earlier stage's tokens or lines), matches
    one Node that a `label(name, ...)` rule produced, and gives it.
    """
    def is_kind(tok: Any) -> bool:
        return isinstance(tok, Node) and name in tok.names
    is_kind.__name__ = f"a {name!r} token"
    return matches(is_kind)

def _place(x: Union['Node', ParseError]) -> Tuple[Store, int, int]:
    """A Node's Store and span, or an error's Store and the point it failed at."""
    if isinstance(x, ParseError):
        if x.store is None:
            raise ValueError("this ParseError was made with no Store; it has no place in any input")
        return x.store, x.offset[0], x.offset[0]
    return x.store, x.span[0], x.span[1]

def source_segments(node: Union['Node', ParseError], into: Optional[Store] = None) -> List['Span']:
    """
    The ranges of `into` a Node covers, through every Store's source map
    on the way; `into` is the Node's universe by default (the file its
    stage's text is a window, projection or tokenization of). A
    ParseError is placed the same way, as the point it failed at. One range
    for a Node over the input itself or over a window of it; several for
    a Node over a projection whose text crossed something the projection
    dropped (the prefix of the next block-quote line); the hull of its
    tokens' ranges for a Node over a lexer's tokens. Adjacent ranges are
    merged. A Node that consumed nothing is a point. Asking for a Store
    beyond the Node's universe (the including file, for a Node in an
    included one) gives the range the whole universe came from.
    """
    st, lo, hi = _place(node)
    target = into if into is not None else st.universe
    segs: List[Span] = [(lo, hi)]
    while st is not target and st.parent is not None:
        mapped: List[Span] = []
        for lo, hi in segs:
            for seg in st.segments(lo, hi):
                if mapped and mapped[-1][1] == seg[0]:
                    mapped[-1] = (mapped[-1][0], seg[1])
                else:
                    mapped.append(seg)
        segs = mapped
        st = st.parent
    return segs

def source_span(node: Union['Node', ParseError], into: Optional[Store] = None) -> 'Span':
    """
    Where a Node, or a ParseError, is in its universe (or in `into`), as
    one range: the hull of `source_segments`. For a Node over a projection this includes
    whatever the projection dropped between its pieces; use
    `source_segments` to leave that out.
    """
    segs = source_segments(node, into)
    return (segs[0][0], segs[-1][1])

def origins(node: Union['Node', ParseError]) -> List[Tuple[Store, 'Span']]:
    """
    Where a Node, or a ParseError, is, universe by universe, innermost
    first: its span in its own universe, then the range that universe
    came from in the one enclosing it, and so on to the root. For a Node
    in an included file: `[(Store(util.h), (7, 14)), (Store(main.c),
    (7, 25))]`, the declaration in the header and then the include
    directive in the main file. The same for an error that happened
    there, as the point it failed at.
    """
    out: List[Tuple[Store, Span]] = []
    st = _place(node)[0].universe
    while True:
        out.append((st, source_span(node, st)))
        if st.parent is None:
            break
        st = st.parent.universe
    return out

def _backing(view: Any) -> Any:
    """The sequence a BoundedString/BoundedArray is a window of."""
    return view.s if isinstance(view, BoundedString) else view.l

def _store_over(data: Any, store: Store) -> Store:
    """
    The Store holding `data`: this one, or an ancestor of it. A window
    of an input no stage parsed gets a fresh root Store.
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
    return ParseResult(ParseError(f"Expected end of input, but {p.remaining_len()} items remain.", offset_of(p), store=p.store), p)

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
            return ParseResult(ParseError("Expected one or more matches, got zero.", offset_of(p), store=p.store), p)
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
            wrapped = ParseError(f"Failed to parse {name}", offset_of(p), cause=cause, store=p.store)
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
                wrapped = ParseError("Made no progress before end of input", offset_of(current), store=current.store)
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
                return ParseResult(ParseError("Made no progress before end of input", offset_of(current), store=current.store), p)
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

    The deepest frame is placed where it happened through the Stores'
    source maps (see `origins`): in its own universe, with that text
    under the caret -- the file an include directive pulled in, or a
    derived text with no map back -- followed by one `included from`
    line per enclosing universe. `source` is used only for an error that
    has no Store, or whose universe is not text.
    """
    frames: List[ParseError] = []
    e: Optional[ParseError] = err
    while e is not None:
        frames.append(e)
        e = e.cause
    deepest = frames[-1]

    text = source
    at = deepest.offset[0]
    name = None
    included: List[str] = []
    if deepest.store is not None:
        chain_ = origins(deepest)
        st, (at, _) = chain_[0]
        if isinstance(st.data, str):
            text = st.data
        name = st.name
        for st, (o, _) in chain_[1:]:
            if isinstance(st.data, str):
                line, _ = offset_to_location(BoundedString(st.data), o)
                included.append(f"  included from {st.name or 'input'} line {line}")
            else:
                included.append(f"  included from {st.name or 'input'} at {o}")

    lines = []
    for i, frame in enumerate(frames):
        prefix = "" if i == 0 else "  caused by: "
        if frame is deepest:
            line, col = offset_to_location(BoundedString(text), at)
            where = f" in {name}" if name else ""
            lines.append(f"{prefix}{frame.error} at line {line}, column {col}{where}")
        else:
            lines.append(f"{prefix}{frame.error}")
    lines.extend(included)

    lines.append(text)
    lines.append((" " * at) + ("^" * max(1, len(text) - at)))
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
