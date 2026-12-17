"""
A calculator that parses straight into an executable program: instead of
building an AST and then interpreting it, every combinator here produces
a `Callable[[], float]` -- a thunk that computes the value of the
expression it was parsed from. Combining two expressions with an
operator just closes over the two thunks and returns a new thunk; there
is no separate "evaluate the tree" pass because there is no tree.

This is the same shape `chainl1`'s `op` already uses (see the README's
"Building an expression parser" section): `op` returns a *function* that
combines two operand values, not a token, so the fold happens
automatically as combinators run. Here every production -- not just the
operators -- returns a thunk, so parsing IS compiling: `parse_calc("2+3")`
hands back a zero-argument function that computes `5.0` when called,
not a data structure describing "2 + 3" that still needs a second pass.

Precedence is encoded directly in the grammar's shape, from tightest-
binding to loosest, each level built out of the one above it -- the
standard "precedence climbing" technique:

    level 0 (tightest): atom  = number | "(" expr ")" | "-" atom
    level 1:            term  = atom (("*" | "/") atom)*
    level 2 (loosest):  expr  = term (("+" | "-") term)*

Each level can only ever be built *from* the level above, never from
its own level or below -- `term` is built from `atom`s chained by `*`/`/`,
never from a bare `expr` -- which is what makes `2 + 3 * 4` parse as
`2 + (3 * 4)` rather than `(2 + 3) * 4`: `*` only ever gets to see `atom`s
as its operands, so it grabs the `3` and `4` before `+` (working one
level up, at `expr`) ever combines anything.

This also resolves the standard ambiguity of `-` meaning two different
things depending on position:

  - infix subtraction, at the `expr` (loosest) precedence level (`3 - 2`)
  - unary negation, folded into `atom` (tightest), so it binds tighter
    than any binary operator and can prefix any atom -- a number, a
    parenthesized expression, or another unary minus (`-5`, `-(2+3)`, `--5`)

Because unary minus lives at the `atom` level, `-5*2` parses as `(-5)*2`,
not `-(5*2)`: `*` (at the `term` level) only ever combines `atom`s, and
`-5` is a complete `atom` by the time `term` sees it. `2-3-4` parses
left-associatively as `(2-3)-4` via `chainl1`, same as any other
`chainl1`-built operator level.

Run this file directly to see a handful of expressions evaluated, or
pass `--repl` for an interactive prompt:

    python3 examples/calculator.py
    python3 examples/calculator.py --repl
"""
import re
from typing import Callable
from parsemonad import (
    adapt, between, chain, chainl1, either, eof, format_result, lazy,
    literal, regex, repl, start_of,
)

Expr = Callable[[], float]


def token(skip: Callable, parser: Callable) -> Callable:
    """Runs `parser`, then discards whatever `skip` matches afterward."""
    return adapt(lambda pair: pair[0], chain(parser, skip))


ws = regex(re.compile(r"\s*"))


def tok(parser: Callable) -> Callable:
    """Shorthand for `token(ws, parser)` -- the whitespace skipper every token-level parser below uses."""
    return token(ws, parser)


number = tok(adapt(
    lambda s: (lambda v=float(s.slice()): v),
    regex(re.compile(r"\d+(?:\.\d+)?")),
))


# --- level 0 (tightest): atom = number | "(" expr ")" | "-" atom ---

def make_atom() -> Callable:
    return either(number, negation, parenthesized)
atom = lazy(make_atom)


# Unary minus wraps a single atom's thunk -- never a whole `term`/`expr` --
# so it's built entirely at this tightest level. That's what makes it
# bind tighter than `*`/`/`/`+`/`-`: by the time any binary operator
# above sees a negated value, `-5` is already a complete, indivisible
# `atom`, not something a `term`/`expr` operator could split apart.
negation = adapt(
    lambda parts: (lambda a=parts[1]: -a()),
    chain(tok(literal("-")), atom),
)

parenthesized = between(tok(literal("(")), lazy(lambda: expr), tok(literal(")")))


def binop(symbol: str, combine: Callable[[float, float], float]) -> Callable:
    """`op` for chainl1: matches `symbol`, returns a *function* combining two thunks into one, not a token."""
    return adapt(
        lambda _: (lambda a, b: (lambda: combine(a(), b()))),
        tok(literal(symbol)),
    )


# --- level 1: term = atom (("*" | "/") atom)* ---
# Built from `atom` (level 0) only -- `*`/`/` never get to combine
# anything looser than an atom, which is why they bind tighter than `+`/`-`.
mulop = either(binop("*", lambda a, b: a * b), binop("/", lambda a, b: a / b))
term = chainl1(atom, mulop)


# --- level 2 (loosest): expr = term (("+" | "-") term)* ---
# Built from `term` (level 1), so a `term` -- itself already a complete
# `*`/`/` chain -- is what `+`/`-` combine, e.g. "2 + 3 * 4" reaches this
# level as `2` `+` `(3 * 4)`, already folded, not as three separate atoms.
addop = either(binop("+", lambda a, b: a + b), binop("-", lambda a, b: a - b))
def make_expr() -> Callable:
    return chainl1(term, addop)
expr = lazy(make_expr)

# Skip any leading whitespace once at the top, since tok() only handles
# whitespace *after* each token; eof requires all input (including any
# trailing whitespace already consumed by the last token) to be gone.
parse_calc = adapt(lambda parts: parts[1], chain(ws, expr, eof))


def evaluate(source: str) -> float:
    """Parses `source` and immediately calls the resulting thunk -- there's no intermediate AST to inspect."""
    result = parse_calc(start_of(source))
    thunk, _ = result.get_value()
    return thunk()


# format_result/repl print repr(value) on success -- since parse_calc's
# value is a thunk, not a number, run_calc adapts it to call the thunk
# before either of those ever sees it. parse_calc itself is left alone
# (still yielding the executable thunk) since that's the whole point of
# this example, not something to hide behind the CLI/REPL convenience.
run_calc = adapt(lambda thunk: thunk(), parse_calc)


def print_result(source: str) -> None:
    print(f"{source!r} = {format_result(run_calc, source)}")


if __name__ == "__main__":
    import sys
    if "--repl" in sys.argv:
        repl(run_calc, prompt="calc> ")
    else:
        for source in [
            "3 - 2",
            "-5",
            "3 * -5",
            "2 + 3 * 4",
            "(2 + 3) * 4",
            "-(2 + 3)",
            "10 / 2 - 3",
            "--5",
            "2 + ",
        ]:
            print_result(source)
