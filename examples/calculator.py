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

The grammar handles the standard ambiguity of `-` meaning two different
things depending on position:

  - infix subtraction, at the `+`/`-` precedence level (`3 - 2`)
  - unary negation, binding tighter than any binary operator, so it can
    prefix any atom: a number, a parenthesized expression, or another
    unary minus (`-5`, `-(2+3)`, `--5`)

`atom` (numbers, parens, unary minus) is parsed before `term` (`*`, `/`)
is parsed before `expr` (`+`, `-`) -- the usual precedence-climbing
shape -- so `-5*2` parses as `(-5)*2`, not `-(5*2)`, and `2-3-4` parses
left-associatively as `(2-3)-4` via `chainl1`.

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


def make_atom() -> Callable:
    return either(number, negation, parenthesized)
atom = lazy(make_atom)


# Unary minus binds tighter than any binary operator: it wraps a single
# atom's thunk (which may itself be a parenthesized expr or another
# negation), never a whole `term`/`expr`, so `-5*2` reaches `term` as
# `(-5)` `*` `2`, not `-` applied to `5*2`.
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


mulop = either(binop("*", lambda a, b: a * b), binop("/", lambda a, b: a / b))
addop = either(binop("+", lambda a, b: a + b), binop("-", lambda a, b: a - b))

term = chainl1(atom, mulop)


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
