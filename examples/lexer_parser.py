"""
A lexer and a parser as two separate grammars, joined by `reparse`.

The JSON example parses characters straight into values, and handles
whitespace at every rule with a `tok` wrapper. Most real language
front-ends instead split the job in two: a *lexer* turns the character
stream into a list of tokens, deciding once where whitespace and
comments go, and a *parser* reads the token list and builds the tree.
In parsemonad both stages are ordinary grammars. The lexer runs over
`str`, the parser runs over `List[Token]` with the array primitives,
and `reparse` runs them as one rule: lex the source, then parse the
tokens.

The language here is S-expressions, the smallest thing with nesting:

    (define (square x) (* x x))   ; a comment
    (square 12)

The payoff of the split shows up in the parse tree. The lexer's tokens
are labelled Nodes over the source, so each knows its own span in the
file. The parser's Store is the list of those Nodes, so a parser Node's
span is a range of token indices, and its leaves are the token Nodes
themselves. Mapping any parser Node back to the file is therefore two
lookups: the first token's start and the last token's end
(`source_span` below). No node in either grammar was written with
provenance in mind.

Run this file directly to see a program lexed, parsed, and located:

    python3 examples/lexer_parser.py
"""
import re
from dataclasses import dataclass
from typing import Callable, List, Union

from parsemonad import (
    Node, adapt, chain, either, entire, eof, format_result, label,
    lazy, literal, matches, regex, reparse, select, start_of, zero_or_more,
)

#########
# Lexer #
#########
# One labelled rule per token kind. Whitespace and comments are tokens
# too: the lexer keeps everything, and the hand-off to the parser is
# where they are dropped. That keeps every token tight (a number's span
# is the digits, nothing else) and keeps the lexer total over the
# characters it accepts: `entire` makes an unknown character a lexer
# error at the character.

@dataclass(frozen=True)
class Symbol:
    name: str


lparen = label("(", adapt(lambda s: "(", literal("(")))
rparen = label(")", adapt(lambda s: ")", literal(")")))
number = label("number", adapt(lambda s: float(s.slice()) if "." in s.slice() else int(s.slice()),
                               regex(re.compile(r"-?\d+(\.\d+)?(?![^\s()])"))))
string = label("string", adapt(lambda s: s.slice()[1:-1], regex(re.compile(r'"[^"]*"'))))
symbol = label("symbol", adapt(lambda s: Symbol(s.slice()), regex(re.compile(r"[^\s()\";]+"))))
space = label("space", adapt(lambda s: None, regex(re.compile(r"\s+"))))
comment = label("comment", adapt(lambda s: None, regex(re.compile(r";[^\n]*"))))

token = either(lparen, rparen, number, string, symbol, space, comment)
lex = entire(zero_or_more(token))


def tokens_of(source: str) -> List[Node]:
    """The lexer on its own: every token Node, whitespace and comments included."""
    result = lex(start_of(source))
    assert not result.is_error(), result.get_error()
    return result.get_tree()[0].slice()


##########
# Parser #
##########
# Runs over List[Node]: the significant tokens. `kind(name)` matches a
# token by the label the lexer gave it, and yields the token Node
# itself, so a parsed list's leaves are the lexer's Nodes. Forcing a
# token Node gives the value its lexer rule built (an int, a str, a
# Symbol), which is why the parser needs no builders for atoms at all.

def kind(name: str) -> Callable:
    def is_token(tok: Node) -> bool:
        return name in tok.names
    is_token.__name__ = f"a {name!r} token"
    return matches(is_token)


def make_expression() -> Callable:
    return label("expression", either(atom, lst))
expression = lazy(make_expression)

atom = either(kind("number"), kind("string"), kind("symbol"))

lst = label("list", adapt(
    lambda t: t[1].slice(),
    chain(kind("("), zero_or_more(expression), kind(")")),
))

program = adapt(lambda t: t[0].slice(), chain(zero_or_more(expression), eof))


#############
# Together #
#############

def significant(tokens) -> List[Node]:
    """The hand-off: the lexer's tokens minus whitespace and comments."""
    return [tok for tok in tokens.slice() if tok.name not in ("space", "comment")]


def locate(tokens: List[Node], i: int) -> int:
    """Where token index `i` is in the source, so parser errors point at the token, not the file start."""
    if i < len(tokens):
        return tokens[i].span[0]
    return tokens[-1].span[1] if tokens else 0


parse_program = label("program", adapt(
    lambda t: t[1],
    reparse(significant, program, lex, locate=locate),
))

Sexpr = Union[int, float, str, Symbol, List["Sexpr"]]


def parse(source: str) -> List[Sexpr]:
    """Lex and parse `source` into a list of S-expressions."""
    result = parse_program(start_of(source))
    assert not result.is_error(), result.get_error()
    return result.get_value()[0]


def source_span(node: Node, tokens: List[Node]):
    """
    A node's extent in the source, whichever stage it came from. A token
    Node is over the source already. A parser Node spans token indices,
    and the tokens know where they are.
    """
    if node.store.data is tokens:
        lo, hi = node.span
        return (tokens[lo].span[0], tokens[hi - 1].span[1]) if hi > lo else (locate(tokens, lo),) * 2
    return node.span


if __name__ == "__main__":
    src = """\
(define (square x) (* x x))   ; a comment
(square 12)
"""
    print("tokens:", [(t.name, t.text()) for t in tokens_of(src) if t.name != "space"])
    print("parsed:", parse(src))

    tree, _ = parse_program(start_of(src)).get_tree()
    # The parser's Store is the list the hand-off made; every parser Node shares it.
    tokens = select(tree, "list")[0].store.data
    print()
    for n in select(tree, "list"):
        lo, hi = source_span(n, tokens)
        print(f"list at tokens {n.span[0]:>2}:{n.span[1]:<2} = source {lo:>2}:{hi:<2} {src[lo:hi]!r}")
    twelve = select(tree, "number")[-1]
    print(f"the 12 is at {twelve.span} in the source: {src[twelve.span[0]:twelve.span[1]]!r}")

    print()
    print(format_result(parse_program, "(square 12"))
    print()
    print(format_result(parse_program, "(square 12))"))
    print()
    print(format_result(parse_program, '(square "12)'))
