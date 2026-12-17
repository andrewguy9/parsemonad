# Changelog

All notable changes to `parsemonad`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[semver](https://semver.org/), where a `0.x` minor release may break
compatibility.

## [0.2.0] - unreleased

The parse result is now a tree that knows where everything came from,
and a grammar can be staged: a lexer feeding a parser, or a block
grammar whose content is parsed again by another grammar, with every
Node and every error able to say where it is in the original input.

### Migrating from 0.1.0

Three changes can alter what an existing grammar does.

1. **Builders run late.** `adapt` no longer calls its builder during
   the parse. The result of a parse is a tree of `Node`s, and
   `get_value()` builds it (`force`). The value you get is the same,
   but a builder can no longer fail a branch by raising, and cannot
   read `get_context`, whose scope has ended by the time it runs. Move
   checks that must fail a branch into a parser or a value spec
   (`is_a`, `keys`).
2. **`sepby1`, `chainl1` and `chainr1` follow Hutton & Meijer.** A
   separator-then-element step that fails without consuming input ends
   the sequence quietly; one that fails after consuming input (the
   separator matched, the element did not) is a real error. A grammar
   that relied on a trailing separator being accepted, or on a
   zero-width separator committing, will parse differently. `sepby1(p,
   literal(""))` is now `one_or_more(p)`, as in the paper.
3. **`until` is deprecated** and warns when constructed. It still
   works. Write `many_till(p, close)` for a run of elements up to a
   closer, or `chain(open, sepby(p, sep), close)` for a separated list
   inside brackets. See "Deprecated combinators" in the README for the
   reasoning.

Everything else is additive. `ParseError` and `start_of` gained
optional keyword arguments; positional calls are unchanged.

### Added

- **Deferred building.** `adapt` returns a `Node` carrying the rule's
  `span`, `store`, raw `value` and the names `label` gave it.
  `ParseResult.get_tree()` is the raw tree, `get_value()` the built
  value, `force(x)` the fold (cached; the identity on anything with no
  Nodes in it).
- **Navigation by label.** `children(node)`, `walk(node)` and
  `select(node, *names)` find labelled Nodes through unlabelled
  plumbing, so labelling a rule is part of designing a grammar.
- **Staged grammars.** `reparse(derive, inner, parser)` runs an inner
  grammar over the input `derive` makes from the outer grammar's value,
  as one rule, so the inner Nodes join the tree. `Reparsed(outer,
  inner)` is its value; `kind(name)` matches a token Node by label;
  `project(views)` builds the inner input from several views of the
  outer one, dropping what lies between them.
- **Source maps.** Every `Store` carries `pieces`, the map from its
  offsets to its parent's, with `to_parent`, `to_child` and
  `segments`. A Store belongs to a universe, its own for an included
  file. `source_segments(x)`, `source_span(x)` and `origins(x)` place a
  Node or a `ParseError` in the original input, through every stage,
  without the grammar author doing arithmetic.
- **Errors placed like Nodes.** `ParseError.store` is the Store its
  offset is into; an error from an inner grammar is never rewritten.
  `format_error` shows an error in an included file against that
  file's text with an `included from` line; `made_progress` maps an
  error into the Store it is compared in, and treats a failure in
  another universe as a committed failure.
- **Reader-monad context.** `get_context()` and `with_context(value,
  parser)` give a rule caller-supplied context, the paper's `env` and
  `setenv`.
- **Value specs.** `is_a(type)` and `keys(name, req, opt)` for parsing
  a `dict` into a record.
- `many_till(p, close)`, the paper's `manyTill`.
- `start_of(data, name=None)`: a name for the input, reported by
  `origins` and `format_error`.
- Examples: `calculator.py` (parse straight into a thunk),
  `markdown_ast.py` (one grammar over the file, block quotes by
  projection), `lexer_parser.py` (an S-expression lexer feeding a
  parser).

### Changed

- `sepby1`, `chainl1`, `chainr1`: the paper's semantics (see above).
- `BoundedString.__add__` and `BoundedArray.__add__` removed; both
  were unused and produced a view over a fresh copy.
- README rewritten around deferred building, the parse tree and
  staged grammars, with a lineage table in the design notes.

### Deprecated

- `until(terminator, element_parser, separator_parser=None)`; warns on
  construction, to be removed in a later release.

## [0.1.0] - 2026-07-11

First release: a Parsec-style parser combinator library with
position-based backtracking and stack-trace-style error messages.
