# parsemonad

A Parsec-style parser combinator library for Python with position-based
backtracking and stack-trace-style error messages.

## Design

- **`Store`/`Position` split.** A parse's backing sequence (`Store`) is
  separate from the live cursor into it (`Position`, a cheap
  `(store, index)` pair). Combinators thread a `Position`, not a resliced
  view of the input, at every step.
- **Position-based backtracking, not a flag.** `either`, `zero_or_more`,
  and `optional` decide whether to swallow a branch's failure or propagate
  it as a hard error by comparing positions (`made_progress`) — did the
  branch consume anything before failing — rather than reading a
  `backtrackable`-style field that has to be forwarded correctly by hand
  through every wrapper.
- **Errors are a chain, not a single message.** `ParseError.cause` lets a
  failure be presented as a stack of frames, from the exact point of
  failure outward to the top-level construct being parsed. `label(name,
  parser)` adds a named frame at grammar boundaries worth naming to a
  person reading the error.

## Install

```
pip install -e .
```

For development (running the test suite):

```
pip install -e ".[dev]"
pytest
```

## Example

```python
import re
from parsemonad import adapt, chain, either, eof, label, literal, regex, start_of

json_null = adapt(lambda _: None, literal("null"))
json_true = adapt(lambda _: True, literal("true"))
json_number = adapt(lambda s: float(s.slice()), regex(re.compile(r"-?\d+(\.\d+)?")))

json_value = label("a JSON value", either(json_null, json_true, json_number))
parse_json = adapt(lambda parts: parts[0], chain(json_value, eof))

result = parse_json(start_of("42"))
value, remaining = result.get_value()
print(value)  # 42.0
```
