# autoware-ml rules

**Block** marks rules that have stopped a merge. A style preference that no rule here covers is at
most a nit. Anything pre-commit, ruff or CSpell reports is not a finding.

## Structure (review first)

- **Placement (Block).** Code lives in the package that owns the concept, next to the siblings
  that do the same kind of work. No `.py` under `configs/`.
- **Reuse.** Extend an existing class or helper instead of adding a near-copy.
- **Generic (Block).** Shared code names no specific model, vehicle or dataset, and has no special
  case for one of them.
- **No compatibility layers.** Change the callers and mark the PR breaking.
- **Ports** keep the upstream copyright, license and source URL.

## Correctness

- **Fail loud.** Invalid, missing or mismatched input raises, with the values in the message. No
  silent fallback, trim, clamp or skip.
- **Edge cases.** Empty sample or batch, last element, shuffle or batch-order dependence, units,
  `stack` vs `cat`.
- **No dead code.** No unused parameters or commented-out code.

## Typing

- Tensors and arrays are annotated with jaxtyping and a shape string.

## Docs

- Docstrings are Google style and match the code.
- Docs change in the same PR as the behaviour they describe.

## Hydra configs

- Config layout and naming follow `docs/contributing/adding-models.md`.
- Dataset-specific values in a model base and required per-run values are `???`.
- No shared list pipelines: Hydra cannot append to a list, so each model writes its own.
- **(Block)** Database and taxonomy configs hold nothing model-specific.

## Tests

- **(Block)** New test files use `unittest.TestCase`.
- Each test's docstring states its `Input:` and its `Expected:` result.
- New behaviour has tests that would fail on the bug.

## Performance

- No per-element Python loops that sync GPU tensors with the host.

## Pull requests

- One concern per PR. Behaviour and breaking changes are named in the body, and breaking changes
  get `!` in the title.
