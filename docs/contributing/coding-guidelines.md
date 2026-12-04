---
icon: lucide/code
---

# Coding Guidelines

These guidelines keep the code base consistent. Reviewers check every pull request against them.

## Design

- **Fail early** - Missing data or a failed step raises immediately. No fallback values and no
  silent defaults.
- **No legacy layers** - No deprecated APIs, compatibility shims or aliases for old names.
- **Linear flow** - Avoid complex branching and `try`/`except` blocks.
- **Reuse first** - Look for existing code before writing new code, in the repository and in the
  libraries in `pixi.lock`, such as PyTorch, Lightning, Hydra and NumPy. Redesign it to fit the
  new feature and keep its current users working.
- **Fix the cause** - No special cases for one dataset or config, no monkey-patching, no silenced
  warnings.
- **Typed structures** - Prefer classes and enums over dictionaries.
- **Shape annotations** - Annotate arrays and tensors with jaxtyping and a shape string, for
  example `Float[Tensor, "batch points 3"]`.
- **Exportable models** - Every model stays ONNX-exportable and its exported output matches
  eager. Say in the PR body when model inputs or outputs change.
- **Validate at the entry point** - Check data where it enters the framework, with the existing
  [schemas](../databases/schemas.md).
- **Complete renames** - A rename or a new convention updates code, configs, cache paths, comments
  and docs in the same change. Search for the old name before you open the pull request.
- **Fix every instance** - A fix covers every place with the same problem, not only the one
  found. Search for the pattern before you open the pull request.

## Environment

Run every command in the locked `pixi` environment or the Docker container, see
[Installation](../getting-started/installation.md). Do not use the system Python or
`pip install`: every dependency comes from `pixi.lock`.

## Tests

- New tests use `unittest.TestCase` and live in the `tests` package of the module they cover.
- The docstring of a test states its `Input:` and its `Expected:` result.
- Test finished components and the components you changed. Do not commit throwaway tests.
- Each new behaviour has a test that fails without the change, edge cases included (empty
  input, the last element, order). Do not add tests that repeat another test or only check what
  the framework already guarantees.

```bash
# Tests of one module while you work
pixi run -e dev pytest <path>

# Lint of the changed files
pixi run -e dev pre-commit run --files <changed files>

# Whole suite
pixi run -e dev test
```

Before you open a pull request, run the tests of every package you changed and the lint of the
changed files. Before a long training run, check that its config composes.

## Writing

Prefer concrete and concise documentation over long prose.

- **Docs** - Describe the current state, not the history of changes.
- **Docstrings** - Google style, describing the current state.
- **Comments** - Explain why: the reason for a choice, or where a value comes from. Do not
  restate the code.
