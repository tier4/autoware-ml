# autoware-ml rules

Findings cite the rule ID. **Block** marks rules that have stopped a merge. A style preference
that no rule here covers is at most a nit. Anything pre-commit, ruff or CSpell reports is not a
finding.

## ARCH: structure (review first)

- **ARCH1 Placement (Block).** Code lives in the package that owns the concept, next to the
  siblings that do the same kind of work. No `.py` under `configs/`.
- **ARCH2 Layering.** Imports point downward: `dataclasses` does not import `ops`, models do not
  import the datamodule.
- **ARCH3 Reuse.** Extend an existing class or helper instead of adding a near-copy.
- **ARCH4 Generic (Block).** Shared code names no specific model, vehicle or dataset, and has no
  special case for one of them.
- **ARCH5 Framework hooks (Block).** Extend the framework's hooks (`ModuleBaseModel`,
  `deploy.onnx.modules.<m>.modify_graph`) instead of adding a side path such as a standalone
  `LightningModule`, a separate script or a second `@hydra.main` entrypoint for the same purpose.
- **ARCH6 No compatibility layers.** Change the callers and mark the PR breaking.
- **ARCH7 Ports** keep the upstream copyright, license and source URL.

## ERR: correctness

- **ERR1 Fail loud.** Invalid, missing or mismatched input raises, with the values in the
  message. No silent fallback, trim, clamp or skip.
- **ERR2 Edge cases.** Empty sample or batch, last element, shuffle or batch-order dependence,
  units, `stack` vs `cat`.
- **ERR3 No dead code.** No unused parameters or commented-out code.

## TYPE: typing

- **TYPE1** Tensors and arrays are annotated with jaxtyping and a shape string.

## DOC: docs

- **DOC1** Docstrings are Google style and match the code.
- **DOC2** Docs change in the same PR as the behaviour they describe.

## CFG: Hydra configs

- **CFG1** Config layout and naming follow `docs/contributing/adding-models.md`.
- **CFG2** Dataset-specific values in a model base and required per-run values are `???`.
- **CFG3** No shared list pipelines: Hydra cannot append to a list, so each model writes its own.
- **CFG4 (Block)** Database and taxonomy configs hold nothing model-specific.

## TEST: tests

- **TEST1 (Block)** Tests live in `autoware_ml/<package>/tests/test_<module>.py`.
- **TEST2 (Block)** New test files use `unittest.TestCase`.
- **TEST3** Each test's docstring states its `Input:` and its `Expected:` result.
- **TEST4** New behaviour has tests that would fail on the bug.

## DEP / PERF

- **DEP1** Exported output matches eager output and what the Autoware node decodes.
- **PERF1** No per-element Python loops that sync GPU tensors with the host.

## PR: pull requests

- **PR1** One concern per PR. Behaviour and breaking changes are named in the body, and breaking
  changes get `!` in the title.
