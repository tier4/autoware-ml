# autoware-ml rules

Findings cite the rule ID. **Block** marks rules that have stopped a merge. Rules that pre-commit,
ruff or CSpell enforce are not listed.

## ARCH: structure (review first)

- **ARCH1 Placement (Block).** Code lives in the package that owns the concept: `types/` enums,
  `dataclasses/` typed containers, `databases/` formats and schemas, `preprocessing/` GPU batch
  ops, `transforms/<modality>/` per-sample CPU augmentation, `ops/` CUDA ops, `cli/` the app
  (Hydra entrypoints in `scripts/cli/`), `deployment/` export, `builders/` builders. No `.py`
  under `configs/`. A function that operates on a class is a method of it. Model-specific
  tooling has no settled home: raise it as a question.
- **ARCH2 Layering.** Imports point downward: `dataclasses` does not import `ops`, models do not
  import the datamodule. Move shared types down.
- **ARCH3 Reuse.** Extend an existing class or helper instead of adding a near-copy.
- **ARCH4 Generic (Block).** Shared code names no specific model, vehicle, team or internal tool.
- **ARCH5 Framework hooks (Block).** Extend `ModuleBaseModel` hooks, change the ONNX graph
  through `deploy.onnx.modules.<m>.modify_graph`, one `@hydra.main` entrypoint per purpose,
  export logic in its own class, no flags that pollute a shared interface.
- **ARCH6 No compatibility layers.** Change the callers and mark the PR breaking.
- **ARCH7 Grouping.** Free functions of one concept become a class; a complicated interface
  becomes a frozen dataclass or pydantic model.
- **ARCH8 Ports** keep the upstream copyright, license and source URL, and name their deviations.
- **ARCH9 Scope.** Changes unrelated to the PR go to their own PR.

## ERR: errors and contracts

- **ERR1 Fail loud.** Raise on invalid, missing or mismatched input, with the values in the
  message (`MisconfigurationException` for config conflicts). No silent trim or clamp, no `or`
  fallback, no skip on a missing key, no warn-and-continue.
- **ERR2 No dead code.** No unused parameters, commented-out code, `# type: ignore`, or branches
  that exist only because a value is optional.
- **ERR3 Edge cases.** Empty sample or batch, last element, shuffle or batch-order dependence,
  units, rounding before an int cast, `stack` vs `cat`.

## TYPE: typing and data

- **TYPE1** `Sequence`/`Mapping` in signatures, `MappingProxyType` for read-only mappings.
- **TYPE2** No `Any`; pass a dataclass, not a dict.
- **TYPE3** jaxtyping with a shape string on every tensor and array.
- **TYPE4** Constant strings are a `StrEnum` with `auto()`, and only the enum is accepted.
- **TYPE5** Containers are frozen keyword-only dataclasses or pydantic models; batches and
  samples are `NamedTuple`s updated with `_replace()`.

## READ: readability

- **READ1** No `**kwargs`/`*args`, except `ModuleBaseModel` subclasses forwarding to the base.
- **READ2** No nested functions or classes.
- **READ3** No `getattr`/`hasattr` duck typing, `del`, `tensor[None]` or `try/finally` for
  control flow.
- **READ4** Long functions and nested loops are split into named helpers; one- or two-line
  wrappers are inlined.
- **READ5** Imports from the implementing module, no `TYPE_CHECKING` blocks; `__init__.py` stays
  empty.
- **READ6** Magic numbers and unusual lines get a reason, in the name or a comment.
- **READ7** Dependency lists, settings, dicts and CSpell words are in alphabetical order.

## NAME: naming

- **NAME1** Precise, general names without abbreviations; functions start with a verb.
- **NAME2** SI base units take no suffix, speeds are in m/s, and the coordinate frame is stated.
- **NAME3** Established names are kept.

## DOC: docstrings and docs

- **DOC1** Google-style docstrings without types, shapes written as ``(P, G)``. They match the
  code and add information beyond the name.
- **DOC2** Docs change in the same PR as the feature; new pages are registered in
  `zensical.toml`. Model pages describe the design, not config values. No READMEs inside
  packages.

## CFG: Hydra configs

- **CFG1** Layout `tasks/<task>/<model>/base.yaml`, then `<database>/base_<range>.yaml`, then the
  leaf `<variant>_<database>`, as in `adding-models.md`. Leaves start with
  `# @package _global_`; `_target_` uses full module paths.
- **CFG2** Dataset-specific values in a model base and required per-run values are `???`. No
  framework defaults for shuffle or batch size.
- **CFG3** No shared list pipelines (Hydra cannot append to a list); an empty optional pipeline
  is `None`.
- **CFG4** Override the base instead of adding `*_common` layers. Database and taxonomy configs
  hold nothing model-specific; public model configs use Autoware's default taxonomy (Block).
- **CFG5** Shared values are interpolated; per-run values are CLI overrides.
- **CFG6** Config comments are hints only; explanations go to `docs/`.

## TEST: tests

- **TEST1 (Block)** Tests live in `autoware_ml/<package>/tests/test_<module>.py`.
- **TEST2 (Block)** New test files use `unittest.TestCase`.
- **TEST3 (Block)** Every test docstring has `Input:`, `Expected:` and `Check:`.
- **TEST4** New behaviour has tests that fail on the bug: non-identity poses and augmentations,
  empty inputs.
- **TEST5** GPU-only tests skip without CUDA.

## DEP / PERF

- **DEP1** Exported output matches eager output and what the Autoware node decodes. ONNX I/O
  changes come with the graph and a plan for the node; a change that needs a re-export waits for
  a model release.
- **PERF1** Stay vectorized on the GPU, with no per-element loops that sync with the host.
  Bool-only results run under `torch.no_grad()`; one collective per step; `reshape` over `view`.

## PR: pull requests

- **PR1** Title `type(scope): lowercase imperative sentence`, no period, about 60 characters. It
  becomes the squash commit.
- **PR2** The body fills every template section; Additional Notes names behaviour, default,
  checkpoint and ONNX changes.
- **PR3** Breaking changes get `!` in the title and are spelled out in the body. A change the
  body does not mention is a finding.
- **PR4** One concern, about 500 non-test lines; larger work becomes a stack. Commits are signed
  off.
