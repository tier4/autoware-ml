# Agent rules

## 1. Documentation

Autoware-ML is a machine learning framework for autonomous vehicle perception, built on PyTorch
Lightning and Hydra, from training to deployment. Its documentation holds the rules for every
contributor. Read the pages for the task at hand and follow them:

- `docs/contributing/coding-guidelines.md`: design, code style, tests, writing.
- `docs/contributing/pull-request-guidelines.md`: branches, commits, PR description, review.
- `docs/contributing/adding-models.md`: a new model, its export and its I/O.
- `docs/framework/design.md`: architecture and core components, from configs to deployment.
- `docs/user-guide/configuration.md`: config structure, inheritance, interpolation, overrides.
- `docs/user-guide/cli.md`: every `autoware-ml` command and flag.
- `docs/user-guide/training.md`: training, resuming, testing, multi-GPU and debug runs.
- `docs/user-guide/deployment.md`: ONNX export, deployment graphs and metadata.
- `docs/getting-started/installation.md`: environment setup and the `.env` settings.

## 2. Self-review

Before a PR goes to maintainers, the author runs `/autoware-ml-review <PR number>` on the draft and
handles its findings as the skill describes.

## 3. Review comments

- Start every review comment and every reply to a PR comment with `[Agent]`.
- Post findings in the format of the `/autoware-ml-review` skill, not approvals.
- Answer every comment as the pull request guidelines say.

## 4. Local rules

Keep team and personal rules in a `CLAUDE.local.md` in the repository root. Git ignores it. Start it
with `@AGENTS.md`, otherwise Claude stops reading this file. Local rules extend and override these
rules.
