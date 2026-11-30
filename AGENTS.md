# Agent rules

## Base rules

### 1. Documentation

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

### 2. Self-review

The author self-reviews every PR in rounds. Before the first round, ask the user two things:

- Pace: run all rounds without stopping, or stop after each round so the user checks its findings
  before they are fixed.
- Place: on the PR or locally.

On the PR: open it first. In each round the fresh agent posts its findings as review comments, and
the main agent answers every comment as section 3 says. The PR thread is the record.

Locally: the fresh agent reports its findings to the main agent. After the last round, summarize
in "Additional Log and Media" of the PR description the findings of each round and how they were
resolved.

Rounds, adapted from the Anthropic code review method
(<https://claude.dev/blog/solving-code-review-at-anthropic/>):

- A round starts once the tests and lint of the coding guidelines pass. A new agent with a fresh
  context reads the diff against the whole repo and the stated intent: does the change solve its
  problem, fit the system, or break something else? It looks for bugs (the root cause on a bug
  fix), code that could be simpler, and rules of the documentation the change breaks or makes out
  of date.
- Every finding cites a file and line and is tagged Important, Nit or Pre-existing (a bug the
  change did not introduce). Findings are sorted by severity, with few nits. Style-only findings
  that no documented rule covers are dropped. A finding names the whole class of a bug, so every
  instance gets fixed.
- The round reports the number of findings first and says plainly when there is nothing to fix.
- The main agent checks each finding against the code, then fixes it or rejects it with a reason.
- The next round reviews only the diff since the last round and does not repeat earlier findings.
  Stop when a round finds nothing to fix. After three rounds, stop and reconsider the approach
  with the user.
- Tell the user about a finding that keeps coming back, so it can move into the documentation.

### 3. Review comments

- Start every review comment and every reply to a PR comment with `[Agent]`.
- Post findings in the format of section 2, not approvals.
- Answer every comment as the pull request guidelines say.

## Team rules

Extend and override the base rules. Rules added here stay local: leave them out of every commit
and PR.

## Personal rules

Extend and override the team rules. Rules added here stay local: leave them out of every commit
and PR.
