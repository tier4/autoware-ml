---
icon: lucide/git-merge
---

# Pull Request Guidelines

This page covers how to create effective pull requests for Autoware-ML.

## Before You Start

1. **Check existing PRs** - Someone might already be working on it
2. **Open an issue first** - For significant changes, discuss the approach
3. **Keep PRs focused** - One feature or fix per PR

## Creating a Pull Request

### 1. Branch Naming

Use descriptive branch names:

```text
feat/add-my-model
fix/lidar-projection-crash
docs/improve-quickstart
refactor/simplify-transforms
```

### 2. PR Title and Commit Messages

PR titles and commit messages follow [Conventional Commits](https://www.conventionalcommits.org/),
for example `feat: add my model implementation`. CI checks the PR title against the types in
[`semantic-pull-request.yaml`](https://github.com/tier4/autoware-ml/blob/main/.github/workflows/semantic-pull-request.yaml).

### 3. Signed Commits

Sign off every commit with `git commit -s`. CI checks the
[DCO](https://developercertificate.org/).

### 4. PR Description

Fill out every section of the
[PR template](https://github.com/tier4/autoware-ml/blob/main/.github/PULL_REQUEST_TEMPLATE.md).

## Draft and Ready

Open every PR as a draft. Mark it ready for review when CI passes without new warnings and no
blocking finding of the [review](#review) is open.

## Review

A review reads the change in the context of the codebase, against the PR title and body: does it
solve its problem, fit the system, break something else, or change more than it says? It looks
at scope and structure first, then correctness, then the rest.

- **Blocking**, the PR stays a draft: the PR does more than one thing, or it has a correctness
  bug, including exported output that no longer matches eager or the Autoware node.
- **Should fix**: a large PR that splits into smaller ones, a broken
  [coding guideline](coding-guidelines.md), tests short of the [Tests](coding-guidelines.md#tests)
  rules, stale docs, a change the title and body do not mention, or a fix that does not reach
  the root cause.
- **Nit**: wording and style, code that could be simpler, and a preference no guideline covers.

A comment names the whole class of a problem and every place it occurs. Code the PR leaves
alone is out of scope unless the change breaks or duplicates it. What pre-commit or CSpell
reports is not a review comment.

Answer every review comment, with the fix or the reason for keeping the code. When a commit
addresses a comment, end the reply with "Addressed in <commit link>."
Resolve a comment once you addressed it. Leave it open if you disagree or solved it another way,
so the reviewer decides.

Once a review has started, push new commits instead of force-pushing, so reviewers can see the
diff since their last review. Merge `main` into the branch instead of rebasing. The squash merge
combines the commits.

## Merging

### Merge Strategy

We use **squash and merge** to keep history clean. Your commits will be combined into one, therefore the PR title should be a concise description of the changes.

### Who Merges?

Maintainers merge approved PRs.

## Special Cases

### Large Changes

For significant features:

1. Open an issue
2. Get buy-in on the approach
3. Split the change into
   [stacked pull requests](https://docs.github.com/en/pull-requests/how-tos/stacked-pull-requests),
   each based on the branch of the one before

### Changes That Need Agreement

Agree with a maintainer, in an issue or in the pull request, before you:

- add or upgrade a dependency, or change `pixi.lock`
- change the dataset schema in `autoware_ml/databases/schemas/`
- remove or weaken a failing test
- change a license

### Breaking Changes

If your change breaks backward compatibility:

1. Clearly mark in PR title: `feat!: change config format`
2. Update relevant documentation
3. Notify in PR description

## Getting Help

Stuck on something?

- Ask in the PR comments
- Open an issue
- Tag a maintainer (sparingly)
