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

## PR Checklist

Before marking your PR as ready:

- [ ] **No new warnings**: Check CI output
- [ ] **Documentation updated**: If you changed behavior
- [ ] **Commit history clean**: Keep Conventional Commits format

## Review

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

### Draft PRs

Use draft PRs for:

- Work in progress (WIP)
- Early feedback requests
- CI testing before full review

Convert to ready when complete.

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
