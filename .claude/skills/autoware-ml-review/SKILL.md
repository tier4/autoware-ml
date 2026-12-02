---
name: autoware-ml-review
description: Self-review of an autoware-ml pull request by its author before maintainers look at it. Reviews the PR against the repository's rules and codebase in a fresh context, posts a review with inline comments prefixed [autoware-ml-reviewer], and marks the draft ready once nothing blocking is left. Run as /autoware-ml-review <pr-number>, again after each round of fixes.
argument-hint: <pr-number> [--dry-run]
disable-model-invocation: true
context: fork
agent: autoware-ml-reviewer
background: false
allowed-tools: Read Grep Glob Bash(gh pr view *) Bash(gh pr diff *) Bash(gh api user *) Bash(gh api graphql *) Bash(git fetch *) Bash(git show *) Bash(git grep *) Bash(git diff *) Bash(git log *) Bash(git rev-parse *) Bash(git status *)
---

# Review an autoware-ml pull request

Arguments: `$ARGUMENTS`. The first is the PR number in `tier4/autoware-ml`. With `--dry-run`,
review and report back, but post nothing and leave the PR's draft state alone.

The goal is the review a maintainer would write, so their time goes to design questions, not
to rules the PR could have followed. Review the change in the context of
the codebase, not the diff alone: placement, reuse of existing code, layering and callers are
judged from the code around the change.

## 1. The PR and its state

- `gh pr view <N> --repo tier4/autoware-ml --json number,title,body,url,author,isDraft,headRefOid,baseRefName,files`
  and `gh pr diff <N> --repo tier4/autoware-ml`.
- Unless `--dry-run`:
  - The caller (`gh api user --jq .login`) must be the PR's author. Otherwise stop and say so.
  - An open, non-draft PR is turned back into a draft first (`gh pr ready <N> --undo`), and the
    report says so. The review decides when it is ready.
- Read the code at the head commit: use the working tree only when `git rev-parse HEAD` equals
  `headRefOid` and `git status` is clean; otherwise `git fetch origin pull/<N>/head` and read
  with `git show <sha>:<path>` and `git grep <pattern> <sha>`.
- Earlier rounds: read the PR's reviews and threads (GraphQL `reviews { body commit { oid } }`
  and `reviewThreads { isResolved path line comments { author { login } body } }`).
  - The newest review whose body starts with `[autoware-ml-reviewer]` gives the commit the last
    round reviewed. Without one, this is round 1.
  - A thread that starts with `[autoware-ml-reviewer]` is settled when it is resolved or the
    author replied with a reason. Raise it again only if the reason is wrong, and then answer in
    that thread rather than in a new comment.

## 2. Review

The scope is the whole PR in round 1. In later rounds it is only the diff since the last
reviewed commit (`git diff <last reviewed sha> <head sha>`), still judged in codebase context,
and earlier findings are not repeated. If the last reviewed commit is no longer an ancestor of
the head (a force-push), review the whole PR again and say so.

1. Read [references/rules.md](references/rules.md), and at the base commit
   `docs/framework/design.md`, `docs/contributing/adding-models.md` and
   `docs/contributing/pull-request-guidelines.md`.
2. Pipe the diff of the scope into `python3 ${CLAUDE_SKILL_DIR}/scripts/check_diff.py`. Each hit
   points at a possible mechanical violation; keep it only if it holds in context.
3. Start two to four independent reviewers (subagent type `autoware-ml-reviewer`), each with the
   PR number, the scope's commit range, the rules file and an emphasis of your choice, for
   example structure and reuse, correctness and contracts, tests and docs. Each reviews the
   scope in codebase context and returns findings with path, line, rule ID and a concrete
   failure scenario.
4. Merge duplicates. Give each remaining finding to a fresh reviewer that tries to refute it
   against the code, running a one-line check where that is cheap. Drop what does not survive.

What counts:

- **blocking**: a rule marked Block in `rules.md`, a correctness bug, or exported output that no
  longer matches eager or the Autoware node.
- **should-fix**: any other rule in `rules.md`, missing tests for new behaviour, docs left stale.
- **nit**: wording and small style. At most five per review.

Not a finding: code the PR did not change (unless the change breaks or duplicates it), anything
pre-commit, ruff or CSpell already reports, and a preference no rule backs. The
order of concerns and the rule IDs come from `rules.md`.

## 3. Post (skip with `--dry-run`)

Before posting, re-read `headRefOid`. If it moved, stop and report that the review is stale.

Post one review with `gh api -X POST repos/tier4/autoware-ml/pulls/<N>/reviews --input <file>`:

```json
{
  "commit_id": "<headRefOid>",
  "event": "COMMENT",
  "body": "[autoware-ml-reviewer] <summary>",
  "comments": [
    {"path": "<file>", "line": 42, "side": "RIGHT", "body": "[autoware-ml-reviewer] ..."},
    {"path": "<file>", "start_line": 40, "start_side": "RIGHT", "line": 44, "side": "RIGHT",
     "body": "[autoware-ml-reviewer] ..."}
  ]
}
```

- One inline comment per blocking, should-fix or nit finding, on a line of the diff. Its body is
  `[autoware-ml-reviewer] <severity> (<rule ID>):` followed by one to three sentences with the
  failure scenario, and a ```` ```suggestion ```` block when the fix is a concrete edit of those lines.
- A line outside the diff makes GitHub reject the whole review (422): such findings, and those
  about the PR title or body, go into the review body instead.
- Body: `[autoware-ml-reviewer] Round <k>, <scope>: <b> blocking, <s> should-fix, <n> nits.`
  (`<scope>` is `whole PR at <short sha>` or `<short sha>..<short sha>`),
  the findings that have no inline comment, and the verdict line. `<k>` is one more than the
  number of earlier `[autoware-ml-reviewer]` reviews.
- No blocking or should-fix finding left, including unsettled ones from earlier rounds: run
  `gh pr ready <N>` and end the body with `Ready for maintainer review.` Otherwise end it with
  `Stays a draft until the blocking and should-fix findings are addressed.`

## 4. Report back

Return the review URL (or, with `--dry-run`, the review as it would have been posted), each
finding as `severity rule path:line` with one sentence, and the PR's draft state. End with:

> Next: go through the findings one at a time. Propose a fix, apply it on the author's approval
> as a new signed-off commit, reply in the thread with `Addressed in <commit URL>.` or with the
> reason for not changing it, push, then run `/autoware-ml-review <N>` again.
