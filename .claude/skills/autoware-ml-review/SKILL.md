---
name: autoware-ml-review
description: Self-review of an autoware-ml pull request by its author before maintainers look at it. Reviews the PR against the repository's rules and codebase in a fresh context, posts a review with inline comments prefixed [autoware-ml-reviewer], and marks the draft ready once nothing blocking is left. Run as /autoware-ml-review <pr-number>, again after each round of fixes.
argument-hint: <pr-number> [--dry-run]
disable-model-invocation: true
context: fork
agent: autoware-ml-reviewer
background: false
---

# Review an autoware-ml pull request

Arguments: `$ARGUMENTS`. The first is the PR number in `tier4/autoware-ml`. With `--dry-run`,
review and report back, but post nothing and leave the PR's draft state alone.

The goal is the review a maintainer would write, so their time goes to design questions, not
to rules the PR could have followed. Review the change in the context of the codebase, not the
diff alone: placement, reuse of existing code and callers are judged from the code around the
change. Read it against its stated intent, the PR title and body: does it solve its problem, fit
the system, or break something else, and does it change more than it says?

## 1. The PR and its state

- `gh pr view <N> --repo tier4/autoware-ml --json number,title,body,url,author,isDraft,headRefOid,baseRefName,baseRefOid,files`
  and `gh pr diff <N> --repo tier4/autoware-ml`.
- Unless `--dry-run`:
  - The caller (`gh api user --jq .login`) must be the PR's author. Otherwise stop and say so.
  - An open, non-draft PR is turned back into a draft first (`gh pr ready <N> --undo`), and the
    report says so. The review decides when it is ready.
- Work in a temporary worktree of the head commit, so the review does not depend on the
  caller's checkout: `git fetch origin pull/<N>/head`, then `git worktree add --detach <dir>
  <headRefOid>` with `<dir>` from `mktemp -d`. When the review concludes, also after an early
  stop, remove it with `git worktree remove --force <dir>`.
- A round starts only once lint and tests pass in that worktree: `pixi run -e dev
  install-project` (builds the compiled ops; the first `pixi run` there installs the environment
  from pixi's cache, which takes a few minutes), then `pixi run -e dev pre-commit run --files
  <changed files>` and `pixi run -e dev pytest autoware_ml/<package>` for every package the PR
  changes. If any fails, stop: post nothing and report the failures.
- Earlier rounds: read the PR's reviews and threads (GraphQL `reviews { body commit { oid } }`
  and `reviewThreads { isResolved path line comments { databaseId body } }`).
  - The newest review whose body starts with `[autoware-ml-reviewer]` gives the commit the last
    round reviewed. Without one, this is round 1.
  - A thread that starts with `[autoware-ml-reviewer]` is settled when it is resolved or its
    last comment is a reply without that prefix (every comment comes from the author's account).
    Raise it again only if the reply's reason is wrong, as a reply in that thread:
    `gh api -X POST repos/tier4/autoware-ml/pulls/<N>/comments/<databaseId of its first
    comment>/replies -f body='[autoware-ml-reviewer] ...'`.
  - Findings in the body of the last `[autoware-ml-reviewer]` review have no thread: re-check
    them in this round, and those still valid go into this round's body again and count as open.

## 2. Review

The scope is the PR's own changes, still judged in codebase context. In round 1 that is
`<merge-base of baseRefOid and head>..<head>`. In later rounds it is only the PR's own commits
since the last reviewed one (`git log -p --first-parent --no-merges <last reviewed sha>..<head>`),
which leaves out changes merged in from the base branch, and earlier findings are not repeated.
If the last reviewed commit is no longer an ancestor of the head (a force-push), review the whole
PR again, say so, and post no new thread for a finding whose thread is settled.

1. Read [references/rules.md](references/rules.md), and at `baseRefOid`
   `docs/framework/design.md`, `docs/contributing/adding-models.md` and
   `docs/contributing/pull-request-guidelines.md`.
2. Start reviewers of subagent type `autoware-ml-review-worker`: one when the scope changes
   fewer than about 300 lines, otherwise two or three, each with an emphasis of your choice
   (for example structure and reuse, correctness and contracts, tests and docs). Give each the
   PR number, its title and body, the worktree, the scope's commit range and the rules file.
   Each reviews the scope in codebase context and looks for bugs (on a bug fix, whether it fixes
   the root cause), code that could be simpler, rules and docs the change breaks or makes out of
   date, and changes beyond what the PR says it does. Each finding names the whole class of the
   problem and lists every instance in the scope, with path, line, the rule it breaks and a
   concrete failure scenario.
3. Merge duplicates. Give all remaining findings to one fresh `autoware-ml-review-worker` that
   tries to refute each against the code, running a one-line check where that is cheap. Drop
   what does not survive.

What counts:

- **blocking**: a rule marked Block in `rules.md`, a correctness bug, or exported output that no
  longer matches eager or the Autoware node.
- **should-fix**: any other rule in `rules.md`, missing tests for new behaviour, docs left stale,
  and changes the PR title and body do not mention.
- **nit**: wording and style, including preferences no rule covers. At most five per review.

Not a finding: code the PR did not change (unless the change breaks or duplicates it), and
anything pre-commit, ruff or CSpell already reports. The order of concerns comes from
`rules.md`.

## 3. Post (skip with `--dry-run`)

Before posting, re-read `headRefOid`. If it moved, stop and report that the review is stale.

Post one review with `gh api -X POST repos/tier4/autoware-ml/pulls/<N>/reviews --input <file>`:

```json
{
  "commit_id": "<headRefOid>",
  "event": "COMMENT",
  "body": "[autoware-ml-reviewer] <summary>",
  "comments": [
    {"path": "<file>", "line": 42, "side": "RIGHT",
     "body": "[autoware-ml-reviewer] [<severity>] ..."},
    {"path": "<file>", "start_line": 40, "start_side": "RIGHT", "line": 44, "side": "RIGHT",
     "body": "[autoware-ml-reviewer] [<severity>] ..."}
  ]
}
```

- One inline comment per blocking, should-fix or nit finding, on a line of the diff. Its body is
  `[autoware-ml-reviewer] [<severity>]`, for example `[autoware-ml-reviewer] [should-fix]`,
  followed by one to three sentences with the failure scenario, and a ```` ```suggestion ````
  block when the fix is a concrete edit of those lines.
- A line outside the diff, or a `start_line` in another hunk than its `line`, makes GitHub reject
  the whole review (422): such findings, and those about the PR title or body, go into the review
  body instead.
- Body: `[autoware-ml-reviewer] Round <k>, <scope>: <b> blocking, <s> should-fix, <n> nits.`
  (`<scope>` is `whole PR at <short sha>` or `<short sha>..<short sha>`),
  the findings that have no inline comment, the findings that repeat one from an earlier round
  (marked recurring, a candidate for the docs), and the verdict line. `<k>` is one more than the
  number of earlier `[autoware-ml-reviewer]` reviews.
- With no blocking finding left, including open ones from earlier rounds, end the body with
  `Ready for maintainer review.`; otherwise with `Stays a draft until the blocking findings are
  addressed.` Post the review, check that GitHub accepted it, and only then run
  `gh pr ready <N>` for a ready verdict. Should-fix findings and nits do not keep the PR a draft.

## 4. Report back

Return the review URL (or, with `--dry-run`, the review as it would have been posted), each
finding as `severity path:line` with one sentence, and the PR's draft state. End with:

> Next: go through the findings one at a time. Check each against the code first, then propose a
> fix and apply it on the author's approval as a new signed-off commit, or reject it with a
> reason. Reply in the thread with `Addressed in <commit URL>.` or the reason, push, then run
> `/autoware-ml-review <N>` again. Tell the author about every finding marked recurring, so it
> can move into the docs.
