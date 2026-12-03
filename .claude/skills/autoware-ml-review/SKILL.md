---
name: autoware-ml-review
description: Self-review of an autoware-ml pull request by its author before maintainers look at it. Reviews the PR against the repository's documented rules and codebase in a fresh context, posts a review with inline comments prefixed [autoware-ml-reviewer], and marks the draft ready once nothing blocking is left. Run as /autoware-ml-review <pr-number>, again after each round of fixes.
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

Pass `--repo tier4/autoware-ml` to every `gh pr` call, and full `repos/tier4/autoware-ml/...`
paths to `gh api`: the caller's checkout may be a fork.

## 1. The PR and its state

- Stop unless the PR is open.
- Unless `--dry-run`, stop unless the caller is the PR's author, and turn an open, non-draft PR
  back into a draft first (say so in the report). The review decides when it is ready.
- Record the head commit once; the CI check, the worktree, the stale check and `commit_id` all
  use it.
- A round starts only once CI passes on that commit: every check passed or was skipped. If a
  check failed, was cancelled or is still running, or there are no checks, stop: post nothing
  and report it. Without the `run:build-and-test` label, `build-and-test-required` fails by
  design and counts as passing. `autoware-ml-review` fails until this skill has posted a
  review, so it counts as passing too.
- Work in a temporary worktree of that commit, so the review does not depend on the caller's
  checkout: `git worktree add --detach <dir>` in a new temporary directory, then in it
  `gh pr checkout <N> --repo tier4/autoware-ml --detach`; stop unless `git rev-parse HEAD` is
  the recorded commit. Remove the worktree when the review concludes, also after an early stop.
- Earlier rounds: read the PR's reviews (with their commit), PR comments and review threads;
  only GraphQL gives a thread's resolution (`reviewThreads { nodes { isResolved comments {
  nodes { body } } } }` with `gh api graphql`).
  - The newest review whose body starts with `[autoware-ml-reviewer]` gives the commit the last
    round reviewed. Without one, this is round 1.
  - A thread that starts with `[autoware-ml-reviewer]` is settled when it is resolved or its
    last comment is a reply without that prefix (every comment comes from the author's account).
    Raise it again only if the reply's reason is wrong, as a reply in that thread.
  - Findings in the body of the last `[autoware-ml-reviewer]` review have no thread. The author
    answers one in a PR comment that quotes it; that settles it like a reply. Re-check the
    unanswered ones; those still valid go into this round's body again as carried forward.
  - Open findings are unsettled threads (severity from their first comment) and carried-forward
    findings.

## 2. Review

The scope is the PR's own changes, still judged in codebase context. In round 1 that is the PR
diff. In later rounds it is only the PR's own commits since the last reviewed one
(`git log -p --first-parent --diff-merges=cc <last reviewed sha>..HEAD` in the worktree), which
shows conflict resolutions but leaves out changes merged in from the base branch, and earlier
findings are not repeated. If the last reviewed commit is no longer an ancestor of the head (a
force-push), review the whole PR again, say so, and post no new thread for a finding whose
thread is settled.

1. The rules are the project's instructions and docs, read in the worktree: `AGENTS.md` and
   `CLAUDE.md` at the root (where present; the review starts without any instruction files, so
   that no one's personal ones apply), `docs/contributing/` (coding and pull request guidelines,
   adding models), `docs/framework/design.md` and the `docs/user-guide/` page of each area the PR
   touches.
2. Start reviewers of subagent type `autoware-ml-review-worker`: one when the scope changes
   fewer than about 300 lines, otherwise two or three, each with an emphasis of your choice
   (for example structure and reuse, correctness and contracts, tests and docs). Give each the
   PR number, its title and body, the worktree, the scope and the files above. Each reviews
   the scope in codebase context and looks for bugs (on a bug fix, whether it fixes the root
   cause), code that could be simpler, documented rules the change breaks, docs it makes out of
   date, and changes beyond what the PR says it does. It also judges the tests: enough, so every
   new behaviour and its edge cases (empty input, last element, order) has a test that would fail
   on the bug, and not too many, so no test repeats another or only checks what the framework
   already guarantees. Each finding names the whole class of the problem and lists every
   instance in the scope, with path, line, the documented rule it breaks (if any) and a concrete
   failure scenario.
3. Merge duplicates. Give all remaining findings, with the worktree and the scope, to one fresh
   `autoware-ml-review-worker` that tries to refute each against the code, running a one-line
   check where that is cheap. Drop what does not survive.

What counts, scope and structure first, then correctness, then the rest:

- **BLOCKING**: a PR that does more than one thing (the pull request guidelines: one feature or
  fix per PR), that is changes unrelated to its stated purpose; the finding says what moves to
  which PR and what can land first. Also a correctness bug, including exported output that no
  longer matches eager or the Autoware node.
- **SHOULD-FIX**: a large but focused change that splits into smaller PRs (say how), a
  documented rule the change breaks, missing tests or tests that cannot fail on the bug, docs
  left stale, and related changes the PR title and body do not mention.
- **NIT**: wording and style, including preferences no documented rule covers, and redundant
  tests. At most five per review.

Not a finding: code the PR did not change (unless the change breaks or duplicates it), and
anything pre-commit, ruff or CSpell already reports.

## 3. Post (skip with `--dry-run`)

Before posting, check that the PR's head is still the recorded commit; if it moved, stop and
report that the review is stale.

Post one review with `gh api -X POST repos/tier4/autoware-ml/pulls/<N>/reviews --input <file>`:

```json
{
  "commit_id": "<head commit>",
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

- One inline comment per finding, on a line of the diff. Its body is
  `[autoware-ml-reviewer] [<severity>]`, for example `[autoware-ml-reviewer] [SHOULD-FIX]`,
  followed by one to three sentences with the failure scenario, and a ```` ```suggestion ````
  block when the fix is a concrete edit of those lines.
- A line outside the diff, or a `start_line` in another hunk than its `line`, makes GitHub reject
  the whole review (422): such findings, and those about the PR title or body, go into the review
  body instead.
- Body: `[autoware-ml-reviewer] Round <k>, <scope>: <b> BLOCKING, <s> SHOULD-FIX, <n> NIT.`
  (`<scope>` is `whole PR at <short sha>` or `<short sha>..<short sha>`), the findings that have
  no inline comment, the carried-forward ones, the findings that come back after an earlier
  round's fix or answer (marked recurring, a candidate for the docs), and the verdict line. `<k>`
  is one more than the number of earlier `[autoware-ml-reviewer]` reviews.
- With no BLOCKING finding in this round and none open from earlier rounds, end the body with
  `Ready for maintainer review.`; otherwise with `Stays a draft until the BLOCKING findings are
  addressed.` Post the review, check that GitHub accepted it, and only then mark the PR ready for
  a ready verdict. SHOULD-FIX and NIT findings do not keep the PR a draft.

## 4. Report back

Return the review URL (or, with `--dry-run`, the review as it would have been posted), each
finding as `severity path:line` with one sentence, and the PR's draft state. End with:

> Next: go through the findings one at a time. Check each against the code first, then propose a
> fix and apply it on the author's approval as a new signed-off commit, or reject it with a
> reason. Reply in the thread (for a finding in the review body: a PR comment that quotes it)
> with `Addressed in <commit URL>.` or the reason, push, then run `/autoware-ml-review <N>` again.
> Tell the author about every finding marked recurring, so it can move into the docs.
