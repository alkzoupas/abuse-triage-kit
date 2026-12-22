# Triage: round 3, takeover fix (code) and outlier amendment draft (design)

The takeover fix is correct, and the amendment draft was not ready. All 14 findings are valid. Those
inside the two stories go back to the authors, and four older ones are listed for later.

- Date: 2026-12-22. Coordinator: Claude Opus 5.6. Authors: two Claude Sonnet 5.6 workers.
- Reviewers: two fresh Claude Opus 5.6 workers, effort medium, single-pass.
- Code candidate: `2be9ee4` against `5b2d1a3`. Design candidate: the uncommitted draft of that day.

## Why there is no second vendor

The owner no longer has OpenAI or another vendor's subscription (2026-12-22). These steps replace it:

1. The reviewer is a different Claude model from the author, in a fresh session. It gets the owner's
   words and the change, and is told not to open the author's explanation.
2. The coordinator writes an acceptance check before seeing the code: a separate reference version,
   random timelines, and a comparison of every feature with the base commit (`checks/accept34.py`).
3. The coordinator plants known bugs and requires the new tests to catch them (`checks/mutants.py`).
4. The coordinator reproduces a finding with separate code before acting on it
   (`checks/verify_squared_z.py`).

Models from one family can share blind spots, so this is weaker than a second vendor on questions of
judgement. The owner decides those.

## Blinding

The code review was not fully blind. It ran in the author's folder, and an automatic handoff showed the
reviewer the author's summary. The design reviewer saw a mechanical handoff with no verdict on the draft.
A later round should use a new worktree.

## Code review: FIX-THEN-SHIP

| # | Finding | Valid? | Action |
|---|---|---|---|
| 1 | P2. The README and the preregistration don't say that the feature changed | Yes | README and evidence notes now. The dated entry is Part A of the amendment draft, which waits for the owner |
| 2 | P3, older. More than 10 events between the login and the change hide a takeover | Yes, from reading the code | Later: it changes benign counts. No takeover in the kit is affected, by the reviewer's count |
| 3 | P3. Time, event and first-login limits are not fully tested | Yes | Tests added now |
| 4 | P3, older. A failed login recorded as `login` with `success=false` still counts as a login | Yes, from reading the code | Later, with the other bring-your-own checks |

Also for later: with old results present, `make demo` can show new first-stage numbers beside old
second-stage ones. The oracle uses "under an hour" where the feature uses "an hour or less".

## Design review: BLOCK

| # | Finding | Valid? | Action |
|---|---|---|---|
| 1 | P1. One middling outlier score stands in for all of them | Yes, reproduced | The LLM must beat two declared scores |
| 2 | P2. An outlier win is out of reach at the published stage 1 | Yes, reproduced: it takes 4 accounts, and the LLM missed about 0.1 and 2 | Stated in the text and in the README sentences |
| 3 | P2. A bug or a stopped run could force a false sentence | Yes | New outcome: "no valid result" |
| 4 | P2. The README sentences are unclear and omit that the LLM's results were known | Yes | Rewritten |
| 5 | The code can't run the plan yet, with three silent failures | Yes, seen in the code | Listed as required code, each with a test |
| 6 | The power section is too optimistic | Yes, reproduced for card testing | Figures replaced |
| 7 to 10 | Overlap count, where results go, row order, old expectation | Yes | Fixed in the text |

Finding 1 corrects this coordinator's own round 2 advice, which proposed IsolationForest alone.

## Closing check of the redraft: APPROVABLE

The same reviewer read the rewritten draft and marked all ten findings closed. It gave two exact wording
fixes, and both are applied. One is the "fewer than 4" README sentence. The other is a fuller account of
what the demo test computes on the eval seeds. The reviewer could not confirm from the code that nobody read the demo output.
That rests on the coordinator's word.
