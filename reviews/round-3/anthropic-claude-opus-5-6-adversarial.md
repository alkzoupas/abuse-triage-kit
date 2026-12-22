# Review: Story 34, new-device takeover feature (claude-opus-5-6, code mode, single pass)

Verdict: FIX-THEN-SHIP

The code fix is correct and complete for the bug described: I found no blocking defect in
`features.py` or `oracle.py`. The one P2 is about provenance and needs a documentation fix only.

## Context seen

- Base `5b2d1a3`, candidate `2be9ee4e9fbb4fd6c6ca1700184e0d4df885a26d` (`HEAD` was the same).
- Read: the diff of `src tests evidence`; `features.py`, `oracle.py`, `rules.py`, `rules.yaml`,
  `schema.py`, `families.py`, `second_stage.py`, `demo.py`, and the relevant parts of `benign.py`,
  `run_eval.py`, `batch_check.py`, `confirm.py`, `report.py`, `PREREGISTRATION.md`, `README.md`,
  `docs/FINDINGS.md`, `docs/byo-events.md`.
- **This was not fully blind.** Before I started, the session showed me an automatic handoff from
  the implementer's session. It said the story was fixed, that all four checks passed, that
  takeover firing on seeds 101 to 103 went from 0 of 100 to 40, 41 and 45, and that benign counts
  did not change. I also saw recent commit subject lines, and file names (not contents) of other
  review files and of the amendment draft. I re-measured the counts myself.
- I fetched the diff in the same step as the skill file, so "Expected behaviour" comes from the
  requirements but was written after I had seen the diff.
- Not opened: `PROGRESS.md`, commit bodies, the amendment draft, any other file in `reviews/`.
  `PROGRESS.md` is changed in this commit, so it may record something I report as missing.

## Expected behaviour

1. A login on a device with no earlier successful use, on an account that has history, followed
   within an hour by a profile or payout change, sets the feature. Earlier failed logins from that
   device do not matter.
2. Failed logins alone never set it. A device already used successfully is not new.
3. An account's first login is not "new", because there is nothing to compare it with.
4. The oracle's takeover bonus follows the same definition.
5. Benign accounts should not start firing in numbers.
6. Published numbers stay as they are, and it stays clear which code produced them.

## Findings (most severe first)

1. **P2, blocks until documented: a preregistered feature and the oracle changed, but only one of
   the documents that publish their numbers says so.** `src/triage_kit/detectors/features.py:94`,
   `src/triage_kit/eval/oracle.py:44`, `README.md:38-39`, `README.md:66-77`, `README.md:183`,
   `src/triage_kit/report.py:1339-1346`.

   Failure: the published files are unchanged, but the documented commands now give other numbers,
   and nothing in the root README or `PREREGISTRATION.md` warns the reader. Measured on dev seeds
   at s = 0.5, base against candidate:

   | seed | cell | base | candidate |
   |---|---|---|---|
   | 101 | rules PR-AUC, account takeover | 0.763 | 0.852 |
   | 102 | rules PR-AUC, account takeover | 0.873 | 0.918 |
   | 101 | oracle PR-AUC, account takeover | 0.951 | 0.958 |
   | 102 | oracle PR-AUC, account takeover | 0.961 | 0.974 |
   | 101 | rules' next 50 add, account takeover held out | 0.907 | 0.930 |
   | 101 | `gb+sim` top 50, card testing held out | 0.269 | 0.231 |
   | 101 | rules' next 50 add, card testing held out | 0.615 | 0.692 |

   The last three rows are the quantities in the README's results table. The card testing rows show that the effect is not limited to account takeover.

   Invariant: a published number must be traceable to the code that produced it. `README.md:183`
   says of the preregistration that "changes are dated amendments".

   Variants:
   - `evidence/.../README.md`: covered for `second_stage.json`. Its table also describes
     `batch_check.json` as holding recomputed recall. That recall depends on stage 1 too
     (`batch_check.py`, `_cells`), and the note does not mention it.
   - Root `README.md` results table: open. It names seed 9001 but no commit.
   - `PREREGISTRATION.md`: open. The diff adds no amendment.
   - `make demo` in a checkout that already has results: open. `demo.py` reruns the first stage but
     not `second_stage`, and `build_report` loads any existing `second_stage.json` and
     `batch_check.json`. The report would then show new first-stage numbers beside old second-stage
     ones under one commit label. This checkout has
     both files in `results/seed9001_s0.50_n5000/`, dated November. I read this path and did not run
     it, because it uses eval seeds.
   - `make confirm` and `make confirm-large`: open. The preregistration freezes "every detector,
     feature" at `f747e3b` for those runs. A rerun now uses a different feature.
   - `docs/FINDINGS.md`: mostly safe, because it names the commits it was copied from.

   Fix: add a dated amendment saying what changed, why, that no eval seed was rerun, and that
   published numbers belong to `889d349` or earlier. Add one line with that commit under the root
   README table, and extend the evidence note to `batch_check.json`. No code change is needed.

2. **P3, already there before this change: 11 events between the login and the change hide the
   takeover.** `src/triage_kit/detectors/features.py:91`, `src/triage_kit/eval/oracle.py:39`.

   Failure: known device, 10 failed logins from a new device, login from it, 11 views, payout change
   10 minutes after the login. The feature is 0 and the oracle gives no bonus. With 10 views the
   feature is 1 and the oracle gives 20.

   Invariant: the rule promises "within an hour", and the code also requires "within the next 11
   events". This is the closest relative of the original bug, since the attacker's own activity
   hides the signal.

   Variants: 11 more failed logins after the successful one also reproduces it. Removing the cap
   changes no takeover account at s = 0.5 or 1.0 on seeds 101 to 103, because the generator plants
   the change within two events of the login. It adds 1, 8 and 5 benign accounts. So it affects
   people who bring their own events, and no takeover result in the kit.

   Fix: stop at the first event more than an hour later instead of after 11 events. Do it as a
   separate change, since it moves benign counts.

3. **P3: the new tests leave the time and event limits, and half of the oracle, unprotected.**
   `tests/test_takeover_feature.py:66`, `tests/test_takeover_feature.py:85`.

   Failure: I ran ten mutants against this file and five survived: feature `<= HOUR` to `< HOUR`;
   feature event cap cut from 11 to 2; feature event cap removed; oracle first-login guard removed;
   oracle one-hour limit removed.

   Invariant: the feature and the oracle hold two copies of one definition, so each boundary needs a
   test on both. They already disagree: at exactly 3600 seconds the feature is 1 and the oracle
   gives no bonus (`<=` against `<`). That disagreement predates this change.

   Variants: the mutants that matter most here were all killed. Those are reverting either fix,
   counting only logins as use of a device, treating failures as history, and dropping the feature's
   first-login guard. I ran only this file against the mutants, not the full suite.

   Fix: add a test at exactly 3600 seconds, one with 10 or more events in between, and oracle
   versions of the first-login and over-an-hour tests.

4. **P3, already there before this change: a failed login recorded as `login` with
   `success=false` still marks the device as known.** `src/triage_kit/detectors/features.py:90-95`,
   `src/triage_kit/eval/oracle.py:38-45`.

   Failure: known device, ten `login` events with `success=false` from a new device, a successful
   login from it, payout change 3,595 seconds later. The feature is 0. In the other direction, one
   such failed login followed by the owner's own payout change gives 1.

   Invariant: a failed login must not count as a login or as use of the device.

   Variants: with the change 600 seconds after the login the feature is 1, but only because the
   first failed attempt was counted as the login. The generator never writes this form. The event
   schema accepts it, and `docs/byo-events.md` does not say that `login` means success. Only a
   comment in `schema.py` does.

   Fix: state it in `docs/byo-events.md`, or reject the combination in the adapter.

## Checked and found sound

- **Other users of "new device".** Only `features.py` and `oracle.py` compute it, and both were
  fixed the same way. The rules and the feature model read the feature. The LLM renderer prints
  device ids and a device count and has no notion of a known device.
- **Effect on seeds 101, 102 and 103.** Takeover accounts firing: 0 to 40, 41 and 45 of 100 at
  s = 0.5, and 0, 1 and 1 to 100, 100 and 100 at s = 1. At s = 0.5 every account with a planted
  login and change fires. Benign accounts firing are unchanged: 24, 19 and 14.
- **Null control.** At s = 0 the feature gains one card testing account (seed 102) and one template
  account (seed 103), which is ordinary benign behaviour in those families.
- **Behaviour that went from firing to not firing.** An account whose only history is failures from
  one device, then a login from another, fired before and does not now. That fits point 3 above, a
  test fixes it on purpose, and it happened to no account in the nine dev datasets.
- **Other features and oracle functions.** I found no other case where a planted event cancels its
  own signal. `browse_never_buy` misses 10 to 16 of 60 scrapers at s = 1 because an ordinary
  purchase cancels it, but its wording says so and `page_velocity` catches all 60.
  `machine_steady_pace` fires on only 3, 1 and 5 template accounts at s = 1, against 32, 42 and 45
  benign ones. That is a weak rule with a different cause, and outside this change.
- **Leakage.** The new condition reads only `e.type`, which is part of the event schema. The
  detectors gained no import.

## Checks run

- `make lint`: exit 0, "All checks passed!", "66 files already formatted".
- `make typecheck`: exit 0, "Success: no issues found in 37 source files".
- `.venv/bin/python -m pytest -q -p no:cacheprovider --ignore=tests/test_demo.py`: exit 0. The
  configured quiet mode prints no count line, so I give none.
- Dev-seed probes, hand-built cases and mutants ran on scratch copies of the two commits.

## Not checked

- The demo test, skipped as the brief allows.
- Anything on eval seeds 9001 to 9009, so I cannot say how far the published numbers would move.
- Metrics on seed 103. The base against candidate comparison covers seeds 101 and 102 only.
- Whether `PROGRESS.md` or the amendment draft already covers finding 1.
