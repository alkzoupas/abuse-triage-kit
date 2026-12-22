# Review: outlier second-stage comparison, code (claude-opus-5-6, code mode, single pass)

Verdict: FIX-THEN-SHIP

No blocking findings. I found nothing that would make the single seed 9001 run wrong, impossible or
different from the amendment's primary comparison. Finding 1 is cheap to fix before the run and
cannot be fixed after it without a second computation on seed 9001.

## Context seen

- Target: `git diff fa51d67 4d9febb -- src tests`. Requirement: PREREGISTRATION.md, amendment
  2026-12-22, and the 2026-11-09 amendment it refers to (with its clarification).
- Also read: `second_stage.py`, `splits.py`, `run_eval.py`, `features.py`, `feature_model.py`,
  `rules.py`, the generator's `__init__.py`, parts of `metrics.py`, `schema.py` and `report.py`,
  and `evidence/seed9001_s0.50_n5000/README.md`.
- Seen early: five commit subject lines injected at startup (one says the amendment draft was
  reviewed, another that a code review's gaps were closed), one of them again from my own
  `git log --oneline -1`, and the names (not contents) of files in `reviews/round-3/checks/`.
  I opened no commit body, earlier review, PROGRESS.md or amendment draft.
- The requirement, diff and tests were loaded together, so the expectations below come from the
  amendment but were not written down before I saw the code. The review is not fully blind.
- The author is another Claude model, so this is not a cross-vendor review.

## Expected behaviour

- Fresh data; both scores fitted on all 5,000 accounts, 34 columns, dataset order, no labels.
- Stage 1 `gb+sim` at 50; stage 2 at 50 and 100; fractional ties; per-cell seeds of
  `second_stage.py`; differences taken inside each replicate, then widened and not clipped.
- "Outlier score ahead" takes precedence; only the two primary scores at 50 held out decide.
- A missing v2 score, a missing or changed LLM file, a dirty tree or an existing output stops the run.
- A failed run leaves no number. A finished run holds everything the README and FINDINGS need.

## Findings (most severe first)

1. **The output omits three per-cell fields that the 2026-11-09 analysis records, and two of them
   cannot be recovered later. Not blocking.** `src/triage_kit/eval/outlier_second_stage.py:210-228`,
   against `src/triage_kit/eval/second_stage.py:160,171-173`. Missing: `stage1_boundary_tie`,
   `diff_vs_random` with its interval, and `stage2_precision`.
   Failure: the refitted stage 1 has a tie at its budget in some cell. The 2026-11-09 clarification
   says the two-stage tie rule is then only a surrogate for the exact expectation (1/3 against 1/4 in
   its example), and that the published file records this per cell. The new file cannot show whether
   the published counts are exact, and finding out would need another stage 1 fit on seed 9001.
   Invariant: whatever may have to be reported from the one run is in its output file.
   Variants: `stage2_precision` can be derived (added recall x `n_pos` / budget), up to rounding. The
   interval of the difference from `random` cannot. The tie flag cannot. I found no stage-1 budget tie
   in any of the 12 cells on seeds 101, 102 and 103, so a tie is unlikely.
   Why it does not block: the amendment's "Also reported" list names none of the three. "Everything
   else is as in the 2026-11-09 amendment" can be read as including them.
   Fix: add the three fields and extend `test_cell_equals_cell_second_stage` to compare them. No
   existing value changes.

2. **The tests do not pin how the outlier scores are fitted and joined. Not blocking.**
   `tests/test_outlier_second_stage.py:88` (shape only), code at `outlier_second_stage.py:365`.
   Failure: each of these mutants passes all 53 tests: fit with the similarity columns added; fit on
   the test accounts only; attach the scores to the wrong accounts.
   Invariant: a test fails when a declared setting of a primary score changes.
   Why it does not block: the code is right, and it reproduces the amendment's dev table (below), a
   check the amendment requires before the run.
   Fix: in one small run, compare `iforest_mean` and `squared_z` added recall with values computed in
   the test from `feature_matrix(data)` on all accounts.

3. **The tests do not pin which interval decides the verdict. Not blocking.** Code at
   `outlier_second_stage.py:303-310`.
   Failure: a mutant that decides from `ci95_plain` instead of the widened `ci95` passes all 53
   tests. Unlike finding 2, the dev table would not catch it, because that table has no intervals.
   Invariant: the result uses the widened intervals.
   Variants that also pass: `below` filled from the wrong end of the interval; the "no interval"
   guard removed; the `add_old` call removed from `compute` (its test, line 485, calls `add_old`
   directly). Variants the tests do catch: primary taken from budget 100, primary taken from the
   in-family cells, the wrong overlap part in `llm_missed`, and reversed rule pairs.
   Why it does not block: the current code uses `ci95` in all three places.
   Fix: test `_primary` on hand-made cells where the plain and widened intervals disagree, and where
   one score's interval is below 0.

4. **Missing old values are skipped without a message. Not blocking.** `outlier_second_stage.py:400`.
   Failure: if `second_stage.json` is absent, the run finishes without the "old against new" values.
   Invariant: a declared output is present or the run stops. In practice the clean-tree guard covers
   this, since the file is tracked, and the values can be added later without touching seed 9001.
   Fix: refuse in `_check_eval` when the file is absent.

## What I checked and found correct

**Amendment against code**
- Score settings, negation, mean over five states, population standard deviation, zero-spread
  columns, 34 columns, all accounts, dataset order, seeds, pairing, widening and no clipping match.
- A script extracted sentences A, N, O, the "fewer than 4" sentence and the nine table rows from
  PREREGISTRATION.md and compared them with the code for both types and all three `[method]` forms.
  Output: `sentences and 9 rows match the amendment text 6`.
- `compute(seed, n_boot=5)` on dev seeds matches all 27 values in the amendment's table to three
  decimals. Point estimates do not depend on the number of replicates.

| type | IsolationForest | sum of squared z-scores | all rules |
|---|---|---|---|
| takeover | 0.395 / 0.486 / 0.632 | 0.558 / 0.714 / 0.763 | 0.930 / 0.914 / 0.947 |
| card testing | 0.654 / 0.548 / 0.586 | 0.692 / 0.710 / 0.724 | 0.692 / 0.710 / 0.724 |
| scraping | 0.565 / 0.579 / 0.591 | 0.783 / 0.789 / 0.773 | 0.826 / 0.789 / 0.864 |

**Guards and write path, end to end**
- I ran the real `main()` with 1,000 replicates in a scratch clone. The eval constants were pointed
  at seed 101, the LLM scores were synthetic with matching hashes, and the real `second_stage.json`
  supplied the old values. The git guards were not faked. It exited 0 in 49 seconds, wrote valid
  JSON with commit, versions, old values and the primary block, and printed only the path. A second
  call was refused because the output exists.
- The commit is read before computing, so the output file cannot mark its own run as dirty.
- Output goes to a temporary file and is then renamed. An exception removes the temporary file. A
  hard kill during the write could leave it, and the clean-tree guard would then refuse a repeat.

**Edge values**
- A replicate cannot lack positives: abuse units are resampled separately and each contains one.
- Seeds 101 to 103 have no non-finite feature. The feature code guards each division.
- `-0.0` is neither below nor above 0 in `verdict`, and ties with `0.0` in `take_top_k`.
- `verdict` and `below` both use the 6-decimal intervals, so they agree.

**Seed 9001 ids**
- I ran only `generate(GeneratorConfig(seed=9001, s=0.5, n_accounts=5000))`, then read account ids and
  `created_at`. I did not read labels or meta, and ran no feature, detector or metric.
- 5,000 accounts were generated. Each LLM file holds 1,922 ids, all of them generated, and both
  files hold the same ids. All values are numeric.
- The published `second_stage.json` gives 1,712 benign + 210 abuse = 1,922 test accounts.
- `git diff --stat 889d349 4d9febb -- src config pyproject.toml` lists no generator, split or schema
  file, so the same test accounts are expected.
- 40 unscored accounts were created at or after the earliest scored one. That fits the split rule
  that excludes group members on the far side of the cutoff, but I did not confirm it, because it
  needs labels. If a test account did lack a v2 score, the run would stop before any metric.

**Commands**
- `python -m pytest -p no:cacheprovider tests/test_outlier_second_stage.py tests/test_second_stage.py`:
  exit 0, `69 passed in 5.92s`.
- 11 mutants, each in its own scratch copy, against `tests/test_outlier_second_stage.py`: 4 caught,
  7 passed (`53 passed`), all named in findings 2 and 3.
- `triage_kit.__file__` pointed into this worktree. Python 3.12.13, scikit-learn 1.9.1, numpy 2.5.4.

## Not checked

- Exact equality of the seed 9001 test set with the scored ids, for the reason above.
- The full test suite, `make demo`, lint and types. The demo is barred by the brief.
- The state of the main checkout, where untracked files would make the run refuse to start.
- Whether stage 1 has a budget tie on seed 9001 (finding 1).
- Whether the stage 1 fit is identical across thread counts. All my runs used `OMP_NUM_THREADS=2`.
