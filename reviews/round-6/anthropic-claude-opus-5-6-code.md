# Review: harder data, before the one eval run (claude-opus-5-6, code mode, single pass)

Verdict: FIX-THEN-SHIP

I found no error in any number the code computes, and nothing that would void the run. One fix must go in before the run: the file does not save what took the flags, and that cannot be added later. The other findings are optional before the run.

## Context seen

- Base `8be04c3`, candidate `03c11aa6579fa9cdfb544fb945dce4f986f56df2`. Same model family as the author, so this is not a cross-vendor review.
- Read in full: the 2026-12-22 "harder data" entry, `eval/harder_data.py`, `eval/check_b.py`, `generator/habits.py`, `generator/benign.py`, `generator/families.py`, `generator/__init__.py`, and the detectors' feature, model and rule files. Read in part: `eval/splits.py`, `eval/metrics.py`, `eval/second_stage.py`, `eval/outlier_second_stage.py`, `tests/test_harder_data.py`. Read in full: `tests/test_sealed_seeds.py`.
- Seen early: five commit subjects, which the session start and one `git log --oneline` showed. They say that check B passed at the first attempt and that the coordinator has a separate version of the calculation. I did not open that version, commit bodies, `PROGRESS.md`, the draft amendment or other rounds. A listing of `reviews/` showed me the folder names only.
- Memory injected at session start gave general project facts. It held no findings about this change.

## Expected behaviour

From the entry. I drew this up after the entry was on screen and before judging the code, but I did not save it to a file first.

- Habits come from a stream per data set seed, account and habit. Abuse and ordinary accounts hold them at equal rates, and ordinary events stay as in standard mode.
- Every test account is in one queue. For type T, `gb+sim` trained without T and its relatives flags 200, then a second stage flags 200 of the rest. Ties are fractional.
- Outlier scores are fitted on all accounts, on the 34 features. All rules are on.
- Each data set gives one number per quantity. The interval is a t-interval with 39 degrees of freedom, rounded to 6 decimals, not clipped. Differences are taken inside a data set.
- The bar, question 2 and the null control use "wholly above 0" and "excludes 0". Two null misses void the run.
- The run refuses a dirty tree, an earlier result, and a missing, failed or stale check B. A crash writes and prints no eval number.

## Findings (most severe first)

1. **The result file does not say what took the flags, nor how large the training sets were.** `src/triage_kit/eval/harder_data.py:148` (`type_numbers`) keeps recalls only. Lines 220 to 236 keep the test count per type and `n_test`. Null data sets keep AUCs and no counts.
   **Must be fixed before the run.**
   - Failure: the README will say "A low figure can also mean that other abuse took the flags". No saved number can show whether that happened. The same holds for "how many of the 200 flags went to accounts with odd habits", which is the point of the messy data. Section I forbids a rerun on these seeds, so neither can be recovered.
   - Evidence that it matters: on dev seeds 101 to 103, stage 1's 200 flags went to other abuse 62 to 152 times, to ordinary accounts 44 to 125 times and to the type itself 1 to 19 times, depending on the type.
   - Invariant: anything needed to read or audit a one-time result is saved with it.
   - Variants, also unsaved: precision of each stage, training accounts per type in each fold, test accounts per type at s = 0, and any fingerprint of the generated data. The number of ordinary test accounts at s = 0.5 can be derived, so it is not missing.
   - Fix: in `data_set`, add for each type, budget and stage the flag weight on the type, on each other type, on ordinary accounts with a habit and on ordinary accounts without one. `flag_shares` in `outlier_second_stage.py` gives the weights and `held_habits` gives the habits. Add training counts per type for each of the seven models, test counts at s = 0, and a SHA-256 of each data set's accounts, events and labels. Report these without a verdict. Then rerun `--dev` and require that every existing field in `data_sets` and `answers` is unchanged. This does not touch check B's hash.

2. **Two runs started together both finish, both print, and the second overwrites the first.** `harder_data.py:576` tests for the file only at the start, and `harder_data.py:608` uses `os.replace`, which overwrites. Optional before the run if only one person can start it.
   - Failure: I started two stubbed runs one second apart in a clone. Both exited 0 and both said "wrote .../results.json". The numbers would be equal, because the calculation is deterministic, but the start and end times and possibly the commit would be the second run's.
   - Invariant: the file is written once.
   - Variants: a second start after the first has finished is refused correctly. Only the overlap reproduces.
   - Fix: replace `os.replace(tmp, path)` with `os.link(tmp, path)`, which fails if the file exists. Give the temporary file a name that includes the process id, since both runs share one name now.

3. **A failure after the last data set gives no way to find its cause.** `harder_data.py:681` prints only the exception's type. Optional before the run.
   - Failure: I made one of the 160 stubbed data sets return a NaN. All 160 finished, then the program printed "failed: ValueError. Nothing was written." It names no line, data set or quantity. The same failure would come back on the permitted unchanged rerun, and finding it would mean computing eval numbers outside the run.
   - Likelihood: low. The full path ran cleanly on real dev data, and the fewest test accounts I saw for a type was 18.
   - Invariant: a crash must be diagnosable without showing an eval number.
   - Variants: a failure inside a data set does name the seed, s and habit scale, but no code line. A killed worker names whichever job is reported first, which may not be the one that died.
   - Fix: print file, function and line for each traceback frame and leave out the message. Do the same in `_guarded`.

4. **Check B's hash leaves out two files the check depends on.** `src/triage_kit/eval/check_b.py:171` to 180 omits `detectors/rules.py`, which decides whether a rule fires in check 4, and `schema.py`, whose `group_events` builds every account's timeline. No fix is needed before the run if neither file changes.
   - Failure: I edited both files in a clone and `code_hash()` still matched the saved pass. The run would then accept a stale pass.
   - It has not happened: between the check B commit `29e1453` and HEAD, only `harder_data.py` and `splits.py` differ under `src`.
   - Invariant: "a check B pass for this code" (section H).
   - Fix: do not edit `check_b.py` now. It is part of its own hash, so any edit makes the saved pass stale. Before the run, confirm that `git diff --stat 29e1453 HEAD -- src` lists only `harder_data.py` and `splits.py`. If you want a guard in code, put it in `refuse_unless_allowed`.

5. **The README table does not say what its brackets are.** `harder_data.py:418` prints `0.098 (0.088 to 0.107)`, and no sentence says that this is a mean over 40 data sets with a 95% interval. Can wait until after the run, because the numbers are saved.
   - Failure: an outsider can read the brackets as a range over data sets.
   - Section G fixes the sentences but asks for a table "with intervals", so a column label is probably allowed. The owner should decide.
   - Fix: write "mean (95% interval)" in the table header.

## Checked, with no finding

- Independent calculation: I rewrote the folds, relatives, queue, fractional flags, rule scores, outlier scores, recalls and AUCs from the entry. I shared only the generator, the feature table and the rules' conditions with the kit. On seeds 101, 102 and 103 at s = 0.5 and seed 102 at s = 0, the largest difference from `data_set` was 1.1e-16.
- Parallel runs: seed 101 at s = 0.5 and s = 0 gave the same SHA-256 with 1, 2 and 8 threads and three hash seeds. A run with 8 processes gave the same two data sets exactly. The job order in the result is fixed.
- Check B: all 12 data sets recomputed. Every saved value is identical, the hash matches, and all four checks pass.
- Habits: benign and abuse shares are close at s = 0 on all three seeds. No ordinary event of an ordinary account changes in messy mode. The health check reports nothing. Shares are also close between the training and test parts.
- One small wording gap: "bought elsewhere" reviews are one clause with a capital letter and a full stop (`habits.py:130`). The entry says only "one `REVIEW_CLAUSES` entry". No feature changes, because only the word count is used.
- Rule score ties: two rule combinations that both equal 0.928 differ in the last bit, so they are not treated as tied. Rounding the scores to 12 decimals changed no recall in 945 calls on the dev seeds.
- Guards, stubbed: a dirty tree is refused. A killed worker, a late NaN and Ctrl-C all leave no file and print no number. A repeat start after success is refused, by the dirty-tree check first.
- README text: built for a clear leader, several methods, none better than random, "more of stage 1" as leader, and a void run. All read correctly and match the entry's sentences. With the saved check B, "One simple measure still separates" names account takeover and card testing. Takeover's mean is 0.804, just over the 0.80 line.
- Run time: 12 dev data sets took 14 seconds with 8 processes, so 160 should take about 3 minutes on this machine if it is otherwise idle.

## Not checked

- Seeds 9001 to 9009 and 9101 to 9140: nothing was generated. I left out `tests/test_sealed_seeds.py` and one test in `test_harder_data.py`, because they pass sealed seeds to the generator, although they stop before generation.
- Whether the null control passes at 40 data sets. Three dev seeds cannot show that.
- Whether the t-interval covers as section K says. The entry fixes that choice.
- Another operating system, processor or library version. The result file records library versions and no platform.
- A crash leaves no trace on disk. Disclosure depends on whoever starts the run, so keep its terminal output.

## Commands

All Python ran with `PYTHONPATH` set to this worktree's `src`, or to a scratch clone's for the guards. `triage_kit.__file__` pointed into the worktree. Scripts are in `/private/tmp/claude-501/s/999799985681/scratchpad/w`.

| command | exit | result |
|---|---|---|
| `cb.py` (check B recomputed) | 0 | `values identical True`, `hash equal True` |
| `ds.py` with `OMP_NUM_THREADS` 1, 2, 8 | 0, 0, 0 | `1f83e8ca2e596be4` each time |
| `indep.py 101 .5`, `102 .5`, `103 .5`, `102 0` | 0 each | worst absolute difference 1.1e-16 |
| `hab.py 101`, `102`, `103` | 0 each | health check empty |
| `tie.py 101`, `102`, `103` | not captured per process | each printed `calls 315`, largest change 0.0 |
| `readme.py` (made-up results) | 0 | five texts |
| `python -m triage_kit.eval.harder_data --dev --out <scratch>/dev.json` | 0 | equal to the one-process numbers |
| guards: killed worker, late NaN, dirty tree, normal, repeat | 1, 1, 2, 0, 2 | as described above |
| guards: two at once | 0, 0 | finding 2 |
| guards: Ctrl-C at 72 of 160 | -2 (SIGINT) | only `check_b.json` in the folder |
| guards: `rules.py` and `schema.py` edited | not captured | `hash still matches: True` |
| `pytest tests/test_harder_data.py --deselect <the sealed-seed worker test>` | 0 | `76 passed, 1 deselected in 31.23s` |
| `pytest tests/test_habits.py` | 0 | `25 passed in 12.57s` |
| `pytest tests/test_check_b.py tests/test_messy_oracle.py tests/test_splits.py` | 0 | `106 passed in 5.50s` |

My first guard script never ran, because the git guard blocked its `git checkout` of files in a scratch clone. I used a separate clone for each experiment instead and reverted nothing. An earlier Ctrl-C attempt was invalid because the shell had set the background job to ignore the signal. The table shows the repeat.

Before the run, save the flag composition and training counts (finding 1), confirm that the dev numbers are unchanged, and commit.

## Closing check

Read at `dd98c56`, with the run at `5789010`. All five findings are closed and none of the fixes puts the run in doubt. I found no false number in the write-up. `docs/FINDINGS.md` needs changes 1 to 3 below before it goes public, because without them an outsider can take the verdict on the rules too widely. Changes 4 to 6 are smaller.

### 1. The fixes

| finding | state | evidence |
|---|---|---|
| 1. What took the flags | closed | `flags`, `train_counts`, `test_counts` and `data_sha256` are saved. In the 40 main data sets, flags per group add up to the budget, and the flags on each type equal its recall exactly. |
| 2. Second run overwrites | closed | `os.link` fails if the file exists, and the temporary name holds the process id. |
| 3. No cause for a late failure | closed | File, line and function are printed, without the message. |
| 4. Files outside check B's hash | closed | `changed_since` compares `detectors/rules.py` and `schema.py` with check B's commit. `check_b.py` is unchanged and the hash in the result is the one I verified. |
| 5. Brackets unexplained | closed | "Each number: mean (95% interval)." stands above the table. |

- On dev seed 101, at s = 0.5 and s = 0, every field that existed before the fixes has exactly the same value after them.
- Neither `src` nor `tests` changed between `5789010` and `dd98c56`. The result file's SHA-256 matches the one in `evidence/harder_data/README.md`.
- The result has 160 data sets with 160 different fingerprints, a clean commit, and a run of 2 minutes 20 seconds. I recomputed the question 1 differences from the per-data-set numbers and they match. The null control has no miss.

### 2. The README section

It is the right text for this outcome: valid, one method in the bar, three types better than random and three not. The saved `readme` text is in `README.md` word for word. The other changed README lines are fine. I saw only the file names of rounds 3 to 5, so I did not verify the statement about who reviewed them.

### 3. Changes to docs/FINDINGS.md

The new numbers come from the per-data-set values in `results.json`, with the same t-interval. They were chosen after seeing the results and carry no verdict.

**Change 1. Wrong belief: "after any model, the rules are the best second step."** Source: "**Verdict:** the rules are the bar a later language-model reviewer has to beat." The section "The model trained on every type" shows the opposite order in all five rows and no sentence says so. Add after that section's table:

> The order changes here. When nothing was hidden from the model, letting it flag more added the most abuse in every row. In the main run it added 0.033 (0.026 to 0.040) more than the rules. So the verdict on question 1 is about abuse the model was not trained on.

**Change 2. Wrong belief: "the rules are strongest on every type."** Source: "No other method is in the bar, because the rules' lead over each one is wholly above 0." That holds for the six-type mean only. Add after the "Added recall by type, in the main run" table:

> The rules do not lead on every type. On template operator they added 0.149 (0.117 to 0.181) less than the sum of squared z-scores and 0.150 (0.114 to 0.185) less than IsolationForest. On promo abuse this run does not separate them from the sum of squared z-scores, and on review ring it does not separate them from more model flags.

**Change 3. Wrong belief: "the rules faced unseen abuse, as the model did."** Source: "The rules were written by someone who knew what was planted." It does not say that the rules aimed at the tested type stayed on. In "Read the verdicts with these", replace

> - The rules were written by someone who knew what was planted. Each habit was built so that it can
>   trip one of them. These two pull in opposite directions, and the test does not say by how much.

with

> - The rules were written by someone who knew what was planted. The rules aimed at the tested type stayed on, so only the model had that type hidden. Each habit was built so that it can trip one of the rules. The first two points favour the rules and the third works against them. The test does not say by how much.

**Change 4. Wrong belief: "review ring is the only type that the shared queue hid", and "the model cannot find scraping".** Source: "Review ring is different." Scraping also misses in the shared queue and beats random when only ordinary accounts compete. Replace that bullet with

> - Review ring and scraping are different. With only ordinary competitors the model caught 29% of review ring, against 11% in the shared queue. For scraping it was 17% against 10%. Random picks would catch about 11% in that shorter queue, and both types are above it: by 0.174 (0.126 to 0.223) and 0.051 (0.020 to 0.082). So for these two, other abuse took flags that would have found more of them.

**Change 5. Two things the result shows and the text does not say.** Add to "Read the verdicts with these":

> - Most second-step flags went to ordinary accounts. With a type hidden, 136 to 171 of the rules' 200 flags went to ordinary accounts with an odd habit, depending on the type.
> - Promo abuse only just counts as better than random. The low end of its interval is 0.004, and nothing corrects for testing six types.

**Change 6. Wrong belief: "every type became harder to spot with one measure."** Add after the PR-AUC table in "How far one measure goes on its own":

> Card testing did not get harder by this measure: 0.853 on standard data and 0.880 on messy data. The other five types did.

### 4. Checked, no change needed

- Account takeover: "it did worse than random picks" is supported (-0.053, interval -0.063 to -0.043). The comparison of 10% with 11% is worded without a claim, which is right. That interval includes no difference (-0.032 to 0.003).
- The rules' lead over squared z-scores is correctly called small and unsettled. They were ahead in 28 of 40 data sets.
- The five expectations, the check B summary and the null control text are true.
- `evidence/harder_data/README.md`: every statement holds.

### 5. Not checked

- Table rows, beyond the values quoted here, because the coordinator's script covers them.
- No eval seed was generated. The saved fingerprints were not compared with regenerated data.

| command | exit | result |
|---|---|---|
| `an.py` (recomputation from `results.json`) | 0 | values quoted above |
| `new.py` (dev seed 101, before and after the fixes) | 0 | `old fields unchanged [True, True]` |
| `pytest tests/test_harder_data.py --deselect <the sealed-seed worker test>`, in a scratch clone of `dd98c56` | 0 | `102 passed, 1 deselected in 53.23s` |

Make changes 1 to 3 in `docs/FINDINGS.md` before publishing. The run and the README section stand as they are.
