# Review: outlier baseline amendment draft (claude-opus-5-6, design)

Verdict: BLOCK

Do not approve the text as written. The statistics are sound, and every fix is a change to the text or a small code requirement. Findings 1 to 4 block, because each could put a wrong or misleading sentence in the README. Findings 5 to 10 are smaller.

## Context seen

- Target: `docs/AMENDMENT-DRAFT-outlier-baseline.md`, uncommitted, on `alkzoupas/story34-takeover-feature` (HEAD `5b2d1a3` at session start).
- Read: `README.md`, `docs/FINDINGS.md`, `second_stage.py`, `metrics.py`, `features.py`, `splits.py`, `rules.yaml`, the evidence README and the published `second_stage.json`. In `PREREGISTRATION.md` I read the original text, the first two amendments, and everything from 2026-11-03 (night) on. I read parts of `feature_model.py`, `run_eval.py`, `batch_check.py`, `report.py` and `generator/families.py`.
- Earlier review material: `reviews/round-2/REVIEW.md` lines 1 to 60 (its introduction and findings 1 and 2) and its list of headings and proposed order, plus two of the probes. The dispatch allowed the two findings and the probes. The headings came from a search I ran, so I saw slightly more than allowed.
- Injected at startup: recent commit subjects, a mechanical handoff from another session, and memory summaries. None gave a verdict on this draft.
- The author and I are both Claude models. This is not a cross-vendor review.
- Nothing was run on seed 9001 or any other eval seed. I did not join saved LLM scores with labels. Dev seeds 101 to 103 and made-up data only.

## Expected behaviour

The owner asked for better results and approved drafting an outlier comparison. From the coordinator's paraphrase, the plan should:

- compare the LLM with a fair free alternative
- be able to come out either way
- leave no choice open after the numbers are seen
- leave the README true and readable whatever happens

## Findings (most severe first)

### 1. BLOCKS (P1). The README sentences claim "a free outlier score", but the test uses one middling example of them

`docs/AMENDMENT-DRAFT-outlier-baseline.md:21`, `:52-57`.

I ran 11 label-free scores on dev seeds 101 to 103, with the fixed feature, `gb+sim` as stage 1 and k = 50. The list was set before looking. These are the draft's primary, the two strongest alternatives and the rules:

| second stage, added recall held out | takeover 101 / 102 / 103 (mean) | card testing 101 / 102 / 103 (mean) |
|---|---|---|
| draft's primary, mean of 5 forests | 0.395 / 0.486 / 0.632 (0.504) | 0.654 / 0.548 / 0.586 (0.596) |
| sum of squared z-scores | 0.558 / 0.714 / 0.763 (0.678) | 0.692 / 0.710 / 0.724 (0.709) |
| the same after a signed log | 0.488 / 0.657 / 0.737 (0.627) | 0.692 / 0.710 / 0.724 (0.709) |
| all rules on | 0.930 / 0.914 / 0.947 (0.930) | 0.692 / 0.710 / 0.724 (0.709) |

The sum of squared z-scores standardises the 34 columns, squares them and adds them up. It has no parameters and no random state. It beat the draft's primary in all six cells and equalled the full rule set on card testing on every seed.

The other scores, as means for takeover and card testing:

| score | takeover | card testing |
|---|---|---|
| largest absolute z | 0.563 | 0.619 |
| largest absolute z after log | 0.427 | 0.709 |
| Mahalanobis | 0.520 | 0.580 |
| Mahalanobis after log | 0.469 | 0.709 |
| 20th-neighbour distance | 0.654 | 0.416 |
| 20th-neighbour distance after log | 0.549 | 0.212 |
| local outlier factor | 0.052 | 0.011 |
| forest with `max_samples` = n (2 states) | 0.609 | 0.617 |

- **Failure:** card testing comes out above 0 against the forest, and the README says the LLM catches more than "a free outlier score". On dev data a simpler free score reaches 0.709 there, next to the LLM's 0.718 on seed 9001. The seeds differ, so this is a warning and not a result.
- **Invariant:** a published claim is no wider than what was tested.
- **Caveat:** I picked the best of 11 after seeing them, so 0.709 is somewhat optimistic. The forest was also promoted after a dev look (draft line 96). Four of the 11 reach 0.709 on card testing, so this is not one lucky score.
- **Fix:** declare the sum of squared z-scores as a second primary comparator, fitted on all accounts. Say "catches more" only for a type where the LLM beats both. Name the methods in every sentence. If only the forest stays, every sentence must say "an IsolationForest outlier score", and the limits must say that a simpler score did better on dev seeds.

### 2. BLOCKS (P2). Five of the nine outcomes cannot happen unless the refit changes who reaches stage 2, and the text does not say so

`docs/AMENDMENT-DRAFT-outlier-baseline.md:42-46`, `:107`.

"Below 0" needs at least 4 accounts that only the outlier score catches, with none that only the LLM catches. I computed this with the draft's own rule: 0 against 3 includes 0, and 0 against 4 is below 0, at both n = 42 and n = 39.

At the published stage 1 the LLM misses about 0.1 takeover survivors and 2 card testing survivors. So rows 5 to 9 of the table are out of reach for the two types. Line 107 gives the ceiling but never draws this conclusion.

- **Failure:** the README or a reader presents the result as a contest the outlier score could have won. On these counts the LLM can only win or be "not shown".
- **Invariant:** a test described as two-sided can come out on both sides.
- **Fix:** state it in the amendment, and add a sentence to the README for every outcome: "The LLM had already caught nearly every account of these two types that reached this step, so this test could show the LLM ahead or show no difference, but could hardly show it behind." Keep the nine rows, because the refit may change the survivors.

### 3. BLOCKS (P2). Rules 4 and 9 can force a sentence known to be false, and a stopped run has no sentence

`docs/AMENDMENT-DRAFT-outlier-baseline.md:84`, `:85`, `:89`.

- **Failure:** a bug found after the run, such as a flipped sign or misaligned ids, is "reported, not fixed and rerun". The outcome is "published whatever it is", so the table still selects S1 to S6 from wrong numbers. If rule 5 stops the run, or a crash after output bars a repeat under rule 3, no row applies and the wording is open.
- **Invariant:** the README ends up true for every path, including failures.
- **Fix:** add a tenth outcome, "no valid result". It applies if the run stops for good, or if a bug is shown to affect the primary scores, labels, ids, flags or intervals. Its sentence: "A planned comparison with an outlier score gave no valid result; see FINDINGS." Keep the bad numbers on record, and require a new amendment for any rerun.

### 4. BLOCKS (P2). The fixed README text is not clear to an outside reader, and it omits the most important disclosure

`docs/AMENDMENT-DRAFT-outlier-baseline.md:50-62`, with `README.md:63-95`.

- The opening phrase P uses "stage 1", "refitted" and "the fixed feature". The README never uses or explains any of them. "Held out" appears elsewhere in the README, but the results section says "never trained on that type".
- S2, S5 and S6 drop the budget of 50 flags. "Catches more" then reads as overall detection, which was not tested.
- Line 58 says the comparison was declared after dev-seed results were known. It omits that the LLM's own results on this same seed were known, which line 94 admits. The omitted fact matters more.
- Line 62 ties a permanent fact to a commit and a refit, which makes no sense. "Claude wrote the generator and the reviews" can also be read as the fake marketplace reviews.
- Only the old table gets a commit label (line 64). The bullets at `README.md:79-89` quote the old numbers and would sit beside a new table that may disagree with them. Line 149 leaves this open.

The sentences checked against each outcome:

| outcome (takeover, card testing) | true as worded? | clear to an outsider? |
|---|---|---|
| above, above (S1) | only for the forest tested (finding 1) | no: P |
| above, includes (S2, S3) | S2 as above; S3 true | no: P, no budget in S2 |
| includes, above (S2, S3) | the same | no: the same |
| includes, includes (S4) | true | no: P |
| below, below (S5) | true at 50 flags | no: P, no budget |
| below, includes (S6, S3) | true at 50 flags | no: P, no budget |
| includes, below (S6, S3) | true at 50 flags | no: P, no budget |
| above, below (S2, S6) | S2 only for the forest tested | no: P, no budget |
| below, above (S2, S6) | the same | no: the same |

**Fix:** put one plain introduction before the new table, then short sentences with no P. For example:

> After these results we fixed a bug in one input to the model and reran it (commit [COMMIT]). We then gave the same 50 extra flags to IsolationForest, a free method that scores how unusual an account is and uses no labels.

- S1: "With 50 extra flags each, the LLM caught more account takeover and more card testing than IsolationForest, on types the model never trained on."
- Every outcome: "This is one synthetic data set. The LLM's results on it were already known when we set the rule for this comparison."
- Correction: "Claude wrote the data generator and also acted as the reviewer, so the LLM may have had that knowledge too."
- Label the old bullets with the old commit, as the old table is.

### 5. Smaller. The code cannot run this plan yet, and the text does not list what must change

`src/triage_kit/eval/second_stage.py`. If these are built as the text says, none changes the outcome. The first three fail silently, so each needs a test.

| topic | what the code does | what the plan needs |
|---|---|---|
| cached data | `:193` reuses `data/<run>/events.jsonl` if it exists. That file exists in this checkout, dated 2026-11-11 | rule 6 needs an empty data path or a forced rebuild |
| missing scores | `:242` gives a missing account 0.5 | rule 5 needs a stop |
| LLM source | `:228-231` reads `results/` and silently skips a missing file | read `evidence/` and check its hash. The two v2 files match today (SHA-256 starts `8ab7bb26`) |
| the difference | `:159-167` only computes each scorer minus `random` | LLM minus outlier, per replicate |
| k = 100 | `two_stage` (`:70-83`) uses one k for both stages | the text wants 100 for stage 2 only, so say that stage 1 stays at 50 |
| overlap | `two_stage` returns totals, not flag weights | per-account weights |
| output | `:260` overwrites `second_stage.json`, which `batch_check.py:172` and the report read | a new file name |

No problem found in these:

- **Bootstrap seeds and scorer order:** draws happen before the scorer loop (`:136-142`), so adding or reordering scorers changes no interval. Seeds are fixed per cell (`:247`).
- **Clipping:** `_widened` (`:99-104`) does not clip, which suits a difference. `expanded_interval` in `metrics.py:139-150` clips to 0 and 1 and must not be used here.
- **Zero edge:** if the plain lower end is 0 and the difference is positive, widening moves it below 0, so it counts as "includes 0".
- **Ties:** handled fractionally for every scorer, in replicates too. The two-stage tie rule is a surrogate when stage 1 has a tie, as already disclosed.

### 6. Smaller. The power section is right on its table but optimistic on power

`docs/AMENDMENT-DRAFT-outlier-baseline.md:109-120`.

- The table and both widening factors reproduce exactly.
- "Found 80% of the time would need about 0.15 to 0.21, or 6 to 8 accounts" holds only for 0 or 1 outlier-only catches. For card testing I get 0.14, 0.215 and 0.255 (5.5, 8.4 and 9.9 accounts) for an expected 0, 1 and 2. For takeover I get 0.13, 0.20 and 0.235.
- "Close to a coin toss" is generous. With the LLM fixed at 28 of the 30 survivors, and the outlier score catching each survivor independently, the chance of "above 0" on card testing is:

| outlier score adds | 0.50 | 0.55 | 0.58 | 0.596 (forest, dev, fixed feature) | 0.65 | 0.709 (squared z, dev) |
|---|---|---|---|---|---|---|
| chance of "above 0" | 0.83 | 0.58 | 0.39 | 0.30 | 0.07 | 0.00 |

- Takeover is well powered: at least 0.95 for any outlier score up to 0.709.
- **Fix:** replace the 80% sentence and the coin-toss sentence with these figures.

### 7. Smaller. "Neither" in the overlap counts accounts that stage 1 already caught

`docs/AMENDMENT-DRAFT-outlier-baseline.md:72`. The sum of (1-a)(1-b) runs over all family accounts. An account stage 1 flagged has a = b = 0, so it lands in "neither". At the published card testing numbers, that adds the 9 accounts stage 1 caught to the ones nobody caught. **Fix:** report "caught by stage 1" separately, and weight "neither" by what stage 1 left.

### 8. Smaller. Where the secondary results go is still open

`docs/AMENDMENT-DRAFT-outlier-baseline.md:66-73`. The text says "also reported" but names no file. `README.md:97` sends readers to `docs/FINDINGS.md` for every interval and miss, and the draft never mentions that file. A secondary result that disagrees could end up only in a JSON file. **Fix:** name `docs/FINDINGS.md` and a new file in `evidence/`. Require the two primary differences with intervals there, and in the README next to the sentences.

### 9. Smaller. Row order for the forest is not fixed

`docs/AMENDMENT-DRAFT-outlier-baseline.md:21-23`. Each tree samples rows by position, so a different row order gives a different forest for the same `random_state`. Single forests ranged from 0.484 to 0.692 on card testing across the dev seeds. **Fix:** say "rows in dataset order for the primary, sorted account id for the secondary".

### 10. Smaller. The expected rise from the feature fix does not show on dev seeds

`docs/AMENDMENT-DRAFT-outlier-baseline.md:136` says the outlier score "should rise". With the fixed feature the primary averages 0.504 on takeover, against 0.49 quoted for the unfixed one. The dev check will show this. Update the expectation before approval, since these numbers now exist.

## Answers to the six questions

1. **Can the code carry it out?** Not yet. See finding 5. The statistics it already has are suitable.
2. **Is the pass rule sound?** Yes. When the two are truly equal, a 95% interval should be wrong about 2.5% of the time on each side.
   - On account counts alone, with 5% to 50% of accounts in disagreement, "above 0" came up 0.7% to 2.4% of the time at both sizes.
   - Through the repo's own `two_stage` and `_widened` with made-up scores, which also resamples benign accounts and stage 1, it came up 0.6% to 1.7% of the time and "below 0" 0.3% to 2.6% (six settings, 350 data sets each, 300 replicates).
   - With two types and two directions, the chance of at least one false call is up to about 9%. The draft discloses that there is no correction.
   - In that fuller simulation, a true gap of 0.11 at n = 39 was found 36% of the time, and a gap of 0.25 at n = 42 was found 90% of the time.
   - A 4 to 0 split passes the rule although an exact paired test gives p = 0.125. That does not raise the overall error rate, but a bare "catches more" would rest on 4 accounts. Print the counts beside the sentence.
3. **Is anything open after the results?** Yes: failed runs (finding 3), where secondary results go (8), what k = 100 means (5), row order (9) and how old bullets are labelled (4). The main outcome is otherwise fixed.
4. **README sentences?** See the table in finding 4.
5. **Is it fair?** Not fully, in both directions.
   - Against the outlier side: a weak representative (finding 1), and the LLM's score on this seed was known when the rule was set.
   - For the outlier side: features engineered by someone who knew the mechanisms, very clean benign accounts, and a method promoted after a dev look. The draft discloses all three.
6. **Riskiest decision:** letting one IsolationForest stand for "a free outlier score". Adding the sum of squared z-scores as a second declared comparator in the same run would settle it for this seed, with no LLM call. A second eval seed with new LLM scores would be needed to go beyond one data set.

## Not checked

- Anything on seed 9001 beyond the published figures, including how the refit changes who reaches stage 2. Finding 2 depends on that not changing much.
- Whether the sum of squared z-scores keeps its lead on other seeds. Three dev seeds, 26 to 43 accounts per type.
- The PR-AUC figures at draft line 17, the 40%, 41% and 45% firing rates and the ECOD figures. They match the round 2 text, but I did not recompute them.
- The test suite, and `tests/test_takeover_feature.py`, which another worker was editing.
- The simulations treat accounts as independent, which fits these two types (one account per unit) but not the group families.
- The scripts were scratch files outside the repo and are not kept with this review.

## Closing check

Verdict: APPROVABLE

All ten findings are closed. Two small wording fixes remain, with exact text below. Make both before the text is appended. Neither changes the comparison, the pass rule or the code list.

I read the whole rewritten draft (159 lines), `tests/test_demo.py`, `src/triage_kit/demo.py`, the parts of `run_eval.py` they call, and the coordinator's `checks/verify_squared_z.py`. I ran no detector, no demo test and nothing on an eval seed, and opened no demo output. Line numbers refer to `docs/AMENDMENT-DRAFT-outlier-baseline.md` unless another file is named.

### The ten findings

| finding | status | where |
|---|---|---|
| 1. One forest stood for "a free outlier score" | closed | `:20-23` two primary scores, `:29-30` the LLM must beat both, `:59-61` methods named |
| 2. Unreachable outcomes not stated | closed | `:47`, and in the README at `:63-65` (see fix 1) |
| 3. Forced false sentence, or none | closed | `:45` tenth outcome, `:71` its sentence |
| 4. README text unclear, disclosure missing | closed | `:53` introduction, `:59-61` budget stated, `:69` LLM results already known, `:73` correction, `README.md:79-81` label on old table and bullets |
| 5. Code gaps not listed | closed | `:86-96`. Both SHA-256 values match the files in `evidence/` |
| 6. Power figures | closed | `:123-131` |
| 7. "Neither" included stage 1 catches | closed | `:82` |
| 8. No home for secondary results | closed | `:84` |
| 9. Row order | closed | `:22`. The secondary fit is gone |
| 10. Stale expectation | closed | `:111-117`, `:144-147` |

### Small fixes to make

**Fix 1. The "fewer than 4" sentence can be false in an edge case** (`:63-65`). The trigger is a count of missed accounts, but the sentence claims a share: "nearly every account". If the refit left only 6 accounts for the second step and the LLM missed 3, the sentence would print and be false. It would also say the test "could show the LLM ahead", which needs at least 4 accounts to have reached that step. At the published counts (0.1 of 37 and 2 of 30) it is true. This wording is true whenever the trigger holds. Replace lines 63 to 65 with:

```text
The next sentence follows for a type where the LLM missed fewer than 4 of the accounts that reached the second step. Missed means the sum of r(1-p) over the type's accounts, as defined under the overlap. It is left out if an outlier score is ahead for that type. It is printed once per type.

> For [type], the LLM missed fewer than 4 of the accounts that reached this step. So this test could hardly have shown an outlier score ahead.
```

**Fix 2. The demo test bullet is true but incomplete** (`:16`). The test runs `triage_kit.demo` in a temporary folder (`tests/test_demo.py:26-28`), and the demo runs `run_eval` on seed 9001 and the replication seeds (`src/triage_kit/demo.py:43-58`). `evaluate` trains and scores every detector on every split, not only stage 1 and the rules. It also scores the oracle and saves precision and recall at 50 flags. The bullet is right that no second stage and no outlier score is computed: the demo calls neither. Replace the whole bullet with:

```text
- Seed 9001 has already been scored with the fixed feature, without anyone reading the result. The test suite runs `make demo` in a temporary folder. That trains and scores every detector in the kit on the eval seeds, including stage 1, the rules and the oracle, and writes their metrics, including recall at 50 flags, to that folder. It ran at least three times after the fix. It computes no second stage and no outlier score. Its logs show only that the test passed, and nobody opened its output.
```

I could not verify "at least three times", "without anyone reading the result" or "nobody opened its output" from the code. Those rest on the coordinator's word.

### Points checked, no defect found

- **One interval above 0 and the other below:** the "outlier score ahead" rule wins (`:29`), so sentence O names only the score that beat the LLM. That is true. The LLM's lead over the other score still appears in the README, because every difference is printed (`:67`).
- **Coverage:** the three results are exhaustive and exclusive, and the nine rows cover every pair. The tenth outcome covers a run that stops.
- **Sentence N:** true when the LLM beats one score and not the other, and when a score has the higher point estimate without a clear interval.
- **Overlap formulas:** the five parts add up to 1 per account, and "LLM only" minus "score only" equals a - b. So the counts in the README agree with the printed difference. Checked by algebra and on random shares.
- **README introduction:** true for all nine outcomes. It is not used for the tenth.
- **Rules 4 to 6 with the tenth outcome:** no path leaves a choice. A bug that touches the primary numbers leads to the tenth outcome, and any other bug is reported.
- **Dev numbers:** the takeover and card testing values match my first pass. The means 0.679 and 0.931 are right. My 0.678 and 0.930 were averages of rounded values. I did not recompute the scraping row.
- **Can it run as written:** yes, once the seven code items at `:90-96` exist. Data order is the same whether accounts come from memory or from disk (`src/triage_kit/schema.py:146-187`), so the forest should reproduce its dev values with the same package versions.
