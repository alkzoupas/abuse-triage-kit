# Approved draft (2026-12-22): outlier scores as a second stage

The owner approved this draft on 2026-12-22, and the text between the markers was appended to `PREREGISTRATION.md` that day with the date filled in. `PREREGISTRATION.md` is the version that counts. This file stays as the record of what was approved.

<!-- BEGIN TEXT TO APPEND TO PREREGISTRATION.md -->

### 2026-12-22: takeover feature fix, and two outlier scores as second stages (exploratory, further use of seed 9001)

Proposed in the round 2 review, approved by the owner on [DATE, to be filled at approval]. The README says the LLM reviewer catches unseen account takeover and card testing without knowing what was planted. An outlier score uses no labels and costs nothing per account. No declared comparison exists. Declared before the code for the seed 9001 run exists. No second stage has run on seed 9001 with the fixed feature, and no outlier score has been computed there. Dev-seed scripts for both scores exist in `reviews/`.

#### Part A: the takeover feature fix

- From commit `2be9ee4` on, a failed login does not make a device known, in the feature `new_device_then_account_change` and in the oracle.
- Published numbers stay as they are and belong to commit `889d349` and earlier. The report is not rebuilt under this amendment.
- On dev seeds 101, 102, 103 the feature fired on 0% of takeover accounts before the fix and on 40%, 41% and 45% after it.
- Seed 9001 has already been scored with the fixed feature, without anyone reading the result. The test suite runs `make demo` in a temporary folder. That trains and scores every detector in the kit on the eval seeds, including stage 1, the rules and the oracle. It writes their metrics, including recall at 50 flags, to that folder. It ran at least three times after the fix. It computes no second stage and no outlier score. Its logs show only that the test passed, and nobody opened its output.

#### Part B: the comparison

**Two primary scores.** Both are fitted on every account in the dataset, with no labels. Both use the 34 `FEATURE_NAMES` columns with the fixed feature, and no similarity columns. Higher means more unusual.

- IsolationForest: scikit-learn `IsolationForest`, `n_estimators=200`, every other setting at its default, rows in dataset order. The score is the negative of `score_samples`, averaged over `random_state` 0 to 4.
- Sum of squared z-scores: standardise each column by its mean and population standard deviation over all accounts, square, and add up. A column with zero spread counts as 0. It has no parameters and no random state.

**Everything else is as in the 2026-11-09 amendment:** seed 9001, s = 0.5, 5,000 accounts, the same cells and the same fractional tie rule. Stage 1 is `gb+sim` refitted with the fixed feature and takes k = 50. Each second stage then takes 50. Intervals use the same stratified cluster bootstrap with 1,000 replicates, shared across second stages, and the same few-cluster widening, not clipped. LLM scores are the saved `llm:v2` scores. No LLM call is made.

**Primary comparison.** For account takeover and card testing only, held out: added recall of `llm:v2` minus added recall of each score, with a 95% interval from paired replicates. The test compares second stages for the same 50 flags, not what the LLM adds on top of an outlier score. Each type gets one result:

- Outlier score ahead: at least one widened interval is wholly below 0. This takes precedence.
- LLM ahead: both widened intervals are wholly above 0.
- Not shown: anything else. It does not mean equal.

| account takeover | card testing | outcome | sentences (takeover, card testing) |
|---|---|---|---|
| LLM ahead | LLM ahead | LLM catches more than both outlier scores | A, A |
| LLM ahead | not shown | For one type only | A, N |
| not shown | LLM ahead | For one type only | N, A |
| not shown | not shown | Not shown | N, N |
| outlier score ahead | outlier score ahead | Outlier score catches more than the LLM | O, O |
| outlier score ahead | not shown | Outlier score catches more, one type only | O, N |
| not shown | outlier score ahead | Outlier score catches more, one type only | N, O |
| LLM ahead | outlier score ahead | Split | A, O |
| outlier score ahead | LLM ahead | Split | O, A |

**Tenth outcome: no valid result.** It replaces the nine if the run stops and an unchanged repeat is barred or cannot finish. It also applies if a bug is shown to affect the primary scores, labels, ids, flags or intervals, even after publication. The bad numbers stay on record. Any rerun needs a new amendment.

**What a two-sided result can show here.** At the published stage 1 the LLM misses about 0.1 takeover and 2 card testing accounts among those that reach stage 2. "Below 0" needs at least 4 accounts that only the outlier score catches, with none that only the LLM catches. So an outlier win is out of reach unless the refit changes who survives stage 1.

#### What the README will say

`[COMMIT]` is the commit of the eval run. The table and bullets now in "Results in brief" keep their note that they come from commit 889d349 or earlier. Below them comes this introduction:

> After these results we fixed a bug in one input to the model and reran the model (commit [COMMIT]). The model flags 50 accounts first. In a second step, 50 extra flags go to accounts it had not flagged. We compared the LLM there with two free methods that score how unusual an account is and use no labels. Each got the same 50 extra flags. One is IsolationForest. The other, a sum of squared z-scores, adds up how far an account sits from the average on each measure. Every new number here is for a type of abuse the model never trained on.

The new table follows, labelled "Commit [COMMIT]". It has one row for each of the six types. Its columns are abuse type, the model's top 50, and what the next 50 add from the LLM, IsolationForest, the sum of squared z-scores and the rules.

Then one sentence for each of the two types, by the table above:

- A: "With 50 extra flags each, the LLM caught more [type] than IsolationForest and than the sum of squared z-scores."
- N: "With 50 extra flags each, this comparison did not show that the LLM caught more [type] than both IsolationForest and the sum of squared z-scores. That does not mean the methods are equal."
- O: "With 50 extra flags each, [method] caught more [type] than the LLM." `[method]` names each score whose interval is below 0: "IsolationForest", "the sum of squared z-scores", or "IsolationForest and the sum of squared z-scores each".

The next sentence follows for a type where the LLM missed fewer than 4 of the accounts that reached the second step. Missed means the sum of r(1-p) over the type's accounts, as defined under the overlap. It is left out if an outlier score is ahead for that type. It is printed once per type.

> For [type], the LLM missed fewer than 4 of the accounts that reached this step. So this test could hardly have shown an outlier score ahead.

Beside the sentences, the README prints each difference with its interval. It also prints how many accounts only the LLM caught and how many only the score caught.

Every outcome, the tenth included, carries: "This is one synthetic data set. The LLM's results on it were already known when we set the rule for this comparison."

For the tenth outcome there is no introduction, table or type sentence. The README says: "A planned comparison between the LLM and two free methods that score how unusual an account is gave no valid result. See docs/FINDINGS.md."

Whatever the outcome, "The LLM gets there without that knowledge." is replaced by: "Claude wrote the data generator and also acted as the reviewer, so the LLM may have had that knowledge too."

#### Also reported, not part of the criterion

- the other four types and the in-family cells
- the five single forests
- both outlier scores against `rules:all`
- every second stage with 100 flags, while stage 1 stays at 50
- old against new stage 1 recall and every second stage, including `llm:v2`. Old values come from `evidence/seed9001_s0.50_n5000/second_stage.json`.
- the overlap between the LLM and each score. Stage 1 takes a share t of an account and leaves r = 1 - t. The second stages take a (LLM) and b (score). Let p = a/r and q = b/r. Sum over a type's accounts: caught by stage 1 (t), both (rpq), LLM only (rp(1-q)), score only (r(1-p)q) and neither (r(1-p)(1-q)). Where r = 0, only t counts.

All results go to `docs/FINDINGS.md` and to a new file, `evidence/seed9001_s0.50_n5000/outlier_second_stage.json`. The primary differences with intervals appear in both the README and FINDINGS.

#### Code required before the run

Each of the first three fails silently today, so each gets a test.

1. Build the data fresh. Today an existing `events.jsonl` is reused. Test: a stale file at the data path is not used.
2. Stop if a test account has no saved `llm:v2` score. Today it gets 0.5. Test: with one score removed, the run stops.
3. Read the LLM scores from `evidence/` and check their SHA-256. Today they come from `results/`, and a missing file is skipped. Test: a missing or changed file stops the run. v2 is `8ab7bb2603128f31d5baf42d963b7f120df08776d4067b99a6d705c95ace2e8a`, v1 is `a8c67358ba30ac20fa9052b68c363aacb3d17543a29e0514c8c1272320c06978`.
4. Add both outlier scores as second stages, and compute LLM minus score in each replicate.
5. Allow 100 flags for stage 2 while stage 1 stays at 50.
6. Return per-account flag shares for the counts and overlap.
7. Write the new file and leave `second_stage.json` as it is.

#### Rules fixed now

1. Only the two primary scores at k = 50 decide the outcome and its sentences.
2. Bootstrap seeds are the ones `second_stage.py` already uses for each cell.
3. The run is made once, from a clean tree, after code and tests are committed. It records the commit and package versions, including `scikit-learn`.
4. A crashed run may be repeated unchanged only if no seed 9001 number was written, printed or logged. A repeat is disclosed.
5. No setting changes after the numbers are seen. A bug found then is reported, not fixed and rerun.
6. The outcome is published whatever it is.

#### What is already known

This is a post-hoc test with a declared rule. The LLM's seed 9001 results are known: added recall 0.879 for takeover and 0.718 for card testing.

The numbers below are the dev check: added recall held out, fixed feature, seeds 101 / 102 / 103 (mean). There is no separate dev run. The final code must reproduce them to three decimals before the eval run. If it does not, the eval run does not start until the cause is written down.

| type | IsolationForest | sum of squared z-scores | all rules |
|---|---|---|---|
| takeover | 0.395 / 0.486 / 0.632 (0.504) | 0.558 / 0.714 / 0.763 (0.679) | 0.930 / 0.914 / 0.947 (0.931) |
| card testing | 0.654 / 0.548 / 0.586 (0.596) | 0.692 / 0.710 / 0.724 (0.709) | 0.692 / 0.710 / 0.724 (0.709) |
| scraping | 0.565 / 0.579 / 0.591 (0.578) | 0.783 / 0.789 / 0.773 (0.782) | 0.826 / 0.789 / 0.864 (0.826) |

The sum of squared z-scores was the best of 11 label-free scores the reviewer tried on these seeds, so its dev values are somewhat optimistic. IsolationForest was also chosen after a dev look, when a parameter-free tail score (ECOD) did badly.

#### Power

These figures use the published stage 1. For card testing, hold the LLM at 28 of the 30 accounts that reach stage 2, and let an outlier score catch each one independently. The chance that the LLM's interval is above 0 is then:

| outlier score adds | 0.50 | 0.55 | 0.58 | 0.596 (forest, dev) | 0.65 | 0.709 (squared z, dev) |
|---|---|---|---|---|---|---|
| chance of "above 0" | 0.83 | 0.58 | 0.39 | 0.30 | 0.07 | 0.00 |

So if the sum of squared z-scores lands near its dev value, card testing will almost certainly be "not shown". Takeover is well powered: the chance is at least 0.95 for any outlier score up to 0.709.

A difference found 80% of the time would be about 0.14, 0.215 or 0.255 for card testing, and 0.13, 0.20 or 0.235 for takeover, for an expected 0, 1 or 2 accounts that only the outlier score catches.

#### Limits

- Both scores are fitted on a population that includes the test accounts, without labels, as the similarity features are.
- The 34 columns were engineered by someone who knew the mechanisms, and the takeover fix came from reading one against the code.
- The generator's benign accounts almost never show extreme values, which favours any outlier score. A win or a loss says little about real traffic.
- There is no multiplicity correction for two types, two scores and two directions.
- The 2026-11-12 batch check chose its accounts with the old stage 1.
- All limits of the 2026-11-09 amendment still apply: batched reviewer, one seed, per-family queues.

#### Expectations for the primary comparison

Expected outcome: **for one type only**, account takeover.

- Takeover: LLM ahead. The LLM catches nearly every account that reaches stage 2. The sum of squared z-scores averaged 0.679 on dev, about 8 accounts short of the LLM on this seed's counts. Its best dev value, 0.763, is close to the smallest gap the interval resolves. The dev and seed 9001 figures come from different data.
- Card testing: not shown. The sum of squared z-scores averaged 0.709 on dev against the LLM's 0.718, a gap of under one account.

```prereg-amendment
outlier_second_stage: {seed: 9001, s: 0.5, k: 50, stage1: gb+sim, primary_scores: [isolation_forest_mean, sum_squared_z], n_estimators: 200, random_states: [0, 1, 2, 3, 4], fit: all_accounts, families: [ato, card_testing]}
```

<!-- END TEXT TO APPEND TO PREREGISTRATION.md -->

## Notes for the owner (do not append)

- Open: your approval, `[DATE]` at approval and `[COMMIT]` at the eval run.
- Card testing will most likely read "not shown". A firmer answer needs a second eval seed and new LLM scores.
- No comparison was run on seed 9001 for this draft. Dev and power figures come from the round 3 review and the coordinator's check.
