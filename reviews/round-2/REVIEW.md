# Round 2: design and code review

The kit's evaluation machinery is sound, but one feature is broken and the headline comparison is
missing its most obvious baseline. Reviewed on 2026-12-22 at `889d349` by Claude Opus 5.6.
Nothing in the code, results or published docs was changed.

## How this was checked

- I read all of the source except parts of `report.py` and `batch_check.py`, plus the main docs and
  the tests that matter for these findings.
- `pytest`: `161 passed in 213.69s (0:03:33)`, exit 0. Lint, format and mypy: exit 0.
- New measurements use dev seeds 101, 102 and 103 only, at s = 0.5 with 5,000 accounts. Scripts are in
  `probes/`. No eval seed was rerun and no LLM was called.
- Figures for seeds 9001 to 9003 are read from the saved `metrics.json` files.
- Dev-seed and eval-seed figures come from different data, so they are not a head-to-head comparison.

## Findings that affect the results

### 1. The takeover feature never fires on a takeover (bug)

`new_device_then_account_change` marks a device as known on any event, including a failed login
(`src/triage_kit/detectors/features.py:94`). In the takeover mechanism, the attacker's failed logins
come first and use the same device. By the time the attacker gets in, the device counts as known.

| dev seeds 101 / 102 / 103 | now | if failed logins don't count |
|---|---|---|
| takeover accounts where the feature fires | 0% / 0% / 0% | 40% / 41% / 45% |
| benign accounts where it fires | 0.6% / 0.4% / 0.3% | unchanged |
| takeover PR-AUC, all rules on (mean) | 0.839 | 0.898 |
| takeover accounts rules add after stage 1 (mean) | 92.3% | 93.1% |

The oracle has the same bug (`src/triage_kit/eval/oracle.py:44`). It scores 0.930, 0.935 and 0.960 on
takeover, and 0.950, 0.963 and 0.981 with the fix. No test covers this feature.

The fix is one line in each file plus a regression test. On dev seeds it barely moves the second-stage
number, so the README's 79% for rules may not move much either. That has not been measured.

### 2. The LLM is never compared with a free outlier score

The README says the LLM catches unseen abuse "without that knowledge" of what was planted. An
unsupervised outlier score also has no such knowledge, and the kit has no such baseline.

I added one as a second stage: IsolationForest on the existing 34 features, with no labels. These are the
shares of unseen abuse it adds with 50 flags after `gb+sim` takes its top 50:

| abuse type | IsolationForest, dev seeds (range over 3 seeds x 5 random states) | all rules on, dev seeds | LLM, README seed 9001 |
|---|---|---|---|
| account takeover | 49% (37 to 63) | 92% | 88% |
| card testing | 58% (45 to 66) | 68% | 72% |
| scraping | 58% (37 to 68) | 83% | 23% (stage 1 already had 73%) |

- It adds almost nothing on review ring, promo abuse and template operator (0 to 1%).
- In one mixed queue with 200 flags per stage, it nearly matches the rules: takeover 91% against 92%,
  scraping 78% against 82%, card testing 70% against 71%.
- I had picked a different outlier score (ECOD) as primary before looking. It was weak: 22%, 4% and 7%.
  IsolationForest was the declared secondary, so treat it as a lead to confirm.

The LLM scores for seed 9001 are already in `evidence/`. A same-seed comparison therefore needs a
dated amendment and a few minutes of compute, with no LLM calls.

### 3. "Held out" does not hide the review ring's mechanism

Review ring and template operator both post reviews without a purchase. The folds
(`src/triage_kit/eval/splits.py:32`) never hide both at once, so one teaches the model the other.

| held-out PR-AUC, `gb+sim`, dev mean | current folds | both hidden |
|---|---|---|
| review ring | 0.654 | 0.044 |
| template operator | 0.906 | 0.651 |

With both hidden, review ring becomes a blind spot. Stage 1 catches 13% of it, rules add 40% and
IsolationForest adds 3%. It is the best place to test whether an LLM adds something cheap methods can't.

### 4. The README's scraping row is unusual for its seed

The README says the model catches 73% of unseen scraping. The saved replication runs say 27% (seed 9002)
and 4% (seed 9003). Dev seeds give 13%, 11% and 5%. Scraping is usually a third blind spot, so "the two
types the model misses" describes seed 9001 only. The README should show the range across seeds.

### 5. One queue per abuse type hides the competition for review slots

Each cell ranks one abuse type against benign accounts. In a real queue the types compete. With every
test account in one queue and k = 50, known abuse fills stage 1's flags. It catches 0% of unseen
takeover, card testing, scraping and review ring on all three dev seeds. Rules then add 30% of takeover
instead of 92%. The README names this limit but gives no figure for it.

### 6. Benign accounts are too clean

- No benign account on any dev seed has more than 3 failed logins in an hour, 2 declined payments in an
  hour or 18 views in ten minutes.
- One feature alone separates takeover at PR-AUC 1.000 and scraping at 0.93 to 0.97.
- The generator has no forgotten passwords, travellers, shared devices, power browsers or expired cards.

Every detector looks strong when any large value means abuse. An opt-in generator mode with these
ordinary-but-odd accounts would test the LLM's judgement, which is the claim that matters.

## Findings in the code

| # | Finding | Where | Effect |
|---|---|---|---|
| 7 | The API pass always uses prompt v1, which names the abuse types. The second-stage script reads only subagent bundles. | `llm_pass.py`, `second_stage.py:172` | The README's next step (an API pass) can't reproduce the headline table. |
| 8 | The API pass runs one call at a time and writes scores only at the end. | `llm_pass.py:108` | A crash near account 1,900 loses every paid score. |
| 9 | A missing or refused reply scores 0.5, above most benign accounts. A `NaN` score becomes 0.0, `85` becomes 1.0. | `reviewer.py:34` | Failures can take review slots. I checked all 3,844 saved replies: 1 missing, none malformed, so published numbers are unaffected. |
| 10 | Bring-your-own input accepts millisecond timestamps, events before signup and `NaN` amounts. It rejects a normal Excel UTF-8 CSV as "missing column(s) account_id". | `byo.py` | Wrong scores with no warning, and a confusing error on a common export. |
| 11 | Gradient boosting's "most influential" features are the largest z-scores. The model is not consulted. | `feature_model.py:104` | The rationale can point a reviewer at the wrong thing. |
| 12 | Bring-your-own uses similarity v1, which missed its target, not v3, which was confirmed. v3 also ignores anything shared by more than 2 accounts when there are fewer than 1,500. | `byo.py:140`, `similarity_v3.py:46` | Small marketplaces, the stated audience, get the weakest version. |
| 13 | Cached data is reused if the file exists, with no check of the generator version. | `second_stage.py:193`, `subagent_pass.py:56`, `llm_pass.py:68` | A generator change can silently score old data. |
| 14 | Dependencies are unpinned and `metrics.json` records no versions. | `pyproject.toml` | "Byte-identical" results hold only within one environment. |

Stale or missing docs:

- The report (`report.py`, `_second_stage`) and the `second_stage.py` docstring still say batch
  independence "was not tested". Story 23 tested it.
- `README.md:135` says the paired comparison has not been applied to the published results.
  `docs/PAIRED-ANALYSIS-RESULTS.md` applies it to saved seed 9001 scores.
- That document's ROC-AUC interval is just above zero (0.0003 to 0.054). With the kit's own widening for
  10 groups it would be -0.005 to 0.061. The protocol disclosed that no widening was used.
- The last commit says `CLAUDE.md` reads `AGENTS.md`. Neither file exists in this repo.
- Local `main` is 11 commits ahead of `origin/main`.

## What I tried that helped less

- A feature counting rare review targets shared with another account raised in-family review ring PR-AUC
  from 0.795 to 0.850, on all three seeds. Other types moved by less than 0.02. Worth adding later.
- Splitting stage 1's 50 flags between `gb+sim` and IsolationForest raised unseen takeover from 4% to 33%
  and card testing from 18% to 43%. It cost up to 16 points elsewhere (in-family promo abuse).
  A second stage is the better design.

## Proposed order

1. Fix the device bug in the feature and the oracle, with a regression test (finding 1). It changes
   published numbers, so it needs a dated amendment, and the old numbers stay on record.
2. Add IsolationForest as a second-stage baseline and compare it with the saved LLM scores on seed 9001
   (finding 2). Declare the settings and the pass bar before running.
3. Correct the README scraping row and the stale text (finding 4 and the docs list).
4. Add folds that hide shared mechanisms, a mixed queue and harder benign accounts (findings 3, 5, 6).
5. Fix the API pass before spending on it (findings 7 to 9). Then run a second eval seed on the harder data.
6. Fix the bring-your-own checks and give it the outlier score, which needs no labels (findings 10 to 12).

Steps 1 and 2 come first because they decide what the headline can claim. The eval seeds should be rerun
once, after steps 1 to 4 are agreed. Any new LLM pass needs a one-batch pilot and a token estimate first.
