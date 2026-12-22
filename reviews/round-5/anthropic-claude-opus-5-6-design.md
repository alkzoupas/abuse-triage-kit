# Review: harder-data amendment (claude-opus-5-6, design)

Verdict: BLOCK

As written, the plan stops at its own check 1. The power-browser habit brings the scraping oracle down to about 0.34 PR-AUC, and check 1 needs 0.90. The fix is small. Four more findings can lead to a misleading answer, and each has a fix in one or two sentences. The basic design (odd ordinary accounts, folds without relatives, one queue) is sound, and the relatives table holds up.

## Context seen

- Candidate: `docs/AMENDMENT-DRAFT-harder-data.md` at `bdba1a5`. This is a single-pass review with no reconciliation.
- Read: the target, `PREREGISTRATION.md`, `README.md`, the generator, and the eval and detector files named in the brief. Also findings 3 to 6 of `reviews/round-2/REVIEW.md` and `probes/folds_link_budget_mixed.py`.
- Seen early, without looking for it: the last five commit subjects and short project memories, injected at session start. They held no verdict on this draft. A listing also showed the file names under `reviews/`. I did not open the other rounds or `PROGRESS.md`.
- I am the same model family as the author. I leaned on computation for that reason.
- What ran: standard data on dev seeds 101 to 103, single habit quantities drawn from the draft's distributions, and made-up scores. For checks 1 and 2, I added a drawn habit count to one standard column or one oracle score and ranked by it. No messy dataset was built and no detector scored one. No forbidden seed was used.
- `triage_kit.__file__` pointed into this worktree. Scripts are in the session scratchpad and are not kept.

## Expected behaviour

From the owner's request and the coordinator's paraphrase:

1. A large value alone should no longer mean abuse.
2. A held-out type should have no close relative in training.
3. Abuse types should compete for the same flags.
4. Every choice should be fixed before the numbers exist.
5. Each README sentence should be true for the outcome that triggers it.
6. The plan should be able to finish, and its answer should not follow from how the data was built.

## Findings (most severe first)

1. **BLOCKS. Check 1 fails for scraping, and the one allowed revision cannot repair it without removing the habit.** `docs/AMENDMENT-DRAFT-harder-data.md:42`, `:31`, `:56`; `src/triage_kit/eval/oracle.py:73-75`.
   - Failure: the scraping oracle is only the largest number of views in 10 minutes. A power browser reaches a median of 187, which is in the scraper's range. With 2% browsers added to the benign accounts at s = 1, the oracle's PR-AUC is 0.35, 0.34 and 0.33 on seeds 101, 102 and 103. On standard data it is 1.000.
   - Result: no detector runs, and the README says the data "failed its own checks". The evidence is still there. Only the oracle is too simple.
   - Variants: cutting the browser share does not save it. At 0.5% the oracle reaches 0.64 to 0.66, at 0.2% 0.78 to 0.85, and at 0.1% 0.88 to 0.90. Takeover and card testing stay at 1.000. Promo abuse averages 0.93 to 0.96 and falls below 0.90 in about 2% of draws on seed 102. Ring and template were not computed with habits.
   - Invariant: the check must measure whether evidence exists, using what the mechanism leaves behind.
   - Fix, exact rule: "In messy mode the scraping oracle is the longest run of consecutive views whose listing ids each follow the previous one by 1, modulo the catalog size. The other five oracles are unchanged." On standard s = 1 data this scores 1.000 on all three seeds, and the longest benign run is 1 step. Power browsers draw popular listings at random, so they should score the same. Add `oracle.py` to the code list.

2. **BLOCKS. The habits are aimed at the hand-written rules, so question 1 is tilted against the rules.** `docs/AMENDMENT-DRAFT-harder-data.md:45-54`, `:105`, `:137-138`.
   - Failure: check 4 requires every habit to trip a rule in `rules.yaml`. Nothing comparable is required for the outlier scores. By arithmetic, habits make about 16% of ordinary accounts fire a rule. On standard data 3.7% to 4.2% do. That is roughly 325 ordinary accounts among about 1,740 in the test, competing for 200 second-stage flags. If IsolationForest then leads, the README says it "added the most unseen abuse" without saying that the test was built around the rules' thresholds.
   - Invariant: a comparison should not be decided by which method the obstacles were designed for.
   - Fix: keep the habits and disclose the tilt. Add to the fixed README introduction: "We chose these habits so that each one trips one of our hand-written rules, so this data is harder on the rules than on the other methods." Add the same sentence to Limits.

3. **BLOCKS. The intervals hold the trained models fixed, but the models are unstable.** `docs/AMENDMENT-DRAFT-harder-data.md:103`, `:107-111`.
   - Failure: the bootstrap resamples test accounts inside each seed. It ignores differences between seeds and between training draws. The README already shows scraping at 73%, 27% and 4% on three seeds.
   - Evidence: I built the relative-free ring model on standard dev data. Its shared-queue recall was 0.00, 0.04 and 0.40 on the three seeds. Refitting on six resampled training sets for seed 102 gave 0, 0, 0, 0, 0.64 and 0.79.
   - Simulation: take a type whose true mean recall is exactly 0.25, with card testing's counts. With no spread between seeds, the plan gives a firm verdict 5% of the time. With a logit spread of 1.0 it gives one 44% of the time (24% blind spot, 20% caught).
   - Fix, exact rule: "Blind spot and caught also require that the type's recall is on the same side of 0.25 on each of the three seeds. Otherwise the type is unclear." This makes "unclear" more common; I did not simulate by how much. Add to the README: "The intervals do not cover retraining the model."

4. **BLOCKS. Two fixed README sentences can be false or unclear.** `docs/AMENDMENT-DRAFT-harder-data.md:139`, `:144`, `:105`.
   - "None of the free methods was shown to add more than picking accounts at random" is triggered by testing the leader only. A method with a lower mean and a narrower interval could still beat random.
   - "It caught more than 1 in 4 of" has no subject when there is no blind-spot sentence. It then follows "Any later language-model reviewer has to beat it", so "it" reads as the winning method.
   - Fix for the first: "If no method's interval against random is wholly above 0, the answer is that no method beat random." If the leader fails this test and another method passes, the bar stays as defined and the "Several" sentence is used.
   - Fix for the second: "In the shared queue the model caught more than 1 in 4 of: [types]."

5. **BLOCKS the later use of the answer. One seed is too small for the LLM to clear the bar.** `docs/AMENDMENT-DRAFT-harder-data.md:105`, `:91`.
   - Failure: the draft fixes that a later LLM "must beat every method in the bar on seed 9101". I simulated three equally good free methods and an LLM that is truly better on the six-type mean. On one seed the LLM beats all three 2% of the time for a lead of 0.05, 25% for 0.10 and 80% for 0.15. On three seeds it is 24%, 96% and 100%.
   - A useful LLM would therefore usually be reported as not beating the free methods.
   - Fix: delete "on seed 9101" from question 1 and `llm_seed: 9101` from the block. Write: "The later amendment sets the seeds and must show its power first." Keep the disclosure that the free results are then known.

6. **Smaller. Question 2 will probably say "blind spot" for most types, and near-random recall is not explained to the reader.** `docs/AMENDMENT-DRAFT-harder-data.md:107-113`, `:143`, `:189`.
   - On standard dev data with the draft's folds and K = 200, pooled stage-1 recall is: takeover 0.09, scraping 0.09, ring 0.11, promo 0.12, card testing 0.17, template 0.21. Random gives about 0.10. Messy data is unlikely to raise these.
   - Crowding is part of it. Known abuse and relatives take about 50% to 80% of the 200 flags, except in template's queue, where they take about a third. For card testing on seed 101, recall is 0.19 in the shared queue and 0.58 with the same model and only benign competitors.
   - Fix: add to the README: "Picking 200 accounts at random would catch about 1 in 10. A low figure can also mean that other abuse took the flags." Publish the same-model, benign-only recall beside it. Record these dev figures under "What is already known", and replace "No prediction for the other types".

7. **Smaller. Check 2 can barely fail for four of the six types.** `docs/AMENDMENT-DRAFT-harder-data.md:43`.
   - On standard data, before any habit, the best single column gives: takeover 1.000, scraping 0.93 to 0.97, card testing 0.79 to 0.91, ring 0.71 to 0.73, promo 0.72 to 0.76, template 0.74 to 0.77. Four types already pass at 0.95.
   - With the matching habit added, the matching column gives about 0.77 to 0.81 for takeover, 0.28 to 0.32 for scraping, 0.17 to 0.19 for promo and 0.29 to 0.30 for ring. Card testing does not move (0.78 to 0.90). I expect check 2 to pass, but I computed only the matching column with habits, not all 35. It says nothing about card testing.
   - Fix: publish the per-type maximum before and after, and say in the README: "Card testing stayed easy to spot from declined payments alone."

8. **Smaller. The coupon habit leaves a clean artificial cue.** `docs/AMENDMENT-DRAFT-harder-data.md:33`; `src/triage_kit/generator/families.py:223`.
   - The abuser's first planted code comes 30 to 299 s after signup. The coupon hunter's comes at 600 to 1200 s. The ranges never meet, yet the table calls the cue "weak". Stage 1 has no feature for this, but a reviewer reading timestamps could use it, which would flatter a later LLM.
   - Fix: "the first U(30..600) s after signup". The 1.00 crossing rate in check 4 still holds, since the last code comes within 1,140 s.

9. **Smaller. The marker rule changes its unit, and one marker is missing. Neither changes the folds' results.** `docs/AMENDMENT-DRAFT-harder-data.md:60-71`.
   - The rates quoted are right per session or payment: failed login 4.0%, profile update 2.0%, listing 1.8%, payment of 5 or less 1.5%. Per account the first three are 25%, 14% and 7%. Counted per account, profile update is no marker and the takeover-template link disappears. "Large purchase" has no cutoff.
   - Sessions of 20 or more events are 2.4% of ordinary sessions, so they qualify as a marker. Scraping and card testing both add them, and takeover often does at s = 1. The table gives scraping no relatives.
   - Effect on shared-queue recall, seeds 101/102/103. Takeover without the template link: 0.09/0.06/0.03, against 0.07/0.14/0.05. Card testing without the promo link: 0.15/0.13/0.14, against 0.19/0.19/0.14. Scraping with card testing also hidden: 0.13/0.05/0.09, unchanged.
   - Training on one type and testing on another supports the strong links: ring and template (0.59 to 0.99) and template and promo (0.51 to 0.83). Every other pair is at 0.19 or below, except card testing to takeover (0.30) and to scraping (0.63), each on seed 102 only.
   - Fix: "Rates are per session, or per payment for payment markers." Give the large-purchase cutoff (150 or more is 2.2% of ordinary payments). Add: "Long sessions are shared by scraping and card testing. We do not count them, because hiding card testing did not change scraping's recall on dev data."

10. **Smaller. Some procedure is still open.** `docs/AMENDMENT-DRAFT-harder-data.md:43-44`, `:97`.
    - Checks 2 and 3 do not name their accounts. On standard s = 0 data, check 3 has 0 failures in 630 cells when all accounts are used. On test accounts only it has 1 (scraping, `events_per_session`, 0.345, seed 103), which would stop the plan. Fix: "Checks 1 to 3 use all accounts of the dataset."
    - The null rule does not define a miss or say what a dev failure does. Fix: "A cell misses if its PR-AUC interval excludes the null PR-AUC (the base rate for a degenerate cell) or its ROC-AUC interval excludes 0.5. Dev and eval are judged separately. If dev misses two or more cells, the eval seeds are not generated and the no-valid-result sentence is used."

11. **Smaller. Two silent failures are missing from the code list.** `docs/AMENDMENT-DRAFT-harder-data.md:156-169`.
    - `RunConfig.k` defaults to 50 (`src/triage_kit/eval/run_eval.py:59`) and `second_stage.run` uses `cfg.k`. A reused path would run at 50. Test: exactly 200 flags at each stage.
    - The eval guard lives in `outlier_second_stage.main` only. `run_eval.main` (`:285-293`) and `second_stage.main` accept any seed. Test: every command that generates data refuses 9101 to 9103 outside the approved run.

12. **Smaller. The power section is optimistic.** `docs/AMENDMENT-DRAFT-harder-data.md:195`.
    - It says a blind spot needs "roughly 0.15 or less" and caught "roughly 0.35 or more". In simulation those are near coin flips: at 0.15 the plan says blind spot 71% of the time for card testing and 48% for ring. At 0.35 it says caught 48% and 26%.
    - Ring has only 21 test groups over three dev seeds (8, 8 and 5).
    - Fix: "A verdict is likely only at about 0.10 or less, or 0.45 or more."

## Answers to the eight questions

1. **Does it deliver?** Mostly. A large-value detector would still do well on card testing: 78% to 90% of testers exceed the habit's maximum of 8 declines in an hour. It would do partly well on takeover, where 46% to 53% exceed the maximum of 12 failed logins. It should struggle on scraping, promo and ring. Ring has no usable cue for stage 1: 31% of ring accounts have two or more reviews without a purchase, and every honest reviewer habit gives at least two. The bulk seller is easy to tell from a template account by listing count. No habit makes the two impossible to tell apart in principle.
2. **Relatives table.** Right in effect, loose in wording. It does not hang on one arguable marker. See finding 9.
3. **Generator checks.** Check 1 fails for scraping. Check 2 should pass. Check 3 almost never fails by chance on all accounts. Check 4 should pass: I drew 0.50, 0.72, 0.98 and 0.80 for password, card, browser and seller. Coupons are 1.00 by construction, and reviews should be close to it.
4. **The two questions.** With three equal methods the bar holds more than one 98% of the time, and wrongly drops a named one 5% of the time. With the other two 0.05 behind, it holds more than one 73% of the time. At 0.08 it is 16%, and at 0.12 1%. For a true recall of 0.20 to 0.30, a type is unclear 73% to 95% of the time for card testing and 80% to 91% for ring, before any spread between seeds. Wrong answers are rare without that spread and common with it (finding 3).
5. **Null rule.** Sound: one miss allowed, two or more void the run. In 52 simulated 90-cell runs with random labels, 77% had no miss, 21% had one and 2% (one run) had two or more. Allowing none would void about a quarter of good runs. Random noise stood in for the two `gb+sim` models, so this is approximate.
6. **Still open after the numbers?** Only the items in finding 10. The README sentences need the changes in findings 2, 3, 4 and 6.
7. **Code list.** Feasible as listed, with `oracle.py` and the two tests in finding 11 added.
8. **Riskiest decision.** The invented habit shares, because they decide how many ordinary accounts compete for the 200 second-stage flags. What would settle it: on dev seeds, after check B passes, run question 1 with all shares halved and doubled, and publish whether the bar changes. Fix now that this changes no setting.

**What could be cut without losing an answer:** K = 50 and 400, the per-type queues at 50, per-seed tables on standard data, the rejected-pairs sentence in C, and the machine-time line. The Power and Limits sections could be half as long.

## Not checked

- Nothing was measured on messy data, so how any detector behaves there is inference.
- Checks 1 and 2 were computed one habit at a time. Combined habits, and habits held by abusive accounts, were not simulated.
- The 200-per-stage figures under "What is already known" (such as 91% and 92% for takeover) use the old folds. I did not reproduce them. The figures cited from round-2 findings 3, 5 and 6 match that file.
- The question 1 and 2 simulations use assumed catch rates, a correlation of 0.6 between methods and 0.5 within groups, and dev-seed counts.
- Tests, lint and type checks were not run, since no code changed.

## Closing check

Verdict: APPROVABLE AFTER LISTED EDITS. There are eight edits, and none changes the design. Line numbers here refer to the revised draft. I read the two scripts, reran them on dev seeds 101 to 103, and ran one short simulation. No messy dataset was built.

### Earlier findings

| finding | status | line |
|---|---|---|
| 1. Scraping oracle | closed: 1.000 with browsers added on all three seeds | 36, 118 |
| 2. Tilt against the rules | closed, my wording needs edit 7 | 8, 88, 142 |
| 3. Unstable models | closed: the spread between datasets is now in the interval | 68 |
| 4. Two README sentences | closed | 74, 94, 100 |
| 5. LLM on one seed | closed | 62 |
| 6. Near-random recall | partly: the new "not better" sentence claims too much, edit 5 | 76, 98, 101 |
| 7. Check 2 | closed, one average is undefined, edit 6 | 37, 103, 143 |
| 8. Coupon timing | closed, but it opens an ambiguity, edit 1 | 29 |
| 9. Marker rule | closed | 45, 54 |
| 10. Open procedure | closed: accounts, miss and void rule are named. The dev null run is gone, which is acceptable | 34, 78 |
| 11. Silent failures | closed | 121, 123 |
| 12. Power | closed: replaced by half widths that the script reproduces | 140 |
| Question 8. Habit shares | partly: the rerun does not name its seeds, edit 4 | 82, 96 |

Check 1 should now pass. With the matching habit, or browsers for template, takeover, ring, scraping and card testing score 1.000 and template at least 0.993. Promo keeps its chance of about 3% of failing on at least one seed.

### Is the t-interval right?

Yes. The 40 values are independent, and the spread between them is what the questions ask about.

- **Question 2:** for ring-like lumpy values, the lower end lies above the true mean 1.1% of the time, where 2.5% is nominal. So a false "better than random" is rarer than stated. The upper end misses 5.0% of the time, which matters less because "not better" is no longer a claim after edit 5.
- **Bar rule:** choosing the leader from the same 40 values does little harm. With three equal methods, a given one is wrongly dropped about 4% to 5% of the time. When one method is truly best by 0.005 or more, it is dropped less than 1% of the time.
- **Small gaps:** half widths are under 0.01 on dev data, so a method can leave the bar over a gap of about one point. The table shows the size.

### New problems and exact edits

1. **Line 21, habit sessions are underdefined.** The cut lost independence, the logins, unstated gaps, and what thinning does. Coupons can now start before the signup session: 47% do in simulation. `thin_sessions` always keeps the first session. So sorting by time or appending gives different abusive accounts at s = 0.5. "Usual device" is also unclear for the 30% of accounts with two. Replace "Each account draws habits before abuse code runs, seeded by data set and account id, so s = 0 gives equal rates. Habit sessions start at a uniform time from signup to the last day, usual device and IP." with:
   > Each account draws each habit independently before abuse code runs, seeded by data set and account id, so s = 0 gives equal rates. Habit sessions are appended after the ordinary ones, so the signup session stays first and thinning treats habits as later sessions. Unless stated, they start at a uniform time from signup to one day before the end, on the first device and home IP. Each opens with a successful login: after the failures for passwords, 10 s before the first code for coupons. A new phone is used for the whole session. Unstated gaps use `benign._gap`.
2. **Lines 26 to 28, purchases and reviews.** "30% buy" can mean per account or per session, and it moves `browse_never_buy`. Line 27: "30% of sessions end in one purchase, amount LogNormal(log 30, 0.8)". Line 26: "70% then succeed at the same amount and buy". Line 28: "each a view and five-star review of one popular listing, text one `REVIEW_CLAUSES` entry".
3. **Line 74, random could be the leader, and the bar is undefined when nothing beats random.** Replace "The leader has the highest mean." with "The leader has the highest mean, random excluded." Replace "no method beat random." with "no method beat random and the bar is random."
4. **Line 82, the rerun and the benign-only recall.** Line 96 publishes the first and line 105 the second. Replace "the messy run at s = 0.5 with habit shares halved and doubled" with "the same 40 eval seeds at s = 0.5 with all habit shares halved, then doubled". Add "and stage-1 recall at 200 flags with the same model when only T and benign accounts are ranked".
5. **Line 101, absence of evidence is stated as a fact.** An interval that contains 0 triggers "did not do better". Replace with: "In the shared queue, this test did not show the model doing better than random picks on [types with percentages]."
6. **Line 103, the average is ambiguous.** Takeover's best column averages about 0.79, close to the 0.80 line. Replace "whose best messy column averages 0.80 or more in check 2" with "whose best messy column in check 2, taken per seed and then averaged over the three seeds, is 0.80 or more".
7. **Line 88, "each one trips" is not true of every account.** The password habit fires its rule half the time by design. Replace "so that each one trips one of our hand-written rules" with "so that each one can trip one of our hand-written rules". This was my wording.
8. **Line 134, one figure is wrong.** The rules' added recall is 0.704 to 0.753. Write "rules 0.70 to 0.75".

**Words to cut in exchange:** line 142, which repeats line 88. The sentence "The runs should take minutes. This is an estimate." in line 11, which repeats line 70. "Rules may stay in the bar." in line 136.

### README combinations

With edits 3, 5 and 7, I found no combination of the question 1 sentence, the half-and-double sentence and the question 2 sentences that reads false. If no method beats random, the half-and-double sentence still holds, because it names only the highest scorer.

### Not checked

Behaviour on messy data, the run time with IsolationForest, and whether 40 eval datasets spread as the three dev ones do.
