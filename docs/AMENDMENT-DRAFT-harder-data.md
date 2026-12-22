# Draft: harder data (not approved)

## Note to the owner

You are asked to approve the text between the markers, then the code it lists. It makes no LLM or paid call. Three decisions matter most:

1. Six invented odd-but-innocent habits go into the data. Card testing will stay fairly easy to spot even so.
2. Each abuse type is tested by a model trained without it and its relatives. Template operator leaves two types to learn from.
3. The shared queue gets 200 flags, then 200 more. This budget decides both questions.

Machine time is about 30 minutes, estimated from earlier timings and not measured. Writing the code is extra.

<!-- BEGIN TEXT TO APPEND TO PREREGISTRATION.md -->

### 2026-12-22: harder benign accounts, relative-free folds and one shared queue (exploratory, new seeds)

Approved by the owner on [DATE, to be filled at approval]. Round 2 (`reviews/round-2/REVIEW.md`, findings 3, 5 and 6) showed that the data flatters every detector. Declared before any code for this exists. Published results stay. No LLM call is made.

#### A. Ordinary accounts that do odd things

A new opt-in `benign_mode = "messy"`. The default `"standard"` stays byte-identical, shown by digests of dev datasets taken before the change.

Every account, abusive ones included, draws each habit independently before any abuse code runs. The random stream is seeded by dataset seed and account id. So at s = 0 the rates are the same for both. At s > 0 the abuse code thins habit sessions like other later sessions.

A habit session starts at a uniform time between signup and a day before the end, on the account's device and home IP, unless stated. U(a..b) is a uniform whole number and s means seconds. All reasons, shares and sizes are invented from everyday cases and round numbers, not from detector results.

| habit (resembles) and share | what is added | cue that separates it |
|---|---|---|
| forgotten password (takeover), 5% | U(3..12) failed logins U(10..60) s apart, one IP, then success. With probability 0.3 on a new phone, and then with probability 0.5 a profile update U(20..300) s later | one IP, no payout change, no large purchase |
| expired or mistyped card (card testing), 3% | login, view, one amount LogNormal(log 30, 0.8), U(2..8) declines U(20..120) s apart, then with probability 0.7 success and purchase | one ordinary amount retried (testers pay 0.5 to 5, new each time) |
| power browser, a bargain hunter (scraping), 2% | U(1..3) sessions of U(50..250) popular-listing views, gaps LogNormal(log 2 s, 0.9), at least 1 s. With probability 0.3 an ordinary purchase | uneven timing, no walk through listing ids, home IP |
| reviews things bought elsewhere (review ring), 3% | U(2..4) sessions: login, view, five stars on a popular listing, one clause of ordinary review text | own listings, spread over weeks, no shared phrases |
| coupon hunter (promo abuse), 5% | U(2..4) distinct codes, the first U(600..1200) s after signup, then U(30..180) s apart. Each is a referral code with probability 0.2 and accepted with probability 0.8 | **weak**: ordinary email, fewer rejections, stays active |
| bulk seller, a small shop (template operator), 2% | U(3..6) sessions of U(30..60) listings U(45..75) s apart, ordinary listing text, price LogNormal(log 40, 0.9) | far more listings than a crew member, no shared script |

Stage 1 has no feature for listing ids, shared review targets or listing text, so it cannot use those cues. `template_sim` sees only event types and gaps, so bulk sellers may look alike to it.

#### B. Generator check before any detector runs

It uses dev seeds 101, 102 and 103 in messy mode. Checks 1 to 3 must pass on every seed. Check 4 pools them.

1. Evidence remains: at s = 1 the oracle reaches PR-AUC 0.90 or more for each type.
2. No single feature gives a type away: at s = 0.5 each of the 34 features and `template_sim`, ranked either way, has PR-AUC below 0.95 for each type against benign.
3. The null holds: at s = 0 each of those 35 columns has ROC-AUC in [0.35, 0.65] for each type against benign.
4. Each habit crosses its rule, as a share of benign habit holders:

| habit and rule | expected | passes if |
|---|---|---|
| password, `failed_login_burst` | 0.50 | 0.40 to 0.60 |
| card, `declined_payment_burst` | 0.71 | 0.61 to 0.81 |
| browser, `page_velocity` | 0.97 | 0.90 or more |
| reviews, `reviews_without_purchase` | 1.00 | 0.95 or more |
| coupons, `promo_codes_at_signup` | 1.00 | 0.95 or more |
| seller, `machine_steady_pace` | about 0.8 | 0.60 or more |

One revision of habit shares or distributions is allowed, logged as an amendment. Checks 1 to 3 keep their thresholds. A revised habit states its new expected rate. All four then run again. If one still fails, no detector runs on messy data, the eval seeds are not generated, and `docs/FINDINGS.md` records the failure.

#### C. Folds that hide relatives

A marker is something a type's code adds that ordinary code produces never, or in under 1 in 20 sessions, accounts or payments. The ordinary rates come from `benign.py`. Failed login is 4% of sessions (line 142). Profile update is 2% (180). Declined payment is 4% (164). Disposable email is 2% (32). A payment of 5 or less is about 1.3% (from 163). Listings are about 2% of sessions (172). A review only follows a purchase (148). The one code comes at signup and is accepted (146). Two types that share a marker are relatives. The standard generator defines this, habits aside.

| type | markers (`families.py` lines) | relatives | trains on |
|---|---|---|---|
| takeover | failed logins 101-103, profile change 109, payout change 112, large purchase 116 | template | ring, promo, scraping, card |
| review ring | review without purchase 186-197, shared listings and phrases 160, 195 | template | takeover, promo, scraping, card |
| promo abuse | disposable email 219, several or rejected codes 224-231, payment of 5 or less 236 | template, card | takeover, ring, scraping |
| scraping | datacenter IP 263-267, rapid paced views 264-275 | none | the other five |
| card testing | bursts of declines 299-307, payment of 5 or less 305 | promo | takeover, ring, scraping, template |
| template operator | profile update 331, 549. Review without purchase 332, 536. Code after signup 333, 547. Shared script 343. Listings 330, 524 | takeover, ring, promo | scraping, card |

Not counted: removed sessions (they add nothing), batch signup (no feature reads the signup date) and five stars (half of ordinary reviews).

For type T, training drops the accounts of T and its relatives and keeps benign ones. A type left with fewer than 2 training types would get no verdict. None is. Three fixed pairs with ring and template together were rejected, because a pair cannot hold template's three relatives.

#### D. One shared queue

Every test account, about 1,920 with about 210 abusive, is in one ranking. Stage 1 flags K, then stage 2 flags K of the rest. Primary K is 200, about one flag per abusive account at each step and 1 account in 10. K = 50 and 400 are reported without a verdict. Ties are taken fractionally, as before.

- Unseen type T: T's relative-free model ranks the queue, so each type has its own. Stage-1 recall is the share of T's test accounts that stage 1 flags, and added recall the share stage 2 flags. Relatives and known types compete for flags and count for neither.
- All abuse: the model trained on every type, with recall over all abusive test accounts.

#### E. Detectors

Stage 1 is `gb+sim`, settings unchanged. The second stages:

- `rules:all`, the hand-written rules, which were written knowing what was planted
- the IsolationForest mean and the sum of squared z-scores, as defined earlier on 2026-12-22 and fitted on every account
- more of stage 1
- random, as an exact expectation

A later LLM pass will use seed 9101 in messy mode, under its own amendment. That amendment must say that the free results on 9101 were then known.

#### F. Seeds and runs

Eval seeds are 9101, 9102 and 9103. No file in `src`, `tests`, `docs` or `reviews` named them before this draft. Each has 5,000 accounts, run at s = 0.5 for results and s = 0 as null control. Code is developed on dev seeds 101 to 103. Once check B passes, no habit, threshold, budget or detector setting changes, whatever the dev results show.

Null control, on dev and then eval: per-type queues at s = 0 for `gb+sim` (in-family and relative-free), the rules and both outlier scores. That is 30 cells a seed and 90 in all, at Bonferroni alpha 0.05/90, against the null PR-AUC and ROC-AUC 0.5. If two or more cells miss, there is no valid result.

Machine time, estimated and not measured: check B 5 minutes, dev runs 10, eval runs 15.

#### G. What this decides

Each seed has its own data, models and queues. Pooled recall is hits summed over seeds divided by accounts summed. One set of 1,000 bootstrap weights (seed 3900000) resamples units inside each seed, separately for each abuse type and for benign accounts. It serves every queue and method. Group ids carry the seed. The 95% percentile interval is widened as before, not clipped. Its n is the type's abuse units summed over seeds, or the smallest such n for a mean over types. Interval ends are rounded to 6 decimals.

**Question 1: which free second stage must a later LLM pass beat?** Each method scores the mean over the six types of pooled added recall (unseen, K = 200). The leader scores highest. The bar is the leader, plus every method except random where the interval of leader minus method is not wholly above 0. A later LLM must beat every method in the bar on seed 9101. If leader minus random is not wholly above 0, the answer is that no method beat random, and the LLM must beat random.

**Question 2: does stage 1 keep a blind spot with relatives hidden?** For each type, take pooled stage-1 recall at K = 200.

- Blind spot: the interval is wholly below 0.25.
- Caught: the interval is wholly above 0.25.
- Unclear: anything else.

A random queue would catch about 0.10. The 0.25 line is our choice. A miss here includes being crowded out by other abuse.

**No valid result** replaces both answers in three cases, even after publication:

- the null control fails
- the run stops and cannot or may not be repeated
- a bug is shown to affect primary scores, labels, ids, folds, flags or intervals

These are reported without a verdict:

- K = 50 and 400
- the model trained on every type, all abuse together and per-type queues at 50
- known abuse's share of each queue, and habit accounts among the flags
- per-seed values
- the same tables on standard data from the same seeds

#### H. What the README will say

A new section, "Harder data", with a commit label. Older tables stay. For a valid result:

> We made the synthetic data harder and tested on three new data sets. Some ordinary accounts now do odd things, such as forgetting a password or browsing very fast. All abuse types compete for one review queue. The model flags 200 accounts, then a second method flags 200 of the rest. For each type, the model never trained on it or on types that leave similar traces. We made up how often ordinary accounts do odd things. No language model has been run on this data.

One sentence for question 1:

- One method in the bar: "[Method] added the most unseen abuse, on average over the six types. Any later language-model reviewer has to beat it."
- Several: "[Methods] were the strongest. This test did not show that [leader], the highest, added more than the others. Any later language-model reviewer has to beat each of them."
- None beats random: "None of the free methods was shown to add more than picking accounts at random."

For question 2, each sentence that has at least one type:

- "In the shared queue the model caught fewer than 1 in 4 of: [types]. We call these blind spots."
- "It caught more than 1 in 4 of: [types]."
- "This test could not tell whether it caught more or fewer than 1 in 4 of: [types]."

A table follows with stage-1 recall and each method's added recall, with intervals, for all six types. The method names are "IsolationForest", "the sum of squared z-scores", "the hand-written rules" and "letting the model flag more".

Otherwise the section holds one sentence:

- No valid result: "A planned test on harder synthetic data gave no valid result. See docs/FINDINGS.md."
- Check B failed: "We tried to make the synthetic data harder. It failed its own checks, so we did not test any detector on it."

All results go to `docs/FINDINGS.md` and `evidence/harder_data/results.json`.

#### Code required before the run

| change, with a test for each | silent failure today or if done wrongly |
|---|---|
| `benign_mode` on `GeneratorConfig`, left out of the saved config when standard. Test: digests match | default data changes |
| habits in both `generate` and `families._base`. Test: at s = 0 the same account id draws the same habits in both | only benign accounts get them |
| mode in the run name, data built fresh. Test: a stale file is ignored | `fit_stage1` reuses `data/<run>/`, so standard data is scored |
| mode passed to stage 1. Test: its data holds habit events | default data is generated |
| new relative-free splits with their own leak check. Test: no relative in any training set | today's check covers held-out types only |
| shared-queue evaluation. Test: queue length equals test accounts | `cell_ids` keeps one type and benign |
| pooled stratified bootstrap. Test: equal group ids on two seeds stay separate | groups merge across seeds |
| eval guard for 9101 to 9103. Test: a dirty tree or existing output refuses | `EVAL_SEEDS` ends at 9009, so they pass as dev |
| check B script that saves its result. Test: eval refuses without a pass for this generator code | the run starts anyway |
| tests and `make demo` never generate 9101 to 9103. Test: asserts it | seeds are seen early |

#### Rules fixed now

1. Only pooled results at K = 200 decide the two answers.
2. The eval run is made once, from a clean tree, after code, tests and check B. It records commit and package versions.
3. A crashed run may be repeated unchanged only if no eval-seed number was written, printed or logged. A repeat is disclosed.
4. Nothing changes after the numbers are seen. A rerun needs a new amendment and new seeds.
5. The outcome is published whatever it is.

#### What is already known

These dev-seed results on standard data were read before budgets, habits and folds were chosen.

- Hiding review ring and template together moved stage-1 held-out PR-AUC from 0.654 to 0.044 (ring) and 0.906 to 0.651 (template).
- In one shared queue at 50 flags, stage 1 caught 0% of unseen takeover, card testing, scraping and review ring.
- There at 200 per stage, with the old folds, IsolationForest added nearly as much as the rules. Takeover was 91% and 92%, scraping 78% and 82%, card testing 70% and 71%.
- On per-type queues at 50, the sum of squared z-scores added more than IsolationForest on takeover, card testing and scraping. The rules added at least as much as either on all three.
- No ordinary account had more than 3 failed logins or 2 declines in an hour, or 18 views in ten minutes. One feature alone separated takeover at PR-AUC 1.000 and scraping at 0.93 to 0.97.

No detector has run on messy data or seeds 9101 to 9103. Expected: the sum of squared z-scores is in the bar and review ring is a blind spot. No prediction for the other types.

#### Power

This is rough arithmetic, not a simulation. A type has about 19 to 50 test accounts a seed, so 60 to 150 over three. Ring and template accounts come in groups, so they tell less than their count.

- A recall near 0.25 from 120 separate accounts has a 95% interval of about 0.08 either side, perhaps 0.13 for grouped types. A blind spot needs roughly 0.15 or less, and "caught" roughly 0.35 or more.
- For methods that disagree on 3 accounts in 10, a gap of about 0.14 in one type, or 0.07 in the six-type mean, would be found 80% of the time. Grouping makes this worse.
- Smaller gaps will mostly put both methods in the bar. That does not show they are equal.

Every answer is possible, but "none beats random" is very unlikely. A type with true recall near 0.25 will almost always be unclear. A type with nothing caught gets a zero-width interval, which overstates certainty.

#### Limits

- The habits are one per type, invented by someone who knew the detectors. Real accounts are odd in more ways.
- Most card testers make far more declines than the card habit does. A single feature should still reach about 0.88 there, so check 2 hardly tests that habit.
- The 1 in 20 line is one reading of the code, and types may share other traces.
- Each type has its own model and its own known abuse in the queue, so types are not compared on equal terms.
- Three data sets come from one generator written by a Claude model. There is no multiplicity correction.

```prereg-amendment
harder_data: {benign_mode: messy, eval_seeds: [9101, 9102, 9103], dev_seeds: [101, 102, 103], s: 0.5, n_accounts: 5000, stage1: gb+sim, k: 200, k_reported: [50, 400], second_stages: [rules_all, isolation_forest_mean, sum_squared_z, more_stage1, random], blind_spot_line: 0.25, n_boot: 1000, llm_seed: 9101}
```

<!-- END TEXT TO APPEND TO PREREGISTRATION.md -->

## Notes for the owner (do not append)

- Open: your approval and `[DATE]`.
- Nothing was run for this draft. Habit crossing rates and power figures are arithmetic.
