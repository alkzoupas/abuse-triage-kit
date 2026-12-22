# Approved draft: harder data (approved by the owner on 2026-12-22)

This is the record of the draft. The binding text is in `PREREGISTRATION.md`.

## Note to the owner

You are asked to approve the text between the markers, then the code it lists. It makes no LLM or paid call. Three decisions matter most:

1. The odd-account habits are invented, and their shares are the riskiest choice. A rerun at half and double shows how much they matter.
2. All six habits are built to trip our hand-written rules, so the data is harder on the rules than on other methods.
3. Forty data sets, with a queue of 200 flags and 200 more, decide both questions.

The runs should take minutes. This is an estimate. Writing the code is extra.

<!-- BEGIN TEXT TO APPEND TO PREREGISTRATION.md -->

### 2026-12-22: harder data (exploratory)

Approved by the owner on [DATE, to be filled at approval]. Round 2 showed the data flatters every detector. No LLM is called.

#### A. Odd ordinary accounts

New opt-in `benign_mode = "messy"`. Each account draws each habit independently before abuse code runs, seeded by data set and account id, so s = 0 gives equal rates. Habit sessions are appended after the ordinary ones, so the signup session stays first and thinning treats habits as later sessions. Unless stated, they start at a uniform time from signup to one day before the end, on the first device and home IP. Each opens with a successful login: after the failures for passwords, 10 s before the first code for coupons. A new phone is used for the whole session. Unstated gaps use `benign._gap`. Popular listings come from `World.draw_listing`. U(a..b) is a uniform whole number, s is seconds. All are invented.

| habit, share | added | cue | rule: expected, passes |
|---|---|---|---|
| forgotten password, 5% | U(3..12) failed logins U(10..60) s apart, success. 30% on a new phone, half of those then a profile update U(20..300) s later | one IP | `failed_login_burst`: .50, .40 to .60 |
| expired card, 3% | view, one amount LogNormal(log 30, 0.8), U(2..8) declines U(20..120) s apart, 70% then succeed at the same amount and buy | ordinary amount | `declined_payment_burst`: .71, .61 to .81 |
| power browser, 2% | U(1..3) sessions of U(50..250) popular views, gaps LogNormal(log 2 s, 0.9), at least 1 s. 30% of sessions end in one purchase, amount LogNormal(log 30, 0.8) | uneven timing | `page_velocity`: .97, ≥.90 |
| bought elsewhere, 3% | U(2..4) sessions, each a view and five-star review of one popular listing, text one `REVIEW_CLAUSES` entry | own listings | `reviews_without_purchase`: 1.0, ≥.95 |
| coupon hunter, 5% | U(2..4) distinct codes, first U(30..600) s after signup, then U(30..180) s apart. 20% referral codes, 80% accepted | weak | `promo_codes_at_signup`: 1.0, ≥.95 |
| bulk seller, 2% | U(3..6) sessions of U(30..60) listings U(45..75) s apart, ordinary text, price LogNormal(log 40, 0.9) | no shared script | `machine_steady_pace`: .8, ≥.60 |

#### B. Check before any detector runs

Dev seeds 101 to 103, messy, all accounts. Checks 1 to 3 pass on every seed, check 4 pooled.

1. At s = 1 each oracle reaches PR-AUC 0.90. The messy scraping oracle is the longest run of consecutive views whose listing ids each follow the previous one by 1, modulo catalog size. Other oracles are unchanged.
2. At s = 0.5 no column (34 features, `template_sim`), ranked either way, reaches PR-AUC 0.95 for a type against benign. Publish each type's best, standard and messy.
3. At s = 0 every column has ROC-AUC in [0.35, 0.65] for each type against benign.
4. Each habit's share of benign holders firing its rule is in range.

One logged revision of habit shares or distributions is allowed, then all checks rerun. Another failure stops everything.

#### C. Folds that hide relatives

A marker is what a type's code adds and `benign.py` makes never, or under 1 time in 20: per session, per payment for payments, per account for email. 150 or more is 2.2% of ordinary payments. Types sharing a marker are relatives. Training for type T drops T and its relatives.

- takeover (`families.py` lines, failed logins 101, profile change 109, payout change 112, purchase of 150+ 116): template
- review ring (review without purchase 186-197, shared phrases 195): template
- promo abuse (disposable email 219, extra codes 224-231, payment of 5 or less 236): template, card testing
- scraping (datacenter IP 267, paced views 264-275): none
- card testing (declines 299-307, payment of 5 or less 305): promo
- template (profile update 331, review without purchase 332, extra code 333, shared script 343): takeover, ring, promo

Long sessions are shared by scraping and card testing. We do not count them, because hiding card testing did not change scraping's recall on dev data.

#### D. Queue and detectors

All test accounts of a data set (about 1,920, 210 abusive) form one ranking. Stage 1, `gb+sim`, flags 200, about one per abusive account, and stage 2 flags 200 of the rest. Ties are fractional. T's relative-free model ranks T's queue. Stage-1 and added recall are the shares of T's test accounts each stage flags.

Second stages: the rules (`rules:all`), IsolationForest mean and sum of squared z-scores (as in the earlier entry today), more of stage 1, and random.

A later LLM amendment sets its seeds, compares with the bar on them, shows power first and discloses these results.

#### E. Data sets and intervals

Eval seeds 9101 to 9140 give 40 data sets of 5,000 accounts at s = 0.5, and at s = 0 as null control. After check B nothing is tuned.

Each data set, with its own models and queues, gives one number per quantity. The estimate is the mean of 40, with a 95% t-interval (39 degrees of freedom), rounded to 6 decimals, not clipped. Differences are taken inside each data set. No bootstrap, pooling or widening: unlike the kit's usual interval, this also covers retraining and new data. If all 40 values are equal, the interval is that point and the same rules apply. It shows agreement, not certainty.

Estimated run time: minutes (6 seconds a data set on standard dev data, without IsolationForest).

#### F. Questions

**1. Which free second stage must a later LLM beat?** A method's value is its added recall averaged over the six types. The leader has the highest mean, random excluded. The bar is the leader plus every method except random where the interval of leader minus method is not wholly above 0. If no method's interval against random is wholly above 0, no method beat random and the bar is random.

**2. Does stage 1 beat random with relatives hidden?** Random is 200 over the data set's test accounts, about 0.10. A type is better than random if the interval of recall minus random is wholly above 0, else not better.

**Null control.** At s = 0, for each type against benign test accounts, take ROC-AUC minus 0.5 for `gb+sim` in-family and relative-free, the rules and both outlier scores: 30 cells, each with a t-interval at 0.05/30. A miss excludes 0. Two or more void the run, one is disclosed.

**No valid result**, even after publication, if the null control fails, the run stops for good, or a bug affects primary numbers, labels, folds or flags.

Reported without a verdict:

- the same 40 eval seeds at s = 0.5 with all habit shares halved, then doubled
- 100 and 400 flags
- all-abuse recall from the all-types model
- stage-1 recall at 200 flags with the same model when only T and benign accounts are ranked

#### G. README text

New section "Harder data", older tables kept:

> We made our synthetic data harder and tested on it. A data set here is one freshly generated marketplace of 5,000 made-up accounts. We used 40, all from one generator, so they share its assumptions. We gave some ordinary accounts odd habits, such as browsing very fast. We chose these habits so that each one can trip one of our hand-written rules, so this data is harder on the rules than on the other methods. All abuse types compete for one review queue. A model flags 200 accounts, then a free second method flags 200 of the rest. To test a type of abuse, we left it and similar types out of the model's training. No language model has been run on this data.

For a valid result, one of:

- One method in the bar: "Averaged over the six abuse types, [method] added the most abuse the model had not trained on. Any later language-model reviewer has to beat [method]."
- Several: "[Methods] were the strongest second methods. This test did not show that [leader], which scored highest, added more than the other methods named here. Any later language-model reviewer has to beat each of them."
- None beats random: "None of the free methods was shown to add more than picking accounts at random."

Next: "With half as many odd accounts the highest-scoring second method was [X], and with twice as many it was [Y]."

Then: "Picking 200 accounts at random would catch about [R]% of any type. A low figure can also mean that other abuse took the flags." Then each that has a type:

- "In the shared queue, the model did better than random picks on [types with percentages]."
- "In the shared queue, this test did not show the model doing better than random picks on [types with percentages]."

For types whose best messy column in check 2, taken per seed and then averaged over the three seeds, is 0.80 or more: "One simple measure still separates [types] well."

A table gives stage-1 recall, recall with only ordinary competitors and each method's added recall, with intervals. Methods are "IsolationForest", "the sum of squared z-scores", "the hand-written rules" and "letting the model flag more".

Otherwise only:

- No valid result: "A planned test on harder synthetic data gave no valid result. See docs/FINDINGS.md."
- Check B failed: "We tried to make our synthetic data harder. The harder data failed our own checks, so we did not test any detector on it."

Results go to `docs/FINDINGS.md` and `evidence/harder_data/`.

#### H. Code, each item tested

- `benign_mode`: standard stays byte-identical.
- Habits in `generate` and `families._base`: same id, same habits.
- Messy scraping oracle in `oracle.py`: standard mode unchanged.
- Mode reaches stage 1, and stale `data/` is ignored.
- Relative-free folds with a leak check.
- Shared queue of all test accounts, exactly 200 flags per stage (`RunConfig.k` is 50).
- t-intervals on known inputs.
- Every command that generates data, tests included, refuses 9101 to 9140 outside the approved run. That run needs a clean tree, no earlier output and a check B pass for this code.

#### I. Run rules

One eval run, with commit and package versions recorded, published whatever it shows. A crash is rerun unchanged, and disclosed, only if no eval number was written or printed. Any other rerun needs a new amendment and new seeds.

#### J. Already known (standard data, dev seeds)

Relative-free folds, 200 flags, mean of three seeds:

- Stage-1 recall: takeover 0.09, review ring 0.15 (0.00, 0.04, 0.40), promo 0.12, scraping 0.09, card testing 0.17, template 0.19.
- Added recall over six types: rules 0.70 to 0.75, squared z 0.65 to 0.66, IsolationForest 0.62 to 0.66, more of stage 1 0.12 to 0.15.

Round 2 showed old-fold results at 50 and 200 flags. Nothing has run on messy data or eval seeds. Expected: card testing and template better than random, takeover, scraping and ring not, promo open.

#### K. Power, limits

Rough half widths at 40, from three dev seeds: stage-1 recall 0.01 to 0.02 for most types and 0.07 for review ring, six-type differences under 0.01. Messy data may spread more. With lumpy results like ring's, 95% intervals cover about 90% to 94%.

- Declines alone still mostly give card testing away.
- One Claude-written generator, no multiplicity correction.

```prereg-amendment
harder_data: {eval_seeds: {first: 9101, last: 9140}, s: 0.5, k: 200}
```

<!-- END TEXT TO APPEND TO PREREGISTRATION.md -->

## Notes for the owner (do not append)

- Approved on 2026-12-22. `[DATE]` is filled in `PREREGISTRATION.md`.
- Nothing was run for this revision. Dev figures come from the round 5 review and its checks.
