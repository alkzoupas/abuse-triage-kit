# Round 5 triage: design review of the harder-data amendment

Draft reviewed: `docs/AMENDMENT-DRAFT-harder-data.md` at `bdba1a5`, written by Sonnet 5.6. Reviewer: a fresh Opus 5.6 session in its own worktree. Verdict: BLOCK. The review is `anthropic-claude-opus-5-6-design.md`, and its brief is `spec-design.md`.

The coordinator reran the main numbers with separate code (`checks/verify_design39.py`) on standard data, dev seeds 101 to 103. No messy dataset was built and no eval seed was used.

| finding | checked how | decision |
|---|---|---|
| 1. The scraping oracle fails its own check | Reproduced: 0.34, 0.35 and 0.34 with 2% power browsers. The longest run of consecutive listing ids scores 1.000 with and without them | Accept the new oracle |
| 2. The habits are aimed at the hand-written rules | True by design: check 4 requires it. A rule fires on 3.7% to 4.2% of ordinary accounts today | Accept: say it in the README text and in Limits |
| 3. The intervals ignore retraining | Reproduced: review ring stage-1 recall is 0.00, 0.04 and 0.40 on three seeds, and six refits on seed 102 give 0 to 0.79 | Accept the problem, use a stronger fix (below) |
| 4. Two README sentences can be false or unclear | Read against the rules in the draft | Accept |
| 5. One seed is too few for a later LLM test | Not simulated again. Follows from the per-dataset spread | Accept: that amendment picks its own seeds and shows its power |
| 6. Most types would read "blind spot" | Reproduced: mean stage-1 recall is 0.09 to 0.19 on standard data, and random gives 0.10 | Accept, and replace the 0.25 line with random |
| 7. Check 2 hardly tests four types | Not rerun | Accept: publish the values before and after |
| 8. Coupon timing never overlaps | Read in `families.py` line 223 | Accept |
| 9. Marker units and long sessions | Not rerun. The folds do not change | Accept the wording |
| 10. Open procedure | Read | Accept |
| 11. `k` defaults to 50, and other commands accept any seed | Read in `run_eval.py` | Accept both tests |
| 12. The power section is optimistic | Replaced by the new design | Rewrite |

## The stronger fix for finding 3

A dataset costs about 6 seconds, so three was needlessly few. Each dataset now gives one number per question, and the interval is a t-interval over datasets (`checks/datasets_as_units.py`). It covers retraining, sampling and groups together, and needs no bootstrap.

| datasets | review ring interval, half width | real coverage of a 95% interval, lumpy results |
|---|---|---|
| 3 | 0.55 | 57% |
| 10 | 0.16 | 91% |
| 20 | 0.10 | 93% |
| 40 | 0.07 | 94% |

The half widths use the spread of three dev seeds, so they are rough. Coverage uses made-up results: 25% of datasets near 0.6 and the rest near 0.02. With 10% near 0.6, coverage at 40 datasets is 90%.

## Checked beyond the review

The reviewer did not compute the template oracle with power browsers. It stays at 0.993 to 0.999.

## Closing check

The same reviewer read the revision (`f28801a`) and called it approvable after eight edits with exact text. All eight are applied. The most important one says exactly how a habit session starts, because two people could have built different data from the shorter text. The coordinator added three small clarifications of the same kind: distinct coupon codes, ordinary listing text, and where popular listings come from. The reviewer has not read those three or the applied edits.
