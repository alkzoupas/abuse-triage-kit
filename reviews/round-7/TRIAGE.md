# Round 7: triage of the API pass review

A fresh Opus 5.6 session reviewed the code that a Sonnet 5.6 worker wrote, in its own folder and without the author's report. Verdict: FIX-THEN-SHIP. Saving, resuming and the subagent output held up. The risk was in how a pass is started and when it stops.

| # | Finding | Decision |
|---|---|---|
| 1 | The README commands run prompt v1, and the headline table uses v2 | accepted: the commands use v2, and the pass prints its prompt and fallback setting |
| 2 | A pass never stops on paid replies that give no score | accepted: it stops after 20 in a row. Reproduced: 590 calls, 0 scores, exit 0 |
| 3 | Another model's scores appear under the requested model's name | accepted: the README commands use `--no-fallbacks`, and the report says how many answers came from a fallback model. The default stays on, because a test from before this story relies on it |
| 4 | `--max-tokens` cannot be raised after the first call, and 4,000 may be too low | accepted: the README commands use 16,000 |
| 5 | A negative `--limit` asks almost every account | accepted: refused. Reproduced: `--limit -20` made 570 calls |
| 6 | The preregistration still says that an unreadable reply scores 0.5 in the API pass | deferred: the amendment for the paid pass must state the prompt, fallbacks, token limit, effort and the rule for unscored accounts. It needs the owner's approval, and no paid pass may run before it |
| 7 | The report can crash on a bundle with no scores, misstates tokens and hides failures | accepted |
| 8 | The second stage compares v1 and v2 bundles with different settings | accepted: refused |
| 9 | A failing print loses replies that have already arrived | accepted |
| 10 | A second Ctrl-C does nothing | accepted: it stops at once |
| 11 | The estimate is called a limit but is not one | accepted: reworded, and the README says to set a spend limit |
| 12 | README step 1 fails because the model has no price | accepted: the README says to add it first |
| 13 | One account that always gets a 400 blocks the pass | accepted in part: the pass prints the account id. No such account is known |

The reviewer also noted that `results/` is ignored by git, so the saved replies of a paid pass exist in one place only. The README will say to copy them.

## Coordinator checks

- `checks/accept42.py` was written from the brief before the code existed. It kills the pass at random points and counts what is asked twice.
- `checks/real_sdk.py` runs the pass through anthropic 2.25.0 against a server on the same machine.
- `checks/mutants42.py` plants bugs. The first tests missed 6 of 48, and now catch all.
