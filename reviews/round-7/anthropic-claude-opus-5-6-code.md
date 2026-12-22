# Review: API pass that keeps every paid reply, story 42 (claude-opus-5-6, code mode, single pass)

Verdict: FIX-THEN-SHIP. Fix findings 1 to 6 before any paid call. Findings 7 and 8 must be fixed
before a number is published. The rest can wait.

The saving and resuming part is sound. The money risk is in what the pass is told to do and in
when it stops.

## Context seen

- Base 56021e8, candidate 0288b84. I read the diff of `src`, `tests` and `README.md`, the full
  text of `llm_pass.py`, `llm_journal.py`, `second_stage.py`, `anthropic_provider.py`,
  `llm_bundle.py`, `render.py`, `reviewer.py`, `subagent_pass.py` and `demo.py`, parts of
  `report.py`, `splits.py` and `PREREGISTRATION.md`, the README and the two new test files.
- Seen early, not by choice: the session start showed five commit subjects (0288b84, 622461e,
  e53fc56, 56021e8, dd98c56). I listed the names in `reviews/` and `reviews/round-6/` and saw a
  `checks` folder in `reviews/round-7/`. I opened none of those files.
- The requirement reached me as the coordinator's summary of the owner's findings, not as the
  owner's own text.
- API behaviour comes from the SDK source (anthropic 2.25.0) and from a local copy of Anthropic's
  API reference. No request left the machine. Prices in the examples are the reference's 4 and 20
  USD per million tokens for Opus 5.5.
- Dollar figures are for dev seed 5 (1,927 test accounts) and a stub that reports 3,000 input
  tokens per call. Real token counts are unknown.

## Expected behaviour

Written before the diff was opened:

1. Every reply is on disk before the next thing that can fail. A crash loses at most the calls
   still running.
2. A restart asks only for what is missing. A torn last line costs only itself.
3. A restart with another model, prompt, data or setting is refused.
4. Two processes cannot both pay for one journal.
5. A refused, cut off or unreadable reply gets no score. Nothing is clamped.
6. Unscored accounts never take a review slot, and the reader is told how many there are.
7. Another model's answer is off by default, or kept out of the requested model's results.
8. Errors that will repeat stop the pass at once. So do repeated failures that cost money.
9. The cost shown is a real ceiling or is called an estimate.
10. A replaced reply stays on record and its cost is counted.
11. The prompt behind the headline table can be chosen, and the instructions choose it.
12. The API result has its own files and its own label.
13. Subagent output is byte-identical.
14. The README takes a newcomer from estimate to pilot to full pass without a costly mistake.

Points 1 to 5, 10, 12 and 13 hold. Points 6 to 9, 11 and 14 do not, or only in part.

## Findings (most severe first)

### Fix before the paid pass

1. **The README's paid commands run the wrong prompt for the headline table**
   (`README.md:260-264`, default at `llm_pass.py:211`). The headline reviewer uses "a prompt that
   names no abuse type" (`README.md:98-99`), which is v2, and the preregistration names `llm:v2`
   as primary (`PREREGISTRATION.md:611`). All three commands omit `--prompt-version`, so they run
   v1, which names the types.
   Failure: a reader follows steps 1 to 3 and pays for the full pass. `second_stage --reviewer
   api` then writes only `llm:v1` and says nothing. Getting the headline column needs a second
   full payment.
   Invariant: the documented path must produce the result it is offered for.
   Variants: the estimate line, the summary and the second stage's own output all leave out the
   prompt version, so nothing on screen shows the mistake. `README.md:271` calls v2 "the second
   prompt" without saying that the headline uses it.
   Fix: add `--prompt-version v2` to the three commands and one sentence saying why. Print the
   prompt version and the fallback setting on the estimate line (`llm_pass.py:280`).

2. **The pass never stops on failures that cost money** (`llm_pass.py:157-158`). Only status
   `error` counts toward the five in a row, and those calls are mostly free. A refused, truncated
   or malformed reply resets the count to 0.
   Failure: with a stub that always hits `max_tokens`, the pass made all 1,927 calls, scored 0
   accounts and exited 0. At the default cap that is 7.7M output tokens, about 154 USD for output
   alone. Always refused and always unreadable also made 1,927 calls each and exited 0.
   Invariant: a run of paid replies with no score must stop the pass as surely as a run of errors.
   Variants: all three statuses reproduce. So does stop reason `server_timeout`, which is filed as
   `malformed` and not asked again without `--retry-failed`. A pilot catches a fault that is there
   from the start, but not one that begins at account 300.
   Fix: also stop after 20 unscored replies in a row. I tried this on a scratch copy: the three
   cases stopped after 22 or 23 calls with exit 1, and the author's tests passed.

3. **Another model's scores are still published under the requested model's name**
   (`llm_pass.py:208-210`, `report.py:879` and `1038`). This is one of the owner's own findings.
   The journal and the bundle now count fallback answers, but the scores stay mixed in, fallbacks
   stay on by default, and the README commands leave them on.
   Failure: in a stub pass where another model answered 144 of 577 accounts, the report said
   "Model m, 432 test accounts" and never mentioned a fallback. The second stage ranked those
   scores as model m's. Only a count in its JSON shows it.
   Invariant: a score is reported under the model that gave it.
   Variants: the report's PR-AUC table, its cost row and the second-stage JSON all reproduce. With
   the real SDK and a realistic fallback reply, `served_by` and `fell_back` were read correctly,
   so the saved data is good enough to separate the scores later.
   Why now: the first call locks the setting. After a pilot with fallbacks on, `--no-fallbacks`
   is refused (exit 2).
   Fix: put `--no-fallbacks` in the README commands, or make it the default. A refusal is then
   recorded as `refused`.

4. **`max_tokens` cannot be raised after the first call, and 4,000 is a risky first choice**
   (`llm_pass.py:206` and `260`, `llm_journal.py:83-91`). According to the API reference, thinking
   cannot be turned off on Opus 5.5 and counts toward `max_tokens`. It also recommends about
   16,000 for calls that are not streamed.
   Failure: some replies are cut off in the full pass. `--retry-failed --max-tokens 8000` is
   refused (exit 2), and `--retry-failed` alone sends the same request with the same cap. The
   only ways out are to pay for all accounts again or to leave those accounts at the bottom of
   the ranking (`second_stage.py:282`), where an abusive one counts as a miss.
   Invariant: a paid pass must be able to finish without being paid for twice.
   Variants: `--effort` is locked in the same way. The pilot is a weak guard: if 2% of replies
   are cut off, 20 accounts show none 67% of the time, and at 5% it is 36%.
   Fix: add `--max-tokens 16000` to all three README commands. Unused room costs nothing. The SDK
   takes at most 21,333 without streaming. The "up to" estimate will rise about fourfold.

5. **A negative `--limit` pays for almost every account** (`llm_pass.py:205` and `239`). The value
   goes straight into a slice.
   Failure: `--limit -20 --yes` made 1,907 calls. A pilot of 20 was one typing slip away.
   Invariant: a limit can only make the pass smaller.
   Variants: `--limit 0 --yes` runs every account, which the help text does not say. `--workers`
   already has a check of this kind.
   Fix: refuse a negative limit and say in the help that 0 means all. Refusing 0 as well would
   break the author's `test_second_stage_reads_what_the_pass_wrote`, which uses it.

6. **The preregistration now states the wrong rule for this pass** (`PREREGISTRATION.md:511`). It
   says an unreadable line "scores 0.5, as in the API pass". The code now gives no score and ranks
   the account last. I found no amendment.
   Failure: a rule for scoring the published pass changes after the subagent results are known,
   and the record says otherwise.
   Invariant: the scoring rule is written down before the scores exist.
   Variants: the comment at `anthropic_provider.py:60` still says 0.5 too. In the comparison, the
   subagent column keeps 0.5 and the API column uses last place. `docs/FINDINGS.md` reports 0
   unreadable v2 replies and 1 v1 reply, so the effect on the old numbers is small.
   Fix: a dated amendment that names the prompt, the fallback setting, `max_tokens`, the effort
   and the rule for unscored accounts.

### Fix before anything is published

7. **The report hides failed replies, misstates tokens and can crash** (`report.py:875-884`,
   `1036-1039`, `1065`). `report.py` was not changed, but the bundles it reads were.
   Failure, crash: a pilot with 0 scored replies writes a bundle, and `_cost` then divides by
   zero, so the next `make demo` fails after its long run. The old code could not do this, because
   every reply got a score.
   Failure, wrong numbers: with 145 of 577 refused, the cost row showed 5,007 / 801 tokens per
   account. The true mean was 3,749 / 600. Tokens of every call are divided by scored accounts
   only.
   Failure, silence: the text never mentions refused accounts, a partial pass or fallbacks. It
   does say "no token counts in this pass" for a pass that has them.
   Invariant: a number shown for a pass says which accounts it covers.
   Variants: a complete pass in which every reply is refused is accepted by the second stage with
   exit 0, and its `llm:v1` column equals `random` in 12 of 12 cells. The PR-AUC table drops
   unscored accounts while the second stage ranks them last, so the two tables treat the same
   account differently.
   Fix: divide by `n_asked`, skip the row when it is 0, and print the scored, unscored and
   fallback counts plus "partial" when `complete` is false. Show the "no token counts" row only
   when the bundle has none.

8. **The second stage compares v1 with v2 even when their settings differ**
   (`second_stage.py:202-216`, `302-316`). It checks completeness and data, but not the rest.
   Failure: v1 with fallbacks, 4,000 tokens and default effort was accepted beside v2 without
   fallbacks, 900 tokens and low effort. The output has one `model` field and records none of
   those settings, so the gap looks like the effect of the prompt.
   Invariant: columns in one table differ only in what their names say.
   Variants: `max_tokens`, `effort` and `fallbacks` were tried together and all passed.
   Fix: refuse when the three differ, and copy them into the result.

### Can wait

9. **A failing print or write drops other replies that have already arrived**
   (`llm_pass.py:144-158`). An error message is printed before the reply is saved, and an
   exception there leaves the loop.
   Failure: with standard output gone (for example, a closed pipe) and one 529 error, 8 calls were
   sent and 5 saved, so 2 good replies were lost. With a file-size limit in place of a full disk,
   13 calls were sent and 10 saved. The next run repaired the torn line and asked for the rest.
   Invariant: save first, then do anything that can fail.
   Variants: both reproduce. The loss is bounded by about the number of workers.
   Fix: save every finished reply in the batch before printing.

10. **Ctrl-C can take a very long time, and a second Ctrl-C does nothing**
    (`llm_pass.py:111-115`, `anthropic_provider.py:24`). The client uses the SDK defaults: a
    600-second read timeout and 2 retries, so one hanging call can last 30 minutes. The SDK also
    waits as long as a `Retry-After` header says.
    Failure: with `Retry-After: 14`, the pass ended 27 seconds after Ctrl-C. The wait grows with
    the header. A user who gives up and kills the process loses the running replies.
    Invariant: the user can always stop the pass and knows what that costs.
    Variants: the 30 minutes come from the client's settings. I did not wait it out.
    Fix: restore the normal handler after the first Ctrl-C and say so in the message.

11. **The cost shown is not a ceiling, and the pilot projection is rough** (`llm_pass.py:277-284`,
    `173-182`). "Up to" uses four characters per token for input and one attempt per account.
    Failure: when the server cut off the first response for each of 4 accounts, the SDK sent 8
    requests and the journal counted 4. Fallback tokens are priced at the requested model's rate.
    On three dev seeds, prompts in a 20-account window averaged 0.68 to 1.50 times the true mean.
    Invariant: a figure called a limit is one.
    Variants: retried replies raise the projection too. After 30 of 60 accounts needed a second
    try, the mean rose from 3,000 to 4,500 input tokens, and no bundle field records the retries.
    Fix: say "about" instead of "up to", and tell the reader to set a spend limit in the Console.

12. **README step 1 stops with an error as shipped** (`README.md:258-260`). `config/prices.yaml`
    has no entry for `claude-opus-5-5`.
    Failure: exit 2, "No price for 'claude-opus-5-5'". Copying the example entry (1 and 5 USD)
    would give an estimate a quarter of the reference price.
    Invariant: the first documented command works, or the text says what to do first.
    Variants: any model but the two example entries.
    Fix: one line before step 1 telling the reader to add the model with its real prices.

13. **One account that always gets a 400 blocks the pass for good** (`llm_pass.py:44`, `85-86`).
    The comment assumes that the next call would fail in the same way.
    Failure: with one such account, five runs all exited 1, 15 of 60 accounts were saved and no
    bundle was written. The failure leaves no journal line, so the account is always asked first.
    Invariant: one bad account must not stop the others from finishing.
    Variants: only 400 was tried. I have no evidence that a real prompt here triggers it.
    Fix: none needed now. If it happens, print the account id.

## What held up

- **Subagent path:** the old and new code wrote identical bytes in 6 of 6 cases on real stage-1
  scores: no bundle, v1 only (model name with a slash), v2 only, both with missing scores, an
  empty bundle, and data not yet generated.
- **Resuming:** 4 of 4 passes broken up at random, with errors and 1 to 4 workers, ended with the
  same bundle bytes as an unbroken pass.
- **Spend cap:** a monthly cap arrives as a 429. The pass stopped after 8 failing accounts and 24
  free requests, with exit 1.
- **Broken replies:** an HTML page or cut-off JSON with status 200 stopped the pass with a
  traceback, and the other replies were saved.
- **Small pilots:** 760 windows of 1 to 20 accounts on four dev seeds produced no crash in the
  bundle step.
- **Side by side:** the API second stage writes its own file. The report's second-stage section
  reads only the subagent file and says so.

## Commands and results

Python was the main checkout's `.venv` with `PYTHONPATH` set to this worktree's `src`.
`triage_kit.__file__` pointed into this worktree. Probe scripts are in
`<scratch>/probes`.

| Command | Exit | Result |
|---|---|---|
| `pytest` on `test_llm_pass_resume`, `test_second_stage_reviewer`, `test_llm_pass`, `test_llm`, `test_second_stage`, `test_subagent_pass`, `test_no_real_client` | 0 | `81 passed in 21.66s` |
| `a_waste.py` (findings 2 and 5) | 0 | 1,927, 1,927, 1,927 and 1,907 calls |
| `b_server.py` (real SDK, 127.0.0.1, made-up key; findings 3, 10, 11) | 0 | 8 server behaviours |
| `c_diff.py` (subagent path, old against new) | 0 | 6 of 6 the same |
| `d_pilot.py` (small pilots) | 0 | 760 windows, 0 crashes |
| `e_down.py` (findings 3, 7, 8) | 0 | crash, wrong mean and mixed settings reproduced |
| `g_proj.py` (finding 11) | 0 | windows from 0.68 to 1.50 |
| `h_loss.py` (finding 9) | 0 | 10 of 13 and 5 of 8 saved |
| `i_resume.py` (findings 3, 4, 11, 13) | 0 | 4 of 4 resumed passes the same |
| `llm_pass --seed 5 --s 0.5 --n 1500 --model claude-opus-5-5` (finding 12) | 2 | `No price for 'claude-opus-5-5'` |
| Fixes for 2 and 5 on a scratch copy: `test_llm_pass_resume` in two parts, `test_llm_pass` | 0 | `31 passed`, `3 passed`, `4 passed` |

My first version of the fix for finding 5 also refused `--limit 0`. It failed one author test
(1 failed, 33 passed), so I narrowed it. For finding 7, the scratch copy held only a guard against
dividing by zero, and I did not run the report with it.

## Not checked

- The real API: real token counts, real refusal and cut-off rates, whether a refusal before any
  output is billed, and whether a spend-cap 429 carries a `Retry-After` header.
- Seed 9001 and the full report. I called the report's functions directly, with stand-in values
  for the rules and `gb+sim` columns.
- Whether removing a git worktree also removes its ignored files. `results/` is ignored
  (`.gitignore:9`), so the only copy of the paid replies would sit in whichever worktree ran the
  pass. Copy the journal somewhere safe before cleaning up.
- Loss on a power cut, and platforms without `fcntl`, where there is no lock.
