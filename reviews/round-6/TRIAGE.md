# Round 6 triage: code review of the harder-data evaluation

Code reviewed: `8be04c3..03c11aa`, written by Sonnet 5.6 workers. Reviewer: a fresh Opus 5.6 session in its own worktree. Verdict: FIX-THEN-SHIP. The review is `anthropic-claude-opus-5-6-code.md`, and its brief is `spec-code.md`. The eval seeds had not been used.

| finding | decision |
|---|---|
| 1. The result file does not save what took the flags, or the training counts | Accept, before the run. The README says that other abuse may have taken the flags, and nothing saved could show it |
| 2. Two overlapping runs both finish, and the second overwrites the first | Accept |
| 3. A late failure gives no way to find its cause | Accept: print file, function and line, never the message |
| 4. Check B's hash leaves out `rules.py` and `schema.py` | Accept as a separate guard. `check_b.py` stays as it is, because editing it would void its pass. Neither file has changed since the pass |
| 5. The README table does not say what its brackets are | Accept: a column label, no change to a fixed sentence |

## Checks by the coordinator

- `reference41.py` is a separate version of the calculation, committed before the build was seen. `accept41.py` compares the two: 1,719 values on dev seeds, largest difference 1.1e-16, and 400 made-up results with the same verdicts.
- `mutants41.py` plants 33 bugs in the evaluation and `mutants40.py` plants 22 in the generator and check B. The tests catch all of them. Three and two were missed at first, and each got a test.
- `accept40.py` compares the habits with the amendment's text: 0 problems. `standard_digests.py`: 11 of 11 standard datasets unchanged.
- The reviewer also wrote the calculation again and recomputed check B. Both matched.

## After the fixes

All five findings are closed. `accept41b.py` compares dev runs from before and after: 2,554 old values, 0 changed. It also checks the new flag records in 4,590 ways, with 0 bad. The full suite passed: 494 tests, in parts, with the demo. The reviewer has not read the fixes.

## Closing check

The same reviewer read the fixes, the result and the write-up at `dd98c56`. All five findings are closed, and nothing puts the run in doubt. It asked for six changes to `docs/FINDINGS.md`, because a reader could take the rules' win too widely. All six are applied. `check_closing_numbers.py` recomputes every new number, and all match. The coordinator added two sentences: on which types the rules do lead, and that these comparisons were picked after the result was known. The reviewer has not read those two.
