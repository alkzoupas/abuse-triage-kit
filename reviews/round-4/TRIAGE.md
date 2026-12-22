# Triage: round 4, code of the outlier second-stage comparison

The review found nothing blocking, and all four smaller findings were fixed before the run on seed 9001.

- Date: 2026-12-22. Coordinator: Claude Opus 5.6. Author: a Claude Sonnet 5.6 worker.
- Reviewer: a fresh Claude Opus 5.6 worker, effort medium, single-pass, in its own worktree.
- Candidate: `4d9febb` against `fa51d67`. Verdict: FIX-THEN-SHIP.
- The setup that replaces a second vendor is described in `reviews/round-3/TRIAGE.md`.

| # | Finding | Valid? | Action |
|---|---|---|---|
| 1 | The output leaves out the stage 1 tie flag, the difference from random and stage 2 precision. The first two could not be recovered later without using seed 9001 again | Yes | Fields added. They equal `cell_second_stage` in a test |
| 2 | Tests do not fix how the outlier scores are fitted and joined | Yes | Test added, account by account |
| 3 | Tests do not fix that the widened interval decides | Yes | Tests added |
| 4 | A missing file of old values is skipped without a message | Yes | The run now refuses to start |

The reviewer left one question open: whether the thread count changes the stage 1 fit. The coordinator
ran seed 102 with 1, 2 and 6 threads. The three output files were identical.

## Coordinator checks on the final code

- `reviews/round-3/checks/accept36.py`: a separate version of the calculation, written before the code was
  seen. It compares 2,160 values per seed on seeds 101, 102 and 103 with made-up LLM scores. No mismatch.
- `reviews/round-3/checks/mutants36.py`: 27 planted bugs, all caught. The first tests let three of the
  first 22 through, and the reviewer named more.
- The guards were tried in a throwaway clone with the calculation replaced by a stub.
