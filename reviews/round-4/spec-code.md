Adversarial code review, round 4, single-pass: no checkpoint, no reconciliation.

Use the adversarial-review skill in code mode (~/.agents/skills/adversarial-review/SKILL.md, readable even though it is outside this worktree). The author is a different Claude model and there is no reviewer from another vendor, so prefer evidence you can run over opinion.

You are in your own worktree, made from commit 4d9febb. Stay in it. Do not open the main checkout except for its Python: this worktree has no .venv, so run everything as
  PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 /Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python ...
and check once that triage_kit.__file__ points into your worktree.

## Target
`git diff fa51d67 4d9febb -- src tests`: src/triage_kit/eval/outlier_second_stage.py (new), src/triage_kit/eval/second_stage.py (two optional arguments), tests/test_outlier_second_stage.py (new).

## Requirement
PREREGISTRATION.md, the amendment "2026-12-22: takeover feature fix, and two outlier scores as second stages" (from about line 750 to the end). The owner approved it and it is fixed. This code will make ONE run on seed 9001, and the README will print the sentences it returns. The run cannot be repeated after a bug: that would mean "no valid result". So the question is: is there anything in this code that would make that single run wrong, impossible, or different from what the amendment says?

## Look at
1. Every sentence of the amendment against the code: scores, columns, rows and order, budgets, seeds, replicates, widening, no clipping, verdict and precedence, README sentences word for word, the "fewer than 4" rule, overlap, what is recorded, what is also reported.
2. The guards and the write path: could a legitimate first run be refused or fail after computing? Could a failed run leave or print a seed 9001 number? What happens with NaN or None values, with ids that differ between data and saved scores, with -0.0, with a replicate that has no positives?
3. Data: does a freshly generated seed 9001 dataset give the same account ids as the saved LLM scores? You may compare ids and counts only, by generating the accounts, without any detector, score, label join or metric. Say exactly what you ran.
4. Do the tests prove what they claim?
5. Is anything reported in the amendment missing from the output file, so that it would need a second computation on seed 9001?

## Constraints
- Source is read-only. Write only reviews/round-4/anthropic-claude-opus-5-6-code.md in your worktree. Scratch goes in your scratchpad.
- Do not open PROGRESS.md, commit messages, docs/AMENDMENT-DRAFT-outlier-baseline.md or anything else in reviews/.
- Seeds 101 to 103 are allowed for anything. On seeds 9001 to 9009 nothing but the id comparison above: never call compute(), fit_stage1(), main() or any detector there, not even in part. No demo test, no make demo, no make confirm.
- Run independent checks at the same time and keep scripts to about a minute. Another worker is running tests on this machine.
- No commits, pushes, branch switches, other agents or subagents.
- For each finding: the invariant broken, neighbouring variants tried, and whether it blocks (it could make the single run wrong, impossible or misreported) or is smaller. "No blocking findings" is a valid result.

## Acceptance
The review file in the skill's format, including "Context seen", then one worker_done with --outcome succeeded and --report-path (absolute path), giving the verdict and the top finding.
