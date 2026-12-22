Adversarial code review, round 6, single-pass: no checkpoint, no reconciliation.

Use the adversarial-review skill in code mode (~/.agents/skills/adversarial-review/SKILL.md, readable even though it is outside this worktree). You are the only independent reader of this code before a run that can be made once. The author is a different Claude model and there is no reviewer from another vendor, so prefer evidence you can compute over opinion.

You are in your own worktree. Stay in it. It has no .venv, so run Python as
  PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 /Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python ...
and check once that triage_kit.__file__ points into your worktree.

## Requirement
The last entry of PREREGISTRATION.md, "2026-12-22: harder data (exploratory)", approved by the project's owner. It is binding, and it cannot change now. Judge the code against that text, not against comments or tests.

## The change
git diff 8be04c3 HEAD -- src tests evidence
It adds a messy generator mode (generator/habits.py), a data check that has already passed (eval/check_b.py, evidence/harder_data/check_b.json), and the evaluation (eval/harder_data.py, eval/splits.py).

## The question that matters most
`python -m triage_kit.eval.harder_data` will run once on seeds 9101 to 9140. What in this code could make that run void, wrong, misleading or impossible to repeat honestly? A bug found afterwards costs a new amendment and new seeds. So look for:
1. Any difference between the entry and what is computed: habits, folds, queue, flags, ties, intervals, null control, both questions, README text.
2. Anything that lets a detector see a planted habit or abuse by an artefact: ids, order, timing, exact values, a random stream shared between accounts.
3. Leaks between training and test, and scores fitted on the wrong rows.
4. The guards: can the run start when it should not, fail to start when it should, stop half way, print a number and then fail, lose its result, or write it twice? Try them in a scratch clone with the calculation stubbed out.
5. Parallel runs: do worker count, thread count and job order change any number? The approved run uses 8 processes.
6. Check B: is the pass in evidence/ right for this code? Recompute what you can.
7. What will the reader need after the run that is not saved? It cannot be added later.
8. README text: build it for a range of made-up results and read it as an outsider.

## Constraints
- Write only reviews/round-6/anthropic-claude-opus-5-6-code.md in your worktree. Everything else is read-only. Scratch goes in your scratchpad.
- Messy data on dev seeds 101 to 103 is allowed. Do not suggest any change of setting, habit or threshold because of a dev result.
- Forbidden: seeds 9001 to 9009 and 9101 to 9140 in any form, tests/test_demo.py, make demo, make test, a bare pytest (it runs the demo test), LLM calls beyond yourself, commits, pushes, branch switches, other agents.
- Do not open the rest of reviews/, PROGRESS.md, docs/AMENDMENT-DRAFT-harder-data.md or commit messages.
- Keep scripts to about a minute and run independent ones at the same time.
- Drop anything you cannot back with a line reference or a computation. "No blocking findings" is a valid result. For each finding say whether it must be fixed before the run, and give the fix.

## Acceptance
The review file in the skill's format, including "Context seen" and the commands you ran with exit codes, then one worker_done with --outcome succeeded and --report-path (absolute path), giving the verdict and the top finding.
