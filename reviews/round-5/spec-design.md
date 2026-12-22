Adversarial design review, round 5, single-pass: no checkpoint, no reconciliation.

Use the adversarial-review skill in design mode (~/.agents/skills/adversarial-review/SKILL.md, readable even though it is outside this worktree). You are the only independent reader before the owner decides. The author is a different Claude model and there is no reviewer from another vendor, so look hard for assumptions any Claude model would share, and prefer evidence you can compute over opinion.

You are in your own worktree. Stay in it. It has no .venv, so run Python as
  PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 /Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python ...
and check once that triage_kit.__file__ points into your worktree.

## Target
docs/AMENDMENT-DRAFT-harder-data.md

## Requirements
- The owner's words, 2026-12-22: "do a thorough review of the repo see if we can improve anything here in the design and implementation and get better results" (typos fixed). Later the coordinator proposed "harder data", "because the current data flatters every detector, the LLM included. It starts with an amendment for you to approve, and nothing runs before that." The owner answered "do it".
- Coordinator's paraphrase: make a test on which a strong result would mean something. Benign people should sometimes look suspicious, a held-out type should really be unseen, and abuse types should compete for the same review slots. The plan must leave no choice open after the numbers are seen, and the README must end up true whatever the result.
- The project's own rules for amendments and generator changes are in PREREGISTRATION.md.

## Read
The target, PREREGISTRATION.md, README.md, src/triage_kit/generator/, src/triage_kit/eval/ (splits, second_stage, outlier_second_stage, oracle, metrics, run_eval), src/triage_kit/detectors/ (features, rules, feature_model, similarity). The target cites reviews/round-2/REVIEW.md findings 3, 5 and 6 and reviews/round-2/probes/folds_link_budget_mixed.py. You may read those to check the citations. Do not open the rest of reviews/, PROGRESS.md or commit messages.

## Questions the review must answer, beyond your own
1. Does the plan deliver what the owner needs? Would a detector that only spots large values still look strong on this data? Which habit is too easy, which has no usable cue, and does any habit make abuse and benign accounts impossible to tell apart in principle?
2. Is the relatives table right? Check each marker and each missing link against the generator code. Is "under 1 in 20" applied the same way everywhere, and does the table depend on one arguable marker?
3. Are the generator checks (section B) passable and meaningful? Compute what you can by arithmetic, from simulated quantities of single habits, and from standard data on dev seeds. Would check 2 pass or fail, for which type? With 35 columns, 6 types and 3 seeds, how often does check 3 fail by chance?
4. Are the two questions well posed? Simulate the rules for the bar and for the blind spot on made-up data with realistic counts and groups. How often is the bar more than one method, how often is a type "unclear", and how often is an answer wrong?
5. Is the null-control rule sound: 90 cells, alpha 0.05/90, two misses allowed or not?
6. Is anything still open to choice after the numbers are seen? Would every fixed README sentence be true and clear to an outsider, for each outcome?
7. Can the code be changed as listed, and is a silent failure missing from the list?
8. What is the single riskiest decision, and what would settle it? What could be cut without losing an answer? The draft is longer than it should be.

## Constraints
- Write only reviews/round-5/anthropic-claude-opus-5-6-design.md in your worktree. Everything else is read-only. Scratch goes in your scratchpad.
- Nothing may run on messy data before the owner approves. So do not implement the messy mode and do not run any detector on data with these habits. Allowed: arithmetic, drawing single habit quantities from the stated distributions, simulation on made-up scores, and standard data on dev seeds 101 to 103.
- Forbidden: seeds 9001 to 9009 and 9101 to 9103 in any form, demo test, make demo, make confirm, LLM calls beyond yourself, commits, pushes, branch switches, other agents or subagents.
- Keep scripts to about a minute and run independent ones at the same time.
- Drop anything you cannot back with a line reference or a computation. "No blocking findings" is a valid result. For each finding say whether it blocks (it could lead to a wrong, misleading or unusable result) or is smaller, and give the fix as exact text or an exact rule where you can.

## Acceptance
The review file in the skill's format, including "Context seen", then one worker_done with --outcome succeeded and --report-path (absolute path), giving the verdict and the top finding.
