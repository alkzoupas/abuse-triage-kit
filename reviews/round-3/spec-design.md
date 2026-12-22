Adversarial design review, round 3, single-pass: no checkpoint, no reconciliation.

Use the adversarial-review skill in design mode (~/.agents/skills/adversarial-review/SKILL.md, readable even though it is outside the worktree). You are the only independent reader of this plan before the owner decides. The author is a different Claude model. There is no reviewer from another vendor, so look hard for assumptions that any Claude model would share, and prefer evidence you can compute over opinion.

## Target
docs/AMENDMENT-DRAFT-outlier-baseline.md in /Users/alkzoupas/code/abuse-triage-kit (branch alkzoupas/story34-takeover-feature, uncommitted file). Work in this checkout. Another worker is editing tests/test_takeover_feature.py. Ignore that file.

## Requirements
- The owner's words, 2026-12-22: "do a thorough review of the repo see if we can improve anything here in the design and implementation and get better results" (typos fixed). The coordinator then asked: "Should I fix the takeover bug, then draft the amendment for the outlier comparison on seed 9001 for your approval before running it?" The owner answered "do it".
- Coordinator's paraphrase of the need: the README's headline says an LLM second stage recovers unseen account takeover and card testing. Declare a fair, falsifiable comparison with a free outlier score, in a form where no choice is left open after the numbers are seen, and where the README ends up true whatever the result.
- The project's own rules for amendments are in PREREGISTRATION.md.

## Read
The target, PREREGISTRATION.md, README.md, docs/FINDINGS.md, src/triage_kit/eval/second_stage.py, src/triage_kit/eval/metrics.py, src/triage_kit/detectors/features.py, evidence/seed9001_s0.50_n5000/. The target cites reviews/round-2/REVIEW.md findings 1 and 2 and reviews/round-2/probes/ as the source of its dev-seed numbers. You may read those two findings and the probes to check the citations. Do not open the rest of reviews/, PROGRESS.md or commit messages.

## Questions the review must answer, beyond your own
1. Can the code as it stands carry out this plan exactly as written? Name every place where second_stage.py or metrics.py does something different from what the text says or leaves unsaid (bootstrap seeds, scorer order, ties, widening of a difference, clipping, missing scores, cached data).
2. Is the pass rule sound? Check by simulation how often the paired, widened interval is above 0 when the two second stages are truly equal, and how often it detects the gaps the text discusses, at n = 42 and n = 39. Correct the power section if it is wrong.
3. Is anything still open to choice after the results are seen?
4. Would each fixed README sentence be true and clear to a reader who knows nothing about the project, for each of the nine outcomes?
5. Is the comparison fair to both sides?
6. What is the single riskiest decision, and what would settle it?

## Constraints
- Source and docs are read-only. Write only reviews/round-3/anthropic-claude-opus-5-6-design.md. Scratch scripts and output go in your scratchpad or /tmp.
- Allowed: reading, arithmetic, simulation on made-up data, dev seeds 101 to 103 if you need them. Keep any one script to about a minute, and run independent ones in parallel.
- Forbidden: running any detector, outlier score or second-stage calculation on seed 9001 or any other eval seed, make demo, make confirm, any LLM call beyond yourself, commits, pushes, branch switches, starting other agents or subagents. The published numbers in evidence/second_stage.json may be read. Do not compute anything new from the saved LLM scores joined with labels.
- Drop anything you cannot back with a line reference or a computation. "No blocking findings" is a valid result.

## Acceptance
The review file in the skill's format, including "Context seen", then one worker_done with --outcome succeeded and --report-path, giving the verdict and the top finding. For each finding say whether it blocks (P1 or P2: it could lead to a wrong or misleading published result) or is smaller.
