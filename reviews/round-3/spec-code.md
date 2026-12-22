Adversarial code review, round 3, single-pass: no checkpoint, no reconciliation.

Use the adversarial-review skill in code mode (~/.agents/skills/adversarial-review/SKILL.md, readable even though it is outside the worktree). The author is a different Claude model and there is no reviewer from another vendor, so prefer evidence you can run over opinion.

## Target
/Users/alkzoupas/code/abuse-triage-kit, branch alkzoupas/story34-takeover-feature. Base 5b2d1a3, candidate: the commit that `git rev-parse alkzoupas/story34-takeover-feature` names when you start. Get the change with `git diff 5b2d1a3 <candidate> -- src tests evidence`. Files: src/triage_kit/detectors/features.py, src/triage_kit/eval/oracle.py, tests/test_takeover_feature.py (new), evidence/seed9001_s0.50_n5000/README.md.

## Requirements
- The owner was asked "Should I fix the takeover bug [...]?" and answered "do it". The bug as it was described to them: "the 'new device, then account change' feature fires on 0 of 300 takeover accounts, because the attacker's failed logins already mark the device as known."
- The rule in src/triage_kit/detectors/rules.yaml says: "Login from a new device followed within an hour by a profile or payout change".
- The takeover mechanism is described in ATO_MECHANISM and build_ato in src/triage_kit/generator/families.py.
- Published results must not change. Detectors must not read labels or generator internals.

## Constraints
- Source is read-only. Write only reviews/round-3/anthropic-claude-opus-5-6-adversarial.md. Scratch goes in your scratchpad or /tmp.
- Do not open PROGRESS.md, commit messages, docs/AMENDMENT-DRAFT-outlier-baseline.md, or anything in reviews/ except this review's own output file.
- Allowed checks: `make lint`, `make typecheck`, and pytest with OMP_NUM_THREADS=2 and .venv/bin/python. The suite except the demo takes about 70 seconds. The demo test takes about 2.5 minutes and already ran green on this candidate, so skip it unless you have a reason. Dev seeds 101 to 103 are allowed. Run independent checks in parallel and keep scripts to about a minute.
- Forbidden: eval seeds 9001 to 9009, make demo, make confirm, commits, pushes, branch switches, other agents or subagents.
- For each finding, name the invariant broken and the neighbouring variants you tried. Say whether it blocks (P1 or P2: a real way to get wrong results within this change's purpose) or is smaller. "No blocking findings" is a valid result.
- Look at who else computes "new device" or "known device" anywhere in the repo, and at whether other features or oracle functions make the same kind of mistake, where a planted event hides the signal it should raise.

## Acceptance
The review file in the skill's format, including "Context seen", then one worker_done with --outcome succeeded and --report-path, giving the verdict and the top finding.
