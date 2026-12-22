Adversarial code review, round 7, single-pass: no checkpoint, no reconciliation.

Use the adversarial-review skill in code mode (~/.agents/skills/adversarial-review/SKILL.md, readable even though it is outside this worktree). The author is a different Claude model and there is no reviewer from another vendor, so prefer evidence you can compute over opinion.

You are in your own worktree. Stay in it. It has no .venv, so run Python as
  PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 <repo>/.venv/bin/python ...
and check once that triage_kit.__file__ points into your worktree. A Python with the real SDK (anthropic 2.25.0) is at <scratch>/sdkvenv/bin/python. Use it only against a server on 127.0.0.1 with a made-up key.

## Requirement
The project's owner asked for the API pass to be fixed before money is spent on it. The findings that led to it:
- It always uses prompt v1, which names the abuse types, and the second-stage script reads only subagent bundles. So an API pass cannot reproduce the headline table.
- It runs one call at a time and writes scores only at the end. A crash near account 1,900 loses every paid score.
- A missing or refused reply scores 0.5, above most benign accounts. A NaN score becomes 0.0, and 85 becomes 1.0. So failures can take review slots.
- Refusal fallbacks are on by default, so another model can answer, and its score was recorded under the requested model.
The published numbers and the saved subagent path must not change.
What the coordinator asked the author to build is one reading of that. It is in the README section "Plugging in a real LLM" and the docstrings of llm_pass.py, llm_journal.py and second_stage.py. If part of it is unsafe or wrong, that is a finding.

## The change
git diff 56021e8 HEAD -- src tests README.md

## The question that matters most
The next step is a paid pass over about 1,900 accounts, whose scores will be published. What in this code could waste money, lose a paid reply, or publish a wrong score or a wrong label for one? Look for:
1. Loss: any order of crash, kill, full disk, Ctrl-C, exception or error after a reply is received in which it is not saved, or is asked for and paid for again.
2. Waste: anything that sends calls that cannot succeed, sends them twice, or goes on when it should stop. Think about 1,900 calls at 4 workers under rate limits, a spend cap, a slow or hanging API, and an SDK that retries by itself.
3. Wrong scores: replies that are read wrongly, partly or as someone else's. Mixed settings or data in one bundle. A resumed pass that differs from an unbroken one.
4. Labels: which model answered, tokens, cost and projection, when a fallback ran, a retry replaced a reply or a pass was partial.
5. Downstream: second_stage --reviewer api and the report (report.py: _bundles, _cost) with a partial bundle, a v2 bundle, unscored accounts, a type with no scored account, and both reviewers' files side by side. Can a number be shown that a reader would take for something else?
6. The subagent path: is its output really unchanged, in every case the old code handled?
7. The README steps, read by someone who has never used the kit. Would they spend money by mistake, or misread the result?

## Constraints
- Write only reviews/round-7/anthropic-claude-opus-5-6-code.md in your worktree. Everything else is read-only. Scratch goes in your scratchpad.
- Forbidden: seeds 9001 to 9009 and 9101 to 9140 in any form, tests/test_demo.py, make demo, make test, a bare pytest (it runs the demo test), any request that leaves this machine, reading a real API key or sign-in, commits, pushes, branch switches, other agents.
- Do not open the rest of reviews/, PROGRESS.md or commit messages.
- Keep scripts to about a minute and run independent ones at the same time.
- Drop anything you cannot back with a line reference or a computation. "No blocking findings" is a valid result. For each finding say whether it must be fixed before the paid pass, and give the smallest fix. Do not propose new features.

## Acceptance
The review file in the skill's format, including "Context seen" and the commands you ran with exit codes, then one worker_done with --outcome succeeded and --report-path (absolute path), giving the verdict and the top finding.
