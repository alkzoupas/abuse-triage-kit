# PROGRESS

The working log of this project: stories, decisions, open questions and check results, kept as
the audit trail. For the results, read [README.md](README.md) and [docs/FINDINGS.md](docs/FINDINGS.md).

## Resume here (2026-12-22)

- **State:** stories 34 to 41 are on `main` (56021e8). The harder-data run on seeds 9101 to 9140 is done and
  published. Do not run it again.
- **Ready to merge, or merged if `main` holds it:** story 42, the API pass, on `alkzoupas/story42-api-pass`. It
  made no API call.
- **After that, proposed and not started:** LLM scores on the harder data, after a small pilot and a token
  estimate. The bar to beat there is the hand-written rules.
- **Before any paid pass:** an amendment the owner approves. It must state the prompt, the fallback setting, the
  token limit, the effort and the rule for unscored accounts, because `PREREGISTRATION.md` still says that an
  unreadable reply scores 0.5 in the API pass.
- **Environment:** `.venv` in the main checkout. The gitignored `results/` there is the only copy of the
  reviewer replies.

## Story 42: an API pass that is safe to spend money on (2026-12-22)

Outcome: a paid pass keeps every reply it paid for, can use the prompt behind the headline table, and never
turns a failed reply into a score.
Status: done on `alkzoupas/story42-api-pass`. Findings 7, 8 and 9 of `reviews/round-2/REVIEW.md`, and one
found while planning: with refusal fallbacks on, another model can answer, and its score was recorded under the
requested model. Built by a Sonnet 5.6 worker, reviewed by a fresh Opus 5.6 session (`reviews/round-7/`), checked
by the coordinator (Opus 5.6). The real API was never called, so token counts, refusal rates and billing are
unknown.

Acceptance criteria:
1. A pass killed at any point and started again asks for no account whose reply was saved.
2. `--prompt-version v2` works, and `second_stage` can read an API bundle.
3. A refused, cut-off, malformed or failed reply gets no score. It is counted, and it ranks last in a queue.
4. The bundle says which model answered, and how many replies came from a fallback model.
5. A resumed pass with other settings or other data is refused before any call.
6. The published numbers and the saved subagent path are unchanged.

| Criterion | Coordinator check | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| 1 to 5, and 6 for the subagent path | `reviews/round-7/checks/accept42.py`, 26 failures on the old code | 0 | 41 ok, 0 failed | PASS |
| 3 and 4 through the real SDK | `reviews/round-7/checks/real_sdk.py`, anthropic 2.25.0, a server on the same machine | 0 | 25 ok, 0 failed | PASS |
| 6, the report | `build_report` on the saved results, code at 56021e8 and now | 0 | same SHA-256 | PASS |
| The tests notice planted bugs | `reviews/round-7/checks/mutants42.py` | 0 | 66 of 66 caught, one after its script was repaired | PASS |
| Review | `reviews/round-7/`, FIX-THEN-SHIP | | 13 findings: 11 closed, 1 closed in part, 1 left for the amendment | PASS |
| Lint, types and full suite, in parts | `make lint`, `make typecheck`, `pytest` on all test files | 0 each | 147, 133, 93, 77, 103 and 1 passed | PASS |

## Stories 40 and 41: the harder data, built, run once and published (2026-12-22)

Outcome: detectors are tested on data where ordinary accounts do odd things, hidden types have no relative in
training, and all abuse shares one queue.
Status: done on `alkzoupas/story39-harder-data`. Built by Sonnet 5.6 workers, reviewed by a fresh Opus 5.6
session (`reviews/round-6/`), checked and run by the coordinator (Opus 5.6).

| Criterion | Coordinator check | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| Standard data unchanged | `reviews/round-5/checks/standard_digests.py` | 0 | 11 of 11 digests match | PASS |
| Habits match the amendment | `accept40.py`, dev seeds | 0 | 0 problems | PASS |
| The messy data passes its own check | `python -m triage_kit.eval.check_b`, once, at 29e1453 | 0 | all four checks pass, the revision is unused | PASS |
| The evaluation matches a separate version | `accept41.py` | 0 | 1,719 values, 400 made-up verdicts, 0 differ | PASS |
| The tests notice planted bugs | `mutants40.py`, `mutants41.py` | 0 | 22 of 22 and 33 of 33 caught | PASS |
| Lint, types and full suite, in parts | `make lint`, `make typecheck`, `pytest` on all test files | 0 each | 170, 122, 195, 6 and 1 passed | PASS |
| One run, from a clean tree | `python -m triage_kit.eval.harder_data` at 5789010 | 0 | 160 of 160 data sets, valid, committed unread (1bb3199) | PASS |
| Published numbers match the saved file | `reviews/round-6/check_published.py`, `recheck_result.py` | 0 | 75 rows, 0 missing. Same verdicts | PASS |

During the build a worker's test command also ran the demo test, which uses the old seeds 9001 to 9009 on
standard data. The worker stopped it and read none of its output.

## Story 39: harder data, amendment only (2026-12-22)

Outcome: an amendment the owner can approve or change, for data on which a strong result means something.
Status: done. The owner approved it on 2026-12-22, before any messy data existed or any eval seed was used.
Drafted by a Sonnet 5.6 worker. A fresh Opus 5.6 reviewer blocked the first version, then found the revision
approvable after eight exact edits, all applied (`reviews/round-5/`). The coordinator reproduced the main
numbers on standard dev data (`reviews/round-5/checks/`) and changed the unit from three pooled datasets
to 40 separate ones.

## Story 38: scraping caution and stale text (2026-12-22)

Outcome: the README says that the 73% for scraping is unusual, and no text says that batch independence
or the paired comparison is still to do.
Status: done and merged (6122746).

| Criterion | Command | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| The report points to the later batch check | `pytest tests/test_second_stage.py`, seen failing first | 1, then 0 in the full suite | `1 failed, 16 passed` before the change | PASS |
| The three-seed table matches the saved runs | a script against `results/seed900{1,2,3}_s0.50_n5000/metrics.json` | 0 | 6 rows, 0 bad | PASS |
| Lint, types and full suite, in parts | `make lint`, `make typecheck`, `pytest` on all test files | 0 each | 6, 63, 97, 75 and 1 passed | PASS |

## Story 34: failed logins no longer hide a takeover (2026-12-22)

Outcome: the takeover feature and the oracle recognise a login from a new device when failed
logins from that device came first. Found in the round 2 review (`reviews/round-2/REVIEW.md`).
Status: done on `alkzoupas/story34-takeover-feature`, fix in 2be9ee4. The code review found the fix
correct. Its documentation and test gaps are closed, and two older quirks wait (`reviews/round-3/TRIAGE.md`).
Built by a Sonnet 5.6 worker, checked by the coordinator (Opus 5.6). Published numbers are
unchanged and belong to commit 889d349 and earlier. The report was not rebuilt.

| Criterion | Coordinator check | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| Feature and oracle match a reference written before the fix | `reviews/round-3/checks/accept34.py`, seeds 101, 102, 103 | 0 | 0 mismatches in 4,000 random timelines per seed | PASS |
| Only the takeover column changes | same check, base 889d349 | 0 | one column changed on each seed | PASS |
| The feature fires on takeovers | same check | 0 | takeover 0% to 40%, 41%, 45%, benign unchanged (0.56%, 0.44%, 0.33%) | PASS |
| The new tests notice planted bugs | `reviews/round-3/checks/mutants.py` | 0 | 13 of 13 caught, including the reviewer's four survivors that were in scope | PASS |
| Independent code review | `reviews/round-3/anthropic-claude-opus-5-6-adversarial.md` | n/a | FIX-THEN-SHIP, documentation only. Findings 1 and 3 closed, except the dated amendment, which is Part A of the story 35 draft | PASS |
| Lint and types | `make lint`, `make typecheck` | 0, 0 | All checks passed! Success: no issues found in 37 source files | PASS |
| Full suite | `pytest --ignore=tests/test_demo.py` and `pytest tests/test_demo.py` | 0, 0 | 177 passed in 63.52s, 1 passed in 128.03s | PASS |

Known and unchanged: an owner who mistypes a password on a new device, logs in and changes their
profile within an hour now fires the feature. The oracle uses "under an hour", the feature "an hour
or less".

## Story 35: outlier baseline for the second stage, amendment draft (2026-12-22)

Outcome: a declared comparison of the LLM second stage with a free outlier score, ready for the owner
to approve or change. Draft: `docs/AMENDMENT-DRAFT-outlier-baseline.md`.
Status: redrafted after the round 3 design review (BLOCK, ten findings, `reviews/round-3/TRIAGE.md`).
The reviewer's closing check says APPROVABLE, and its two wording fixes are in. The owner approved it on
2026-12-22 ("do it"), and it is now in `PREREGISTRATION.md`. At that point the code for the seed 9001 run
did not exist, and no second stage or outlier score had run on seed 9001 since the fix. Correction: an earlier version of this entry said nothing had run on seed 9001.
The demo test scores every detector on the eval seeds in a temporary folder, so it did so with the fixed
feature. Nobody opened that output.

## Story 37: the outlier comparison was run and published (2026-12-22)

Outcome: "For one type only". The LLM is ahead of both free scores on account takeover. Card testing is
not shown. Both were the declared expectations.
Status: done on `alkzoupas/story34-takeover-feature`. Run once from 88a4ba1 with a clean tree. The raw
result was committed (b0e432a) before it was read. Written up by a Sonnet 5.6 worker.

| Criterion | Coordinator check | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| Final code reproduces the amendment's dev table | `outlier_second_stage --seed 101`, `102`, `103` at 88a4ba1 | 0, 0, 0 | 27 values equal to three decimals | PASS |
| One run on seed 9001 | `python -m triage_kit.eval.outlier_second_stage --seed 9001` | 0 | one file written, no repeat | PASS |
| Published numbers and fixed sentences match | `reviews/round-4/checks/check_published_numbers.py` | 0 | 433 checks, 0 bad | PASS |

Stage 1 gave the same recall and intervals as before the fix in all 12 cells. On dev seeds the fix changed
2, 1 and 1 of 12 cells, so that is ordinary. Only the rules' held-out takeover recall moved, 0.786 to 0.857.

Open for the owner: a second eval seed with new LLM scores would give card testing a firmer answer. The
rest of the round 2 list is in `reviews/round-2/REVIEW.md`.

## Story 36: code for the outlier comparison (2026-12-22)

Outcome: the comparison declared in the amendment of 2026-12-22 can be run once on seed 9001.
Status: built by a Sonnet 5.6 worker, reviewed (`reviews/round-4/TRIAGE.md`), used for the run in story 37.

| Criterion | Coordinator check | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| Same numbers as a separate version written before the code was seen | `reviews/round-3/checks/accept36.py`, seeds 101, 102, 103 | 0 | 2,160 values compared per seed, no mismatch | PASS |
| The tests notice planted bugs | `reviews/round-3/checks/mutants36.py` | 0 | 27 of 27 caught | PASS |
| Lint and types | `make lint`, `make typecheck` | 0, 0 | 68 files already formatted. Success: no issues found in 38 source files | PASS |
| Full suite, in four parts | `pytest` on all files of `tests/` | 0, 0, 0, 0 | 69, 96, 75 and 1 passed | PASS |
| Independent code review | `reviews/round-4/anthropic-claude-opus-5-6-code.md` | n/a | FIX-THEN-SHIP, nothing blocking, four findings closed | PASS |

## Story 33 integration phase 1 accepted

Outcome: combine the accepted research tip 8cfa4a2 with the accepted Story 27 BYO
input fix f571ca4 on the new story33-integrate-byo feature branch.
Status: verified uncommitted merge, accepted for this coordinator merge commit.
Git merged the progress log automatically. No conflict resolution or new code was needed.

| Criterion | Coordinator evidence | Exit | Result |
| --- | --- | --- | --- |
| Exact accepted BYO implementation, test and imported lock | /private/tmp/abuse-integration-phase1-coordinator.py, working tree and index compared with f571ca4 | 0 | PASS |
| Every inherited test and other research/source file preserved | Same independent byte audit | 0 | PASS |
| Progress merge contains exact Story 27 entry and all starting bytes | Same audit before this acceptance ledger | 0 | PASS |
| Correct uncommitted parents and unchanged existing refs/results | Same audit and merge-state review | 0 | PASS |
| Full combined project verification | OMP_NUM_THREADS=1 PYTHONPATH=src make check PY=/Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python | 0 | 150 passed in 190.16s (0:03:10) |
| Report prose and staged/working whitespace | Same coordinator audit and Git checks | 0 | PASS |

Coordinator summary:
ABUSE_PHASE1_COORDINATOR_BYTES_PASS: exact accepted BYO source/test/lock in worktree and index; every inherited test and historical file preserved; exact progress insertion; refs and uncommitted merge parents unchanged; original verification artifact untouched; prose/whitespace pass

Worker full check was separately observed as 150 passed in 267.59s (0:04:27), exit 0.
The first merge attempt exited 128 before starting because the sandbox could not create
external Git metadata. The authorized exact escalated command exited 0 and stopped before
committing. Both attempts and the corrected evidence-inventory error remain recorded in
results/story33-abuse-integration/phase1/INTEGRATION-PHASE1.md.
The coordinator audit captured the existing verifier's identical proposed artifact output
without overwriting it. This acceptance ledger is the only authored product change afterward.
The imported lock remains byte-identical to Story 27. No accepted test was altered.
No historical result, preregistration, README, base branch, model fit or paid call changed.
Next: merge accepted Story 28 in the same feature workspace after this green commit.

## Story 32 accepted exploratory paired result

Outcome: apply the exact released fixed-score procedure to the single frozen comparison.
Status: accepted result on this feature branch, pending this commit. The AP difference
interval contains zero. The ROC-AUC difference interval is above zero. Historical overlap
winners, hypotheses and confirmation verdicts remain unchanged.

AP difference: 0.016216353560939756, interval
[-0.0018348369615058286, 0.04441392246706547]. ROC-AUC difference:
0.023046660252886264, interval [0.00028288875351831233, 0.054193102974373124].
These are exploratory, unadjusted intervals conditional on the saved rounded scores.
Scope remains gb+sim2 minus gb, seed 9001, standard s=0.5 n=5000, in_family,
template_operator against benign. There are 34 positive accounts in 10 groups and
1712 benign accounts. All eleven other named comparisons remain blocked.

| Criterion | Coordinator evidence | Exit | Result |
| --- | --- | --- | --- |
| Fixed checkpoint, inputs, pairing and method | /private/tmp/story32-coordinator-final.py and complete protocol/runner review | 0 | PASS |
| Exactly two released API calls and finite outputs | Successful execution records and same independent audit | 0 | PASS |
| Independent points, all shared draws and percentile extraction | Same coordinator audit with independent sklearn calculations and RNG reconstruction | 0 | PASS |
| Original failure and unchanged guard preserved | Exact metadata-only runner comparison and failed-artifact hashes | 0 | PASS |
| Historical/source/test/input preservation | Same audit before this coordinator ledger update | 0 | All 326 inherited hashes and delivered artifacts preserved |
| Exact result document, prose, links and whitespace | Full document review and document checks | 0 | PASS |

Coordinator audit summary:
STORY32_COORDINATOR_FINAL_PASS: 326 inherited hashes and all delivered artifacts preserved; exact metadata-only runner difference and failed evidence intact; two fixed results independently match points, all 1000 saved shared draws per metric and linear quantiles; document values/prose pass; AP interval contains zero and ROC interval is above zero; no paired API rerun

The first execution exited 1 before either API call because optional platform metadata
opened /dev/null read/write. The runner's own output-directory assertion rejected it.
The authorized new runner copy changed only that metadata probe to os.uname fields,
omitting nodename. Its identical write guard remained active. The new execution exited 0.
Both runner versions, failed evidence and successful arrays remain preserved.

The recent required full check remains unchanged-input evidence, exit 0:
145 passed in 186.65s (0:03:06). No source, tests, configuration or dependencies changed.
The suite was not repeated after the analysis. The independent audit called no paired API.
This acceptance adds only the new result document and this coordinator ledger afterward.
The original execution-checkpoint progress bytes remain available in 07af63d:PROGRESS.md.
Ten positive groups, six-decimal scores and unproven original generation commits limit
interpretation. No equality, general superiority or replacement historical verdict follows.
No further analysis, detector run or paid reviewer pass is authorized by this result.

## Story 31 accepted paired-analysis preflight

Outcome: commit the approved exploratory amendment and freeze the one comparison with
complete saved inputs before calculating any paired interval. Status: accepted on the
story30-readme-comparisons feature branch, pending this commit. No new evaluation metric,
interval or outcome was calculated. Historical results and original input files are unchanged.

| Criterion | Coordinator evidence | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| Exact approved amendment and original bytes | Complete diff review and /private/tmp/story31-coordinator-check.py | 0 | Original preregistration prefix and historical draft preserved | PASS |
| Frozen comparison and blocked exclusions | Same reviewed validation and coordinator check | 0 | One comparison, eleven blocked rows, fixed bootstrap choices | PASS |
| Input/source hashes and pairing | Same read-only check | 0 | Five input and five source hashes, ordered identifiers and class units match | PASS |
| Exploratory and conditional-score limits | Complete protocol/API review | review | Rounded saved scores, provenance limits and unadjusted per-metric intervals disclosed | PASS |
| Preserve inherited source/tests/locks/results | Same coordinator check before this progress update | 0 | Every other inherited file matches 47655f6, original manifest untouched | PASS |
| Authored prose, links and whitespace | Same coordinator check | 0 | STORY31_COORDINATOR_PREFLIGHT_PASS | PASS |
| Required full project check | OMP_NUM_THREADS=1 PYTHONPATH=src make check PY=/Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python | 0 | 145 passed in 186.65s (0:03:06) | PASS |

The sandboxed coordinator check exited 2 at mypy. Its diagnostic traceback identified
SQLite cache access failure. The exact escalated full check passed with no warning summary.
The worker recovered its original full check after quota interruption without rerunning it,
exit 0: 145 passed, 1 warning in 401.80s (0:06:41). Those are separate observed commands.
The coordinator validator captured the worker's identical manifest output without overwriting
the original artifact. It called no metric API. The immutable input hashes and exact method
are recorded in docs/PAIRED-ANALYSIS-PROTOCOL.md. Further calculation requires the separate
coordinator analysis release, limited to those two metrics on that one saved comparison.

## Story 30 accepted README comparison-rule clarification

Outcome: README explains the endpoint-inclusive original interval-overlap rule, plain
and widened calls, and the accepted fixed-score paired API without changing published numbers.
Status: accepted on the story30-readme-comparisons feature branch, pending this commit.
No paired analysis was applied. Source, tests, locks and all historical results stayed fixed.

| Criterion | Coordinator evidence | Exit | Summary | Result |
| --- | --- | --- | --- | --- |
| Match original rule and paired API | Complete README diff/source/preregistration review | review | Endpoint overlap, first-minus-second, AP plain draws, corrected ROC and fixed-score limits match code | PASS |
| Preserve published material | Reviewed and reran results/story30-readme-evidence/check.py | 0 | PASS: README bytes outside the two explanatory spans match base 9e70620 | PASS |
| Preserve interpretation/history | Complete authored prose and original text review | review | No equality or new paired-result claim | PASS |
| Links, authored prose and whitespace | Same document checker | 0 | Story 30 document checks: PASS | PASS |
| Required full project check | OMP_NUM_THREADS=1 PYTHONPATH=src make check PY=/Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python | 0 | 145 passed in 183.32s (0:03:03) | PASS |
| Preserve other inherited files | Same checker, before coordinator progress update | 0 | PASS: every inherited file except README is byte-preserved and new evidence is ignored | PASS |

The document checker first failed on a sandbox evidence-file write, then the exact
escalated rerun passed. No hook was bypassed. Worker full checks were separately recorded
as 145 passed, 1 warning in 408.83s (0:06:48). Coordinator full check had no warning summary.
All original failed/interrupted historical checks remain in their ledgers.
Evidence is retained under ignored results/story30-readme-evidence/.
Next: declare the owner-approved exact paired-analysis scope and fixed-score input inventory.
The dated amendment must be reviewed and committed before computing new paired intervals.

## Stories
- [x] 27 Malformed BYO input errors (2026-12-02), alkzoupas/story27-byo-input-errors branch.
  Outcome: malformed CSV/JSONL records produce CLI input errors before training or output.
  Acceptance: surplus CSV value on line 2; JSONL array/null on line 3 after a blank line;
  error names file, physical line and reason; training sentinel untouched; output absent;
  valid examples preserved; full make check passes.
  Status: coordinator accepted after diff review and full check; included in this commit.
  Dispatch ctx_d8f8427647da. Existing tests/test_byo.py unchanged.
  Decision: validate shape centrally in _rows through BYOError; preserve unrelated exceptions.
  Evidence ledger (coordinator run; exact shared-venv command in orchestration STATE.md):
  | Criterion | Check | Exit | Summary | Result |
  | --- | --- | --- | --- | --- |
  | CSV surplus, JSONL array/null, physical line and error text | New parameterized malformed-record CLI test, full make check | 0 | 143 passed in 205.15s (0:03:25) | PASS |
  | No training or output on input errors | Training sentinel and absent-output assertions, full make check | 0 | 143 passed in 205.15s (0:03:25) | PASS |
  | Valid CSV/JSONL and existing BYO examples | New valid-record cases and unchanged test_byo.py, full make check | 0 | 143 passed in 205.15s (0:03:25) | PASS |
  | Lint, formatting, typing and full suite | OMP_NUM_THREADS=1 PYTHONPATH=src make check, PY set to shared venv | 0 | All checks passed!; 62 files already formatted; Success: no issues found in 37 source files; 143 passed in 205.15s (0:03:25) | PASS |
- [x] 28 Reject empty rule conjunctions (2026-12-02), alkzoupas/story28-empty-conjunctions branch.
  Outcome: empty all-list cannot accidentally match every account.
  Acceptance: RuleError names rule and missing condition; two-condition truth cases;
  existing single and bundled rules unchanged; full make check passes.
  Status: accepted by coordinator; included in this commit. Dispatch ctx_a29238f4038c.
  Decision: reject empty parsed conditions at load time; valid evaluation and scoring unchanged.
  Evidence ledger (2026-12-02; exact command with local venv path in orchestration STATE.md):
  | Criterion | Check | Exit | Summary | Result |
  | --- | --- | --- | --- | --- |
  | Empty all rejected with rule ID and condition error | New empty-rule test, full make check | 0 | 145 passed in 202.34s (0:03:22) | PASS |
  | Both conditions required | Four known-answer conjunction cases, full make check | 0 | 145 passed in 202.34s (0:03:22) | PASS |
  | Existing single and bundled rules unchanged | Existing test_rules.py unchanged; single-score cases; full suite | 0 | 145 passed in 202.34s (0:03:22) | PASS |
  | Lint, formatting, typing and full suite | OMP_NUM_THREADS=1 PYTHONPATH=src make check, PY set to shared venv | 0 | All checks passed!; 62 files already formatted; Success: no issues found in 37 source files; 145 passed in 202.34s (0:03:22) | PASS |
- [x] 29 Require historical preregistration anchors (2026-12-02), alkzoupas/story29-prereg-anchors branch.
  Outcome: missing expected anchor paths or first-commit lookups fail CI clearly.
  Acceptance: path-specific failures; existing complete-history, distinct-commit and ancestry
  checks preserved; synthetic failure cases do not change real Git history; full make check passes.
  Status: coordinator accepted after full diff review and verification; included in this commit.
  Dispatch ctx_1d7b1c36715a. Both historical skips became strict assertions.
  Decision: isolate failure cases with temporary paths and mocked lookups, preserving real history.
  Evidence ledger (2026-12-02; exact local-venv command in orchestration STATE.md):
  | Criterion | Check | Exit | Summary | Result |
  | --- | --- | --- | --- | --- |
  | Missing paths fail naming either anchor | New parameterized missing-path cases, full make check | 0 | 142 passed in 201.66s (0:03:21) | PASS |
  | Empty history fails naming either anchor | New parameterized empty-history cases, full make check | 0 | 142 passed in 201.66s (0:03:21) | PASS |
  | Existing complete-history, preregistration, distinct-commit and ancestry assertions preserved | Coordinator diff review and original tests in full suite | 0 | 142 passed in 201.66s (0:03:21) | PASS |
  | No real paths or history altered by regressions | Coordinator fixture review | n/a | Only temporary paths and patched lookups | PASS |
  | Lint, formatting, typing and full suite | OMP_NUM_THREADS=1 PYTHONPATH=src make check, PY set to shared venv | 0 | All checks passed!; 62 files already formatted; Success: no issues found in 37 source files; 142 passed in 201.66s (0:03:21) | PASS |
- [x] 1 Skeleton (pyproject, Makefile, CI, MIT) · [x] 2 Schema (dataclasses + JSON Schema)
- [x] 3 Generator: benign + 6 families, knob s, truth/ kept separate
- [x] 4 Oracle (eval/oracle.py). Dev 101: oracle AP = 1.0 all families at s=1, ~base rate at s=0
- [x] 5 Splits: time-ordered 60/40 by unit (account, or group), in_family + 3 held-out folds
- [x] PREREGISTRATION.md committed before any detector / eval entry point (machine-checked)
- [x] 6a rules + features + template_sim · [x] 6b lr/gb ± sim · [x] 6c LLM reviewer (mock + stub-tested Anthropic)
- [x] 7 Evaluation: run_eval.py (84-cell grid), metrics + bootstrap + cost (known-answer tests), llm_pass CLI
- [x] 8 Report + `make demo` (eval seeds; 3m33s here); all required sections; disclosure of eval re-run
- [x] 9 BYO adapter + docs/byo-events.md + examples/byo
- [x] 10 README (numbers copied from report at commit 4c8dce0)
- [x] 11 Owner follow-ups (post-hoc, dated amendments): few-cluster CI widening (Q3), tie-aware null
  PR-AUC + degenerate flag (Q2), template_sim_v2 + lr/gb+sim2 (Q1). Eval seeds run a 3rd time, disclosed.
- [x] 12 Post-hoc s=0.25 level + signal-strength sweep section (amendment declared before the run).
- [x] 13 Owner-approved generator addition: template_mode="cross_only" (default output byte-identical,
  digest checked). Result: gb 0.993 without similarity; expectations (a),(b) MISS, (c) hit.
- [x] 14 Owner-approved generator addition: template_mode="ordinary" (scripts of login/search/view
  only; earlier modes byte-identical, digest checked). Dev acceptance check failed as declared
  (oracle 0.144), one revision (uniform targets), narrow miss (oracle 0.899, login ROC 0.665), logged.
  Result: gb 0.010 (a hit), gb+sim2 +0.001 (b MISS), v2 vs v1 (c MISS), oracle 0.570 (d MISS).
- [x] 15 Post-hoc similarity v3 (rare ordered view pairs + queries, shared counts, top-3) + lr/gb+sim3.
  Dev 101 ordinary, feature alone PR: v2 0.032, v3 0.635. Eval 9001 ordinary in-family: gb+sim3 0.607
  vs gb 0.010 (a, b hit); held-out no gain; standard s=0.5 +0.038 (d hit); null 1/132 strict miss
  (lr+sim3 card_testing, CI just below null PR-AUC) -> (c) MISS. Seventh eval-seed run, disclosed.
- [x] 16 Frozen v3 confirmation, fresh seeds 9004-9006 (`make confirm`, commit b524623, 13m08s).
  NOT CONFIRMED: ordinary in-family gain +0.504 / +0.055 / +0.691 (9005 < 0.10). (b), (c), (e) hit.
  (d) MISS: seed 9006 null 2/132 Bonferroni misses (gb, gb+sim on scraping in-family; borderline,
  pre-registered detectors). Nothing fixed or re-run, per the amendment.
- [x] 17 Second frozen v3 confirmation: seeds 9007-9009 at 20,000 accounts (~49 test template groups
  each), `make confirm-large`, commit 6dfa5fd, 38m50s. CONFIRMED: gains +0.498 / +0.376 / +0.371.
  (b), (c) hit. (d) MISS: seed 9008 null 5/132 Bonferroni misses (lr x4 variants on scraping
  heldout_2, gb+sim2 on ato; all borderline, none template). Nothing fixed or re-run.
- [x] 18 Widening check at 20,000 accounts (dev 101-103, s=0, decision rule fixed in advance): ADEQUATE.
  Pooled uncorrected 95% misses vs the right null: PR-AUC 3.6%, ROC 3.5% (5,000: 6.7%, 3.5%);
  0 Bonferroni misses on all three dev seeds at 20k. Confirmation-seed misses: 5 of 7 contain their
  null PR-AUC (base-rate reference artefact), 2 marginal. Also fixed: confirmation sections' count of
  cells excluding the null PR-AUC (was strict-only, showed 0 where it was 2).
- [x] 19 Null control's primary PR-AUC reference is now the null PR-AUC (owner-approved, amendment);
  pre-registered base-rate test kept, shown, and still scores H1 and the confirmations' (d). Re-scored
  existing null runs, primary / pre-registered fails: 9001 1/0 (lr+sim3 card_testing, below chance),
  9004 0/0, 9005 0/0, 9006 0/2, 9007 0/0, 9008 2/5, 9009 0/0.
- [x] 20 Exploratory LLM pass with Claude Code subagents (no API key in the environment; owner-requested,
  declared before scoring). 41 fresh general-purpose subagents (claude-opus-5-5), ~47 accounts each,
  group members split across batches; each may only Read its batch and Write its reply. Seed 9001
  s=0.5, 1,922/1,922 scored, 0 unparsed, ~8M subagent tokens. PR-AUC: ato 0.988, card 0.951,
  scraping 0.962, template 0.868, promo 0.809, ring 0.581. H6 ranking part MISS (ring weakest).
  Also fixed: the report's Real LLM pass table read metrics nothing computed (now computed when a
  bundle is written, for the API pass too).
- [x] 21 Second-stage recall (owner-requested, amendment 2026-11-09; branch claude/repo-review-linkedin-04cea0).
  Outcome: the report shows what an LLM reviewer adds after `gb+sim` flags its top 50, in-family and
  held out, for a generic prompt (v2, primary) and the type-naming prompt (v1), against random,
  rules-all-on and more-stage-1. Acceptance: tests/test_second_stage.py (known-answer two-stage
  recall, tie rule, random expectation, bootstrap determinism), tests/test_llm.py (v2 prompt names
  no abuse type; v1 byte-identical), tests/test_demo.py (report section appears when both bundles
  exist). Status: done 2026-11-11.
  Result (seed 9001 s=0.5, claude-opus-5-5 subagents, v2 1,922/1,922 parsed, v1 1 unparsed):
  held out, llm:v2 added recall ato 0.879, card 0.718, ring 0.263, scraping 0.231, promo 0.120,
  template 0.118. Expectations: (a) HIT 4/6 (criterion), (b) MISS 3/6, (c) HIT 5/6 (largest v1
  gain 0.023, two ties), (d) HIT 6/6, (e) MISS (template_operator smallest, not review_ring).
  Procedure change 2026-11-11 for the last 15 batches (paged reads in one message, waves of 3):
  about 0.4M input-side tokens per reviewer against about 0.8M before. Results are not committed.
  Last check: `make check` exit 0, 124 passed.
- [x] 22 Fixes from the round-1 design review (Codex gpt-6.1-sol, `reviews/round-1/`, verdict
  FIX-THEN-SHIP; owner asked for all four; branch claude/story22-review-fixes).
  Outcome: the report, README, code docstrings and pre-registration describe the second stage as
  what it is: a retrospective calculation on fixed full-test scores (1), with intervals
  conditional on those scores (2), a fractional tie rule that is a surrogate when stage 1 ties at
  its budget (3), and stage-2 precision shown beside added recall (4). No number changed.
  Acceptance (tests/test_second_stage.py): test_report_describes_a_retrospective_calculation_on_full_test_scores,
  test_report_says_what_the_intervals_are_conditional_on,
  test_fractional_stage_one_tie_is_a_surrogate_not_the_sequential_expectation (documents the
  limit; passed before the change), test_cell_records_whether_stage_one_ties_at_the_budget,
  test_report_states_the_tie_rule_as_a_surrogate_and_whether_stage_one_tied,
  test_report_shows_stage_two_precision_beside_added_recall. Five of six failed first.
  `second_stage.json` regenerated for the new `stage1_boundary_tie` field: false in all 12
  cells, every other value identical to the previous file. Status: done in `db772cb`, merged
  to `main` as `1a917f4` (PR #5).
  Not done: the tie implementation is unchanged (surrogate kept, as the review allowed); no
  survivor-only pass; the old "needs no training data" README sentence still stands with its
  dated correction (the reviewer's low-priority remark, not one of the four fixes).
- [x] 23 Batch-independence check (owner said go 2026-11-12 after reading the earlier posts;
  amendment 2026-11-12; branch claude/story23-batch-independence, off story 24).
  Outcome: a measured answer to how much `llm:v2` scores, and the held-out added recall built on
  them, move when the deciding accounts are scored among different batch-mates, shown beside the
  story 21 result with a rerun-noise floor.
  Acceptance (tests/test_batch_check.py): test_pool_holds_every_surviving_family_account_and_fills_with_top_benign,
  test_pool_is_deterministic_and_breaks_score_ties_by_seed,
  test_pool_recall_with_original_scores_reproduces_full_ranking_recall,
  test_pool_recall_ranks_accounts_outside_the_pool_last,
  test_score_changes_known_answer, test_verdict_three_outcomes,
  test_collect_refuses_when_a_reply_is_missing; then, with results,
  test_report_shows_batch_check_beside_second_stage.
  Status: run and collected 2026-11-12 on branch `claude/story23-batch-independence` (7 reviewers,
  all `claude-opus-5-5`, no reply missing). Verdict by the fixed criterion: **supported**. Added
  recall, original to rebatched: ato 0.879 to 0.860, review_ring 0.263 to 0.316, promo_abuse 0.120
  to 0.139, scraping 0.231 and card_testing 0.718 unchanged, template_operator 0.118 to 0.147
  (largest change 0.053, limit 0.10). Scores did move: benign mean change -0.090, 34% moved by
  more than 0.1; family -0.037, 14%; unchanged rerun (76 accounts) 1% moved, mean absolute 0.014.
  Result file `results/seed9001_s0.50_n5000/batch_check.json` (gitignored, like all results);
  README caveat updated. `report/index.html` rebuilt at `3d88167` with `build_report` (gitignored).
- [x] 24 Pre-publication housekeeping (owner said go, 2026-11-12; branch claude/story24-prepublish).
  Outcome: the tree can be made public without dead references, future dates or private paths.
  Acceptance (document checks, no new tests): (1) `reviews/round-1/` is tracked, so the pointer in
  PREREGISTRATION.md resolves; (2) no date later than 2026-11-12 in PROGRESS.md or
  `reviews/round-1/TRIAGE.md`; (3) `gitleaks git` over the history and `gitleaks dir` over the tree
  report no leaks; (4) no absolute home path in a tracked file; (5) stories 23 and Q13 read as
  open; (6) `make check` exit 0. Changes: `reviews/`, `.gitignore` (ignores `/graft/`) and
  `.ignore` committed; the dates that were two days in the future corrected to 2026-11-11 (commit dates of `173b457`
  and the review files); the reviewer's scratch script `audit_openai.py` now finds the repo root
  from its own location (it had an absolute checkout path; rerun after the edit: exit 0, same summary line as the review records).
  Not done: local `main` was not synced (the git guard leaves pulls on `main` to the owner);
  repo visibility is unchanged (private).
- [x] 25 Public tidy (owner said go, 2026-11-13; branch claude/story25-public-tidy).
  Outcome: a visitor gets the main result, who did what and the limits from the first screen of
  the README, and can check the LLM numbers from tracked files.
  Acceptance (document checks, no new tests): (1) `evidence/seed9001_s0.50_n5000/` holds the two
  score bundles, `second_stage.json` and `batch_check.json`, byte-identical to `results/`; (2) every
  figure in the README's results table equals the value in the tracked `second_stage.json`;
  (3) the long findings moved unchanged to `docs/FINDINGS.md` and every relative link in README,
  FINDINGS and the evidence note resolves; (4) `gitleaks` over history and tree reports no leaks and
  no tracked file has an absolute home path; (5) `make check` exit 0.
  Not done: history not rewritten (it carries the pre-registration order and the cited commit
  hashes); reviewer replies (about 20 MB of rationales) stay untracked; visibility is the owner's.
- [ ] 26 Paired bootstrap for detector differences (code only, not yet applied to results).
  Outcome: compare AP or ROC-AUC on the same accounts using shared stratified cluster draws.
  Acceptance: `tests/test_paired_bootstrap.py` checks identical scores, a perfect versus reversed
  ranking, determinism, and narrower intervals for correlated scores. AP uses plain draws;
  ROC uses the existing continuity correction. Intervals are conditional on fixed scores.
  Status: implementation for coordinator review; no eval-seed analysis authorized.
- Headline (seed 9001, commit af90a8e): null 0/108; winner calls 8/12 (pre-reg CIs), 7/12 (widened);
  H4 MISS, H5 MISS; gb+sim2 vs gb on template: +0.016 at s=0.5, -0.002 at s=0.25 (expectation MISS).

## Null-control failures and fixes (stop rule)
- #1 dev 101 s=0: review_ring cells had 0 test positives. Cause: groups timed by EARLIEST member,
  so at s=0 every group fell into train. Fix: time a group by its lowest-id member. Bootstrap now
  returns NaN (not 0) when a class is missing; null test asserts every cell has positives.
- #2 dev 101 s=0: rules ROC Bonferroni CI < 0.5 in 5 cells. Cause: percentile bootstrap cannot
  vary a class where no member fired (0/21 abuse vs 3% benign is likely under the null). Fix:
  continuity correction (2 pseudo-units per class) for ROC-AUC only. Calibrated on dev
  101-103 at s=0 (numbers in PREREGISTRATION.md AMENDMENTS): 0 Bonferroni misses on all seeds.
- #3 EVAL 9001 s=0 (first make demo): 4/84 cells failed. Cause (confirmed on dev 101/102): whole
  groups at s=0 hold independently-aged members, so test group members were 10-14 days older than
  benign test accounts. Fix: exclude group members on the far side of the cutoff. Eval re-run once.
- After #3, dev 101: 0, dev 102: 0, dev 103: 1 borderline miss (12-group cell; hash mock also 0.41).
- No fix touched the generator or a detector. All logged as dated prereg amendments.
- Generator changes after detectors existed: only #13 and #14 (owner-approved, opt-in, earlier modes byte-identical).

## Decisions
- Knob s scales every mechanism (Binomial(n,s), Poisson(r*s), prob ~ s, lerp of created_at); at s=0 nothing is added or removed.
- 30 groups per coordinated family per 5,000 accounts (raised from 20 before any detector existed). Health floor 12.
- Train fraction 0.6 so coordinated test cells get ~6-14 groups; held-out folds share in_family's test accounts.
- Eval seed 9001 group counts (structure only) were printed once while choosing the split fraction; no metrics.
- Generator change (precomputed CDF, perf) happened before any detector existed.
- Rules use a generic disposable-email substring heuristic and no IP-range knowledge (avoid encoding generator vocab).
- Anthropic provider: default model claude-opus-5-5, server-side refusal fallbacks on (`--no-fallbacks`); refusal -> 0.5.
- Prompt avoids family names so the leakage guard can forbid them outright.
- `report.py` exempt from line length only (HTML templates).
- BYO: feature model is trained on synthetic dev-seed data; output is a ranking, documented as such.

## Questions for owner
- Q1-Q3 answered by owner (v2 feature, better null reference, few-cluster correction); done.
- Q4 answered (add s=0.25): done; v2 still adds nothing there (-0.002).
- Q5 answered (cross-only mode): done. It did not isolate the cross-account channel: script steps are
  unusual per account (dev 101: reviews without purchase ROC 0.915, listing creation 0.889).
- Q6 answered (ordinary-action scripts): done. Per-account signal gone, but v1 and v2 find nothing either.
  Diagnosis (dev 101, post-run): sim2 alone ROC 0.447; best crew-mate Jaccard 0.032 < best benign 0.042,
  because one ~10-event replay is diluted by ~100 benign tokens.
- Q7 answered (v3): done. Finds ordinary-script crews in-family (0.607), not held out.
- Q8 answered (confirm on 9004-9006): done, v3 not confirmed (one seed of three below +0.10).
- Q9 answered (diagnose 9005, now a dev seed): v3 tracks script length (Spearman 0.68-0.77); scripts
  >= 9 views ROC 0.93-0.96, <= 6 views 0.64-0.66, same on all three seeds. 9005 drew short scripts
  (median 7 views). Benign noise floor ~1.8 shared rare view pairs; queries contribute nothing.
- Q10 answered (option 2, more template groups): done, v3 confirmed at 20,000 accounts per seed.
- Q11 answered (check widening on dev seeds at 20k): widening adequate, see story 18.
- Q12 answered (switch to null PR-AUC): done, story 19. The primary eval seed now shows FAIL on one
  below-chance cell; reported as is.
- Q13 OPEN, NOT DONE. The subagent pass is batched and inside Claude Code. An API pass (one
  account per call, real token counts) would test H6 properly and give a cost; it needs an
  ANTHROPIC_API_KEY in the environment's settings. Until then there is no cost figure.

## Resume notes of 2026-11-13 (superseded by the top of this file)
- **State:** stories 1 to 25 are done. Stories 23 and 24 are merged in `origin/main` (PR #7);
  story 25 is on `claude/story25-public-tidy`.
- **Paused:** the project is on hold from November 2026 and may resume later.
- **Environment:** `.venv` in the main checkout (Python 3.12, `uv pip install -e ".[dev]"`); plain
  `make check` works. The gitignored `results/` in the main checkout is the only copy of the
  reviewer replies; the scores are tracked in `evidence/`.
- **If work resumes:** Q13 (an API pass, one account per call, for a cost figure) and a second
  eval seed. Story 23 left two things untested: accounts outside the pool of 188 were not
  rescored, and the check is one run on one seed.

### Story 23 (run 2026-11-12, supported; result in the story list above; sketch kept for the record): does a reviewer's score depend on its batch?
Why: story 21's second-stage numbers reuse one score per account from a full-test pass (round-1
review, finding 1). They describe a survivor-only reviewer only if a score does not depend on
the other accounts in the batch. The reviewer called this the riskiest assumption.
- **Outcome:** a measured answer, on existing accounts, to how much `llm:v2` scores move when the
  same accounts are scored in different batch compositions, reported next to the story 21 result.
- **Sketch (to settle with the owner before the amendment):** take the accounts of about 4
  existing v2 batches (about 188 accounts), put them into new batches with a different shuffle
  seed and different batch-mates, score with the same v2 prompt, model and tool limits, and
  compare each account's new score with its old one. About 4 reviewers, about 1.6M input-side
  tokens at about 0.4M each.
- **Open design choices, with my recommendation:**
  1. Which accounts: 4 whole existing batches reshuffled among themselves (cheapest), or a sample
     stratified by family that includes every stage-1 survivor near the stage-2 budget
     (recommended: those are the accounts whose scores decide the reported recall).
  2. New batch-mates: other full-test accounts (measures plain rerun plus rebatch noise), or
     stage-1 survivors only (recommended: that is the composition the claim is about).
  3. A rerun of the same batches unchanged as a noise floor (recommended, about 2 reviewers more):
     without it a score change cannot be split into batch effect and rerun noise.
  4. Criterion, fixed before scoring: for example, recompute the held-out v2 added recall with the
     new scores swapped in and call the assumption supported if no family moves by more than a
     declared amount, plus the share of accounts whose score moves by more than 0.1.
- **Needed before any scoring:** a dated amendment in PREREGISTRATION.md (exploratory, further
  use of seed 9001), acceptance tests named in this story, then the story's status line.
- **Inputs that exist:** `results/subagent_v2/` (`manifest.json`, `batches/`, `replies/`; 41 each),
  `results/seed9001_s0.50_n5000/llm_bundle_subagent_claude-opus-5-5_v2.json`, `second_stage.json`;
  code in `src/triage_kit/eval/subagent_pass.py` (`assign_batches`, `prepare`, `collect`) and
  `src/triage_kit/eval/second_stage.py`.
- **Cost rules (owner's standing instruction):** pilot one reviewer, measure it from its
  transcript, give the estimate, get approval, then waves of 3. See "Running a subagent pass"
  below. One model for the whole pass.

## Where things stand (2026-11-11)
Everything is on `main` (PR #3 merged, `ec474c0`); `main` is the remote's default branch. Reviewer
replies, bundles and `second_stage.json` are in `results/` of the main checkout (git-ignored, so
local only; the only other copy is the old story worktree).

What the LLM work showed (stories 20 and 21; synthetic data, one seed, Claude-written generator):
- A reviewer after the feature model pays off where that model is blind. Held out, `gb+sim` alone
  catches 0.119 of account takeover and 0.231 of card testing in its top 50; a generic reviewer's
  next 50 flags add 0.879 and 0.718.
- It adds little where stage 1 already works (0.12 to 0.26 on the other four families), and for
  review ring and template operator the gain is not distinguishable from random at this size.
  Those are the families whose evidence is across accounts; the reviewer sees one at a time.
- Naming the abuse types in the prompt barely changes anything (largest gain 0.023), so the result
  does not rest on the prompt cue the 2026-11-09 review found.
- A second opinion beats a bigger budget: v2 beats 50 more `gb+sim` flags in 6 of 6 families.
- All hand-written rules switched on match the reviewer on card testing and scraping.
- Still unknown: cost (no token counts in a subagent pass), a second seed, and real data.

Running a subagent pass within the usage limit:
- A reviewer costs about 0.4M input-side tokens per batch of about 47 accounts on Opus, most of it
  the batch text billed on each of 3 turns plus about 31k of Claude Code overhead per turn.
- The read guard rejects a whole-file read of a 200 to 270 KB batch. Tell each reviewer the line
  count and ask for all 500-line page reads in one message, then one Write. Without that they take
  6 to 12 turns and about twice the tokens.
- Pilot one batch, measure it from its transcript, then waves of 3. A wave of 20 hit the limit and
  lost 15 reviewers' work. The weekly headroom cannot be read in advance.
- Never mix models inside one pass, and never collect a pass with batches missing (they score 0.5).

Open (updated 2026-11-13):
1. Making the repo public is the owner's step. Stories 22 to 25 prepared the tree for it.
2. Q13, the API pass: the only way to get a cost figure and test H6's cost part.
3. Optional: the second stage on one more eval seed (v2 only is 41 reviewers, about 16M tokens).

## Suggestions (not done)
- Paired bootstrap for detector differences; an s-sweep curve; real-tokenizer token counts.

## Last check
- 2026-11-13, branch `claude/story25-public-tidy` (on `origin/main` `0ae4472`), main checkout's
  `.venv`: `make check` exit 0, `138 passed in 342.77s (0:05:42)`. `second_stage --seed 9001`
  rerun from the tracked bundles: output byte-identical to `evidence/.../second_stage.json`.
  `gitleaks dir` over the tree and `gitleaks git` over the history: no leaks found. `make demo`,
  `make confirm` and `make confirm-large` not rerun.
- Earlier:
- 2026-11-12, branch `claude/story24-prepublish` (tree of `origin/main` `8086c52` plus story 24),
  main checkout's `.venv`: `make check` exit 0, lint and typecheck clean,
  `130 passed in 313.66s (0:05:13)`. `gitleaks git` (59 commits) and `gitleaks dir reviews`:
  no leaks found. `make demo` not rerun since `173b457` (the report was rebuilt at `db772cb`
  from existing results with `build_report`). `make confirm` and `make confirm-large` not rerun
  (last: 13m08s and 38m50s, before story 20).

## Story 33 integration phase 2 acceptance, 2026-12-04

The accepted empty-rule source and regression test are integrated without rewriting their bytes.
The owner manually resolved the protection manifest to cover all tests.
The coordinator preserved the complete starting progress history and inserted the exact accepted Story 28 entry.
Original merge, sandbox and test-lock failures remain in ignored phase 2 evidence.

Worker task task_d948224c49cc completed with "157 passed in 252.50s (0:04:12)", exit 0.
Coordinator full command from this integration workspace:

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src make check PY=/Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python
```

Exit 0. Exact summaries:

```text
All checks passed!
64 files already formatted
Success: no issues found in 37 source files
157 passed in 196.06s (0:03:16)
```

| Criterion | Coordinator evidence | Exit | Result |
| --- | --- | --- | --- |
| Accepted empty-rule source and test match 108ce4c | Exact incoming/worktree/index comparison | 0 | PASS |
| All inherited tests, source and documents preserved | Independent comparison against initial-state hashes | 0 | 93 other inherited files unchanged |
| Owner protection and both progress histories retained | Exact lock bytes and reversible Story 28 insertion | 0 | PASS |
| Original results, refs, parents and evidence preserved | Independent audit before and after full check | 0 | Nine original results and 18 evidence files unchanged |
| Lint, formatting, typing and full suite | Named coordinator make check | 0 | 157 passed in 196.06s (0:03:16) |

Independent summary: COORDINATOR_ABUSE_PHASE2_AUDIT_PASS.
The first coordinator reference comparison used reversed display columns and failed.
Correcting only the audit format produced a complete passing audit before and after the full check.
No product file was changed to resolve that audit error.
The coordinator appended this acceptance section after functional verification.
No detector fit, evaluation analysis, API call, historical result edit, push or base move occurred.
Next: commit this green feature merge before integrating accepted Story 29.

## Story 33 integration phase 3 acceptance, 2026-12-04

The accepted historical-anchor guards are integrated without rewriting their accepted bytes.
The imported order test replaces the two silent continuations with strict anchor assertions.
Its complete-history, distinct-commit and ancestry assertions remain intact.
The imported regression cases use temporary paths and mocked lookups, preserving real history.
The owner restored the all-tests manifest. The coordinator verified and staged those exact bytes.
All starting progress bytes remain, with the exact accepted Story 29 entry inserted after Stories 27 and 28.

Worker task task_67f03c69a23e completed with "161 passed in 272.74s (0:04:32)", exit 0.
Coordinator command from this integration workspace:

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src make check PY=/Users/alkzoupas/code/abuse-triage-kit/.venv/bin/python
```

Observed exit 0. Exact summaries:

```text
All checks passed!
65 files already formatted
Success: no issues found in 37 source files
161 passed in 199.12s (0:03:19)
```

| Criterion | Coordinator evidence | Exit | Result |
| --- | --- | --- | --- |
| Accepted guard and order tests match b82b1c3 | Exact incoming/index/worktree comparison | 0 | PASS |
| All other inherited tests, source and documents preserved | Independent source hash comparison before and after full check | 0 | 94 other inherited files unchanged |
| All-tests protection and both progress histories retained | Exact owner manifest and reversible Story 29 insertion | 0 | PASS |
| Original results, refs, parents and evidence unchanged | Independent audit before and after full check | 0 | 25 original results and 35 evidence files unchanged |
| Lint, formatting, typing and combined full suite pass | Named coordinator make check | 0 | 161 passed in 199.12s (0:03:19) |

Independent summary: COORDINATOR_ABUSE_PHASE3_PASS. Both complete audit runs exited 0.
Whitespace and accepted ancestor checks also exited 0.
No new behavior-red evidence is claimed for importing accepted test tooling.
The coordinator appended this ledger after functional verification.
The planned BYO, empty-rule and history-guard integrations are complete on this feature branch.
Main, historical results, frozen paired inputs and research approval boundaries remain unchanged.
No model fit, evaluation analysis, paid call, archive action or push occurred.
Next: commit this green merge and retain the feature branch for owner review.
