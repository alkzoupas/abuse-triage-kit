# Scores behind the LLM results (eval seed 9001, s = 0.5)

Everything else in the kit is rebuilt from seeds. The LLM reviewer's scores are not, because
they came from Claude Code subagents, so the files that hold them are kept here.

| file | what it holds |
|---|---|
| `llm_bundle_subagent_claude-opus-5-5.json` | prompt v1 (names the abuse types in paraphrase): one score per test account, 1,922 accounts, and the metrics computed from them |
| `llm_bundle_subagent_claude-opus-5-5_v2.json` | prompt v2 (names no abuse type): the same |
| `second_stage.json` | added recall of each second stage after `gb+sim` flags its top 50, per abuse type, in-family and held out |
| `batch_check.json` | the batch-independence check: old and new scores for the 188 rescored accounts, and the recall recomputed from them |
| `outlier_second_stage.json` | two outlier scores as second stages beside the LLM and the rules, after the takeover feature fix, at 50 and 100 second-stage flags (commit 88a4ba1) |

The files hold scores and metrics only: no prompts, no reviewer replies and no labels.
Account ids are synthetic.

## Recomputing the second-stage numbers

```bash
make demo
cp evidence/seed9001_s0.50_n5000/llm_bundle_subagent_*.json results/seed9001_s0.50_n5000/
python -m triage_kit.eval.second_stage --seed 9001 --model claude-opus-5-5
```

`make demo` regenerates the data and the first-stage scores from the seed. The last command
rewrites `results/seed9001_s0.50_n5000/second_stage.json`, which should match the copy here
only at commit 889d349 or earlier. Later commits fix the new-device takeover feature, which
stage 1 and the rules use, so recomputed numbers can differ. In the run from commit 88a4ba1, on
this seed, only the rules' held-out takeover result differs from `second_stage.json`. Stage 1
recall and every other shared second stage are the same in all 12 cells. The recall in
`batch_check.json` depends on stage 1 too. Both files still belong to commit 889d349 or earlier.

## The outlier comparison

`outlier_second_stage.json` was made with:

```bash
python -m triage_kit.eval.outlier_second_stage --seed 9001
```

On seed 9001 the command refuses to run while the file exists or while the git tree is not
clean. A dev seed such as 101 can be run at any time.
