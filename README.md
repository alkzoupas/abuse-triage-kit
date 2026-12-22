# abuse-triage-kit

An offline starter kit for small marketplaces that want to compare three ways of finding
abusive accounts, on synthetic data where the right answers are known:

1. **Hand-written rules**: a short YAML file a non-engineer can read and edit.
2. **A feature model**: logistic regression and gradient boosting on engineered features,
   with and without a template-similarity feature.
3. **An LLM reviewer**: renders an account's timeline into a prompt and parses a verdict.
   Offline it runs a **mock** whose score is a hash of the prompt. Plug in a real model
   yourself (see below).

The kit's point is the *comparison method*, and honesty about it: hypotheses
pre-registered before any detector existed ([PREREGISTRATION.md](PREREGISTRATION.md)), a
null control, held-out families, group-aware splits, bootstrap confidence intervals, and a
report that lists its misses. A detector losing is a fine result if the report shows it truthfully.

Everything is synthetic. Nothing calls a network service unless you run the optional
real-LLM pass with your own key.

## Quickstart

Requires Python 3.12.

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
make test typecheck lint
```

```bash
make demo
```

`make demo` generates the data, runs the pre-registered evaluation on the eval seeds and writes **`report/index.html`**: one static page, no server, no
JavaScript. Generated data (`data/`), results (`results/`) and the report are gitignored and
rebuilt from seeds; the same seed gives byte-identical data and metrics.

## What's in the box

| piece | where |
|---|---|
| Event schema (accounts + timestamped events), dataclasses + JSON Schema | `src/triage_kit/schema.py`, `src/triage_kit/schemas/` |
| Generator: benign population + six abuse families, signal knob `s` | `src/triage_kit/generator/` |
| Families: account takeover, fake-review ring, promo abuse, scraping, card testing, template operator | `generator/families.py` (each documents its mechanism and evidence channel) |
| Oracle that knows the planted mechanism (proves the signal exists; not a detector) | `src/triage_kit/eval/oracle.py` |
| Splits: in-family and held-out family, by time, by account and by group | `src/triage_kit/eval/splits.py` |
| Detectors | `src/triage_kit/detectors/` (`rules.yaml`, `feature_model.py`, `llm/`) |
| Evaluation entry point | `python -m triage_kit.eval.run_eval --seed 101 --s 0.5` |
| Frozen v3 confirmation on fresh seeds (after `make demo`) | `make confirm` |
| Second v3 confirmation, 20,000 accounts per seed (~40 min) | `make confirm-large` |
| LLM pass without an API key: Claude Code subagents as the reviewer (exploratory) | `python -m triage_kit.eval.subagent_pass prepare` / `collect` |
| Second-stage recall: what the LLM adds after `gb+sim` flags its top 50 (exploratory) | `python -m triage_kit.eval.second_stage --seed 9001` |
| Two free outlier scores in that second stage (exploratory, dev seed shown) | `python -m triage_kit.eval.outlier_second_stage --seed 101` |
| Report | `src/triage_kit/report.py` |
| Bring your own events | [docs/byo-events.md](docs/byo-events.md), `python -m triage_kit.byo` |

Labels and generator metadata go to a separate `truth/` folder that detectors never read.
Tests enforce this: an import scan of the detectors, a check of feature columns and rendered
prompts for metadata, and a check that mock verdicts don't change when labels are shuffled.

## Results in brief

A boosted model (`gb+sim`) flags its top 50 accounts. A second stage then flags 50 more from
the accounts it let through. The table shows the share of each abuse type caught when the
model **never trained on that type** (eval seed 9001, about 1,750 accounts per test, 19 to 50
abusive).

| abuse type | model's top 50 | LLM's next 50 add | rules' next 50 add |
|---|---|---|---|
| account takeover | 12% | 88% | 79% |
| card testing | 23% | 72% | 72% |
| fake-review ring | 53% | 26% | 3% |
| scraping | 73% | 23% | 23% |
| promo abuse | 78% | 12% | 6% |
| template operator | 76% | 12% | 0% |

This table and the bullets below it come from commit 889d349 or earlier. Later commits fix the
takeover feature that the model and the rules use, so rerunning the commands gives somewhat
different numbers.

**The 73% for scraping is unusual.** On the two replication seeds the model caught 27% and 4% of
unseen scraping. So scraping can be a third blind spot, and this caution also applies to the
second table below. The LLM has only been run on seed 9001. This is what the model's top 50 caught
of types it never trained on, in the runs before the takeover fix:

| abuse type | seed 9001 | seed 9002 | seed 9003 |
|---|---|---|---|
| account takeover | 12% | 8% | 4% |
| card testing | 23% | 20% | 28% |
| fake-review ring | 53% | 78% | 59% |
| scraping | 73% | 27% | 4% |
| promo abuse | 78% | 82% | 71% |
| template operator | 76% | 73% | 88% |

- **The LLM helps most where the model is blind.** The reviewer is Claude Opus with a prompt
  that names no abuse type. On the two types the model misses on seed 9001, it recovers most of
  the rest.
- **Hand-written rules do about as well there.** The rules were written knowing what was
  planted, so they stand for the rules a team would write once it understood the attack.
  Claude wrote the data generator and also acted as the reviewer, so the LLM may have had that
  knowledge too.
- **Where the model trained on the type, the LLM adds little.** Nothing on account takeover,
  card testing and scraping, which the model already catches at 95 to 100%; 12 to 16% on the
  other three.
- **The result survives a change of batch.** The reviewer scores about 47 accounts at a time.
  Rescoring the 188 deciding accounts among different batch-mates moved individual scores but
  barely moved the catches (88% became 86%, 72% stayed 72%).

After these results we fixed a bug in one input to the model and reran the model (commit
88a4ba1). The model flags 50 accounts first. In a second step, 50 extra flags go to accounts it
had not flagged. We compared the LLM there with two free methods that score how unusual an
account is and use no labels. Each got the same 50 extra flags. One is IsolationForest. The
other, a sum of squared z-scores, adds up how far an account sits from the average on each
measure. Every new number here is for a type of abuse the model never trained on.

Commit 88a4ba1

| abuse type | model's top 50 | LLM's next 50 add | IsolationForest's next 50 add | squared z-scores' next 50 add | rules' next 50 add |
|---|---|---|---|---|---|
| account takeover | 12% | 88% | 50% | 67% | 86% |
| card testing | 23% | 72% | 59% | 69% | 72% |
| fake-review ring | 53% | 26% | 0% | 0% | 3% |
| scraping | 73% | 23% | 23% | 23% | 23% |
| promo abuse | 78% | 12% | 0% | 0% | 6% |
| template operator | 76% | 12% | 0% | 12% | 0% |

The LLM's saved scores were reused. The rules use the fixed input too, so their account takeover
figure differs from the first table.

With 50 extra flags each, the LLM caught more account takeover than IsolationForest and than the
sum of squared z-scores.

For account takeover, the LLM missed fewer than 4 of the accounts that reached this step. So this
test could hardly have shown an outlier score ahead.

With 50 extra flags each, this comparison did not show that the LLM caught more card testing than
both IsolationForest and the sum of squared z-scores. That does not mean the methods are equal.

For card testing, the LLM missed fewer than 4 of the accounts that reached this step. So this
test could hardly have shown an outlier score ahead.

| abuse type | LLM compared with | difference in points (95% interval) | only the LLM caught | only the score caught |
|---|---|---|---|---|
| account takeover | IsolationForest | 37.9 (22.5 to 52.8) | 16 | 0.1 |
| account takeover | squared z-scores | 21.2 (9.0 to 33.4) | 9 | 0.1 |
| card testing | IsolationForest | 12.8 (2.1 to 26.3) | 5 | 0 |
| card testing | squared z-scores | 2.6 (-0.1 to 10.6) | 1 | 0 |

This is one synthetic data set. The LLM's results on it were already known when we set the rule
for this comparison.

Limits of these two second-stage tests: synthetic data, one eval seed, small counts per type. Claude wrote the generator and
did the reviewing, so the planted abuse may be easy for it. Each test is one abuse type
against benign accounts, not a mixed queue, so precision will not transfer. There is no cost
figure. Both second-stage analyses are exploratory and were added after the original
pre-registration. The first was declared before scoring, the second after the LLM's scores were
known.

All findings, with intervals and every miss: [docs/FINDINGS.md](docs/FINDINGS.md). The scores
behind the tables: [evidence/](evidence/).

## Harder data

We made our synthetic data harder and tested on it. A data set here is one freshly generated marketplace of 5,000 made-up accounts. We used 40, all from one generator, so they share its assumptions. We gave some ordinary accounts odd habits, such as browsing very fast. We chose these habits so that each one can trip one of our hand-written rules, so this data is harder on the rules than on the other methods. All abuse types compete for one review queue. A model flags 200 accounts, then a free second method flags 200 of the rest. To test a type of abuse, we left it and similar types out of the model's training. No language model has been run on this data.

Averaged over the six abuse types, the hand-written rules added the most abuse the model had not trained on. Any later language-model reviewer has to beat the hand-written rules.

With half as many odd accounts the highest-scoring second method was the hand-written rules, and with twice as many it was the sum of squared z-scores.

Picking 200 accounts at random would catch about 10% of any type. A low figure can also mean that other abuse took the flags. In the shared queue, the model did better than random picks on promo abuse (13%), card testing (15%) and template operator (20%). In the shared queue, this test did not show the model doing better than random picks on account takeover (5%), review ring (11%) and scraping (10%).

One simple measure still separates account takeover and card testing well.

Each number: mean (95% interval).

| type | stage-1 recall | recall with only ordinary competitors | added recall: the hand-written rules | added recall: IsolationForest | added recall: the sum of squared z-scores | added recall: letting the model flag more |
|---|---|---|---|---|---|---|
| account takeover | 0.051 (0.041 to 0.061) | 0.099 (0.082 to 0.116) | 0.900 (0.884 to 0.916) | 0.778 (0.757 to 0.800) | 0.823 (0.802 to 0.844) | 0.080 (0.060 to 0.100) |
| review ring | 0.109 (0.079 to 0.138) | 0.288 (0.239 to 0.337) | 0.217 (0.196 to 0.238) | 0.125 (0.100 to 0.149) | 0.085 (0.068 to 0.101) | 0.234 (0.202 to 0.265) |
| promo abuse | 0.126 (0.108 to 0.145) | 0.176 (0.153 to 0.200) | 0.407 (0.382 to 0.432) | 0.279 (0.255 to 0.304) | 0.424 (0.393 to 0.454) | 0.087 (0.069 to 0.105) |
| scraping | 0.102 (0.083 to 0.121) | 0.166 (0.135 to 0.196) | 0.833 (0.812 to 0.854) | 0.749 (0.723 to 0.775) | 0.795 (0.772 to 0.817) | 0.086 (0.062 to 0.109) |
| card testing | 0.147 (0.127 to 0.166) | 0.242 (0.207 to 0.276) | 0.757 (0.731 to 0.782) | 0.738 (0.712 to 0.764) | 0.747 (0.723 to 0.771) | 0.144 (0.113 to 0.175) |
| template operator | 0.205 (0.161 to 0.249) | 0.286 (0.229 to 0.344) | 0.172 (0.147 to 0.198) | 0.322 (0.280 to 0.364) | 0.321 (0.286 to 0.357) | 0.201 (0.169 to 0.232) |

Commit 5789010

Every number for this test, and limits the text above leaves out: [docs/FINDINGS.md](docs/FINDINGS.md#harder-data).

## Who did what

Alkis Zoupas set the questions, the pass bars and every decision; he is the "owner" in the
notes. Claude Code wrote the code and the generator and ran the LLM reviews. A model from a
second vendor reviewed the second-stage write-up ([reviews/round-1](reviews/round-1/)). The
outlier comparison ([round 3](reviews/round-3/), [round 4](reviews/round-4/)) and the harder-data
test ([round 5](reviews/round-5/), [round 6](reviews/round-6/)) were reviewed only by Claude models.

Status: paused in November 2026. The takeover fix, the outlier comparison and the harder-data test
were added in December 2026. Open next steps are an API pass with real token counts, for a cost
figure, and LLM scores on the harder data.

## How to read the report

- **Setup** describes the data, the six mechanisms and the detectors. The rules encode human
  priors written by someone who knew what was planted, an advantage no real rule writer has.
- **Null control** must pass before anything else means anything.
- **Signal check** shows the oracle finds every family at s = 1, so a detector that misses
  is missing a signal that is there.
- **In-family vs held-out** has one chart per family. Filled dots are in-family, hollow are
  held-out, whiskers are 95% CIs, and the dashed line is the base rate. A whisker crossing
  the null PR-AUC (shown per detector in the table) means "no detectable signal".
  For the original winner calls, rules and `gb+sim` tie if their separate 95% PR-AUC intervals
  overlap, including at an endpoint. Otherwise, the higher PR-AUC point estimate wins, under
  the [pre-registered rule](PREREGISTRATION.md#what-counts-as-a-null-a-win-and-a-miss).
  The report shows calls with both pre-registered and widened intervals.
  A tie under this rule does not establish equal performance. Families with fewer than 10
  test groups are flagged as having wide CIs.
- **Template operator** compares the models with the pre-registered similarity feature
  (`+sim`) and the post-hoc v2 (`+sim2`, exploratory) against neither.
- **Cost** is tokens × placeholder prices. Replace `config/prices.yaml` with real prices first.
- **Expected vs actual** scores every pre-registered expectation as hit or MISS.
- **What this can't tell you** is written for a buyer deciding whether to run this on their own events.

The accepted [`paired_bootstrap` API](src/triage_kit/eval/metrics.py) computes the first detector's
AP or ROC-AUC minus the second's, with a percentile interval from shared stratified cluster
draws. AP uses plain draws. ROC-AUC uses the existing continuity correction. These intervals
condition on aligned, fixed scores and exclude training or scoring uncertainty. This is a
different comparison from overlap of separate intervals. It has been applied once, to saved
seed 9001 scores: [docs/PAIRED-ANALYSIS-RESULTS.md](docs/PAIRED-ANALYSIS-RESULTS.md). The original
detector winner calls and all published numbers remain unchanged.

## Plugging in a real LLM

The reviewer talks to any object with this interface
(`src/triage_kit/detectors/llm/types.py`):

```python
class LLMProvider(Protocol):
    name: str
    def complete(self, prompt: str) -> LLMResponse: ...   # LLMResponse(text, tokens_in, tokens_out)
```

`LLMReviewer(provider)` renders each account with `render_prompt`, calls `complete`, parses
the reply (`{"verdict": ..., "score": 0-1, "rationale": ...}`), and logs tokens per call.
To use another vendor, write a provider of a few lines and pass it in.

`LLMResponse` also has three optional fields: `stop_reason`, `served_by` (the model that
answered) and `fell_back`. The API pass below uses them.

An Anthropic provider is included (`anthropic_provider.py`). Install it with
`pip install -e ".[anthropic]"`.
The API pass runs only when `ANTHROPIC_API_KEY` is set in your environment, prints a cost
estimate from `config/prices.yaml` first, and calls nothing without `--yes`.

Do two things before you start. Add your model with its real prices to `config/prices.yaml`,
because the pass stops without a price for it. The entries that come with the kit are
placeholders. Then set a spend limit in the Claude Console.

Go in this order:

```bash
# 1. estimate: calls nothing
python -m triage_kit.eval.llm_pass --seed 9001 --s 0.5 --model claude-opus-5-5 \
    --prompt-version v2 --no-fallbacks --max-tokens 16000
# 2. pilot: 20 accounts
python -m triage_kit.eval.llm_pass --seed 9001 --s 0.5 --model claude-opus-5-5 \
    --prompt-version v2 --no-fallbacks --max-tokens 16000 --limit 20 --yes
# 3. read the projected tokens and cost for all test accounts, then run the full pass
python -m triage_kit.eval.llm_pass --seed 9001 --s 0.5 --model claude-opus-5-5 \
    --prompt-version v2 --no-fallbacks --max-tokens 16000 --yes
```

The commands set three things:

- `--prompt-version v2` because v2 is the prompt behind the headline table.
- `--no-fallbacks` so that every score comes from the model named.
- `--max-tokens 16000` because thinking counts towards the token limit, which cannot be changed
  after the first call.

The full pass reuses the pilot's replies. Each reply is saved to
`results/<run>/llm_pass_<model>.jsonl` as it arrives, so if the pass stops you run the same
command again and it asks only for what is missing. It refuses to go on if the model, the
prompt, `--max-tokens`, `--effort`, the fallback setting or the data have changed.
Prompt v2 adds `_v2` to the file names. `--workers` sets how many calls run at once
(default 4). After the pass, copy the journal somewhere safe. Git ignores `results/`, so that
file is the only record of the replies you paid for.

Each saved reply has a status, and only `ok` has a score:

| Status | Meaning | Asked again |
|---|---|---|
| `ok` | a finished reply with a score from 0 to 1 | no |
| `refused` | the model declined | with `--retry-failed` |
| `truncated` | the reply hit `--max-tokens` | with `--retry-failed` |
| `malformed` | any other reply | with `--retry-failed` |
| `error` | the call failed after the SDK's own retries | on the next run |

The pass stops with exit code 1 when the API says the setup is wrong. A bad key or an unknown
model name are examples. It also stops after 5 errors in a row, or after 20 replies in a row
without a score. Ctrl-C saves the running calls and exits with 130. A second Ctrl-C stops at
once and loses the running calls.

Server-side refusal fallbacks are on by default (`--no-fallbacks` turns them off), so without
that flag another model may answer. The pass counts those answers. A pass that ends writes a
scores-only bundle
(`results/<run>/llm_bundle_<model>.json`, no prompts or rationales), and the next `make demo`
adds a "Real LLM pass" section from it. Once every test account has a reply,
`python -m triage_kit.eval.second_stage --seed 9001 --model <model> --reviewer api` computes
the second-stage table from the bundles. An account with no score ranks below every scored one.

Tests use a fake client only, and the test suite fails if any test tries to build a real one.

## Bring your own events

Export your accounts and events into the schema (CSV or JSONL), then:

```bash
python -m triage_kit.byo --accounts examples/byo/accounts.csv --events examples/byo/events.jsonl --out byo_scores.csv
```

Bad input is rejected with the file, line and field. You get a ranking from the rules and
the feature model, not an accuracy figure: without labels, nothing can measure precision on
your data. See [docs/byo-events.md](docs/byo-events.md).

## Working notes

[PROGRESS.md](PROGRESS.md) is the working log: stories, decisions, open questions and the last
check results, kept as the audit trail. [PREREGISTRATION.md](PREREGISTRATION.md) is append-only; changes are dated amendments.

MIT licensed.
