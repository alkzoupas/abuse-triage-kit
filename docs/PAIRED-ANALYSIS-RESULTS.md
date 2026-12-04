# Exploratory paired-comparison results

The saved-score AP difference has an interval containing zero. The ROC-AUC difference
has an interval above zero. These exploratory results leave historical overlap winners,
hypotheses and confirmation verdicts unchanged.

## Scope and results

The comparison is `gb+sim2` minus `gb` on seed 9001, standard mode, s = 0.5,
5,000 generated accounts, `in_family`, `template_operator` against benign accounts.
The calculation selected 1,746 accounts: 34 template accounts in 10 groups and 1,712
benign accounts, each its own negative unit. The account order and pairing match the
[frozen protocol](PAIRED-ANALYSIS-PROTOCOL.md).

These are the API's unrounded floating-point outputs:

| Metric | First minus second | Lower 95% endpoint | Upper 95% endpoint |
| --- | --- | --- | --- |
| AP | 0.016216353560939756 | -0.0018348369615058286 | 0.04441392246706547 |
| ROC-AUC | 0.023046660252886264 | 0.00028288875351831233 | 0.054193102974373124 |

AP means stepwise average precision. ROC-AUC gives the probability a positive outranks a
negative, with ties worth one half. Both differences preserve the declared detector order.
An interval containing zero does not establish equal performance. The positive ROC-AUC
interval describes this paired procedure without creating a new winner or pass criterion.

## Method and frozen inputs

The release checkpoint is `07af63d30d0903b8cd73bd336c30329483edf49d`.
Both the protocol and preregistration matched their committed bytes before execution.
Their SHA256 hashes are:

| File | SHA256 |
| --- | --- |
| `docs/PAIRED-ANALYSIS-PROTOCOL.md` | `7769259383793749dbaf1d4ddebb5f49aa5fc7904420ca598cb549e67d0427ca` |
| `PREREGISTRATION.md` | `3ca8acec28c5b36497d6799898263b2e595204f28160adc198049541fe88c7fb` |

The protocol's JSON inventory pins all five input files, five source files and the ordered
account-identifier digest. Inputs are the saved in-family scores, labels, accounts,
generator metadata and published metrics for `seed9001_s0.50_n5000`. Published metric
values were never inputs to the paired calculation. The local preflight manifest hash is
`bb2db3893e756e9e02cde160b5d90dd054d9d78a1e948defb6cc9b788c590641`.

The reviewed preflight validator ran with its sole proposed manifest write captured.
The proposed bytes matched the existing file exactly. The original manifest was not rewritten.
All source and input hashes matched, including the frozen selected-account digest.

The accepted [`paired_bootstrap` API](../src/triage_kit/eval/metrics.py) was called once
for AP and once for ROC-AUC. Each call used 1,000 shared stratified cluster draws,
seed 20261203, alpha = 0.05 and linear percentile extraction at 2.5% and 97.5%.
Positive units were saved `group_id` values. Negative units were saved `account_id` values.
All members of a selected group received the same bootstrap weight.

AP used plain draws. ROC-AUC used the accepted two pseudo-units per class, with shared
weights across detectors and high/low scores defined separately for each detector.
Point estimates used real accounts only. No widening, clipping or multiplicity correction
was applied. No method, seed, bootstrap count, scope or input changed after outcomes.

## Audit and preservation

Independent scikit-learn calculations checked both fixed-score point differences.
The absolute differences from the API outputs were `1.1102230246251565e-16` for AP
and `0.0` for ROC-AUC.

The audit reconstructed the same stratified draws from the frozen seed. Its weight
matrices matched the API's actual captured weights exactly. Class-unit draw totals matched
the required counts, including ROC pseudo-units. Independent weighted metrics checked all
1,000 first-minus-second differences per metric. Maximum absolute discrepancies were
`4.440892098500626e-16` for AP and `4.107825191113079e-15` for ROC-AUC.
Both were within the audit tolerance of `1e-12`.

Linear quantile extraction from the API's captured difference samples reproduced both
reported intervals exactly. This checked the frozen procedure without comparing alternative
interval methods. Compressed audit artifacts retain labels, augmented scores, units, shared
weights, API differences and independent per-detector metric values for every draw.

Before and after execution, all 326 inherited file hashes matched. This includes every
tracked checkpoint file, frozen inputs, existing local preflight artifacts and saved historical
results and data in the authorized input checkout. The runner denied writes outside its
new execution directory. No source, test, configuration or dependency installation changed.
The recent green full-check evidence was retained without rerunning the suite.

## Execution, deviations and reproduction

The first attempt, `release-07af63d-001`, exited 1 before either paired call. Optional
`platform.platform()` metadata collection attempted to open `/dev/null` read/write for a
subprocess. The runner's own output-directory guard rejected that access. No result or
draw artifact was produced. All 326 inherited hashes still matched.

The coordinator authorized one new runner copy changing only that optional metadata probe
to `os.uname()` fields, with the nodename omitted. The write guard stayed unchanged.
The original script, failed directory and traceback were preserved. A recorded patch and
hashes verify the single metadata-only change. There was no statistical-method deviation.

With `PY` set to the recorded shared interpreter, the successful command was:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PY" results/story32-paired-analysis/execute-approved.py --execution release-07af63d-002
```

It ran from the feature workspace at the release checkpoint. The execution record captures
the exact interpreter path, command arguments and working directory. The observed process
exit was 0. Its final summary was:

```text
STORY32_ANALYSIS_PASS: two frozen API calls audited; all inherited hashes unchanged
```

Execution started at `2026-12-04T04:58:48.306353+00:00` and ended at
`2026-12-04T04:58:51.510634+00:00`. The interpreter was the shared Python 3.12.13.
Dependencies were NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. The execution record
also captures other installed package versions. The approved runner SHA256 is
`e389b8afbb03abdc24a5830644727213114c7daaf0deba117dba0dd26dca2c8f`.

The local evidence directory is `results/story32-paired-analysis/`. The successful execution
directory contains `execution-start.json`, `execution-end.json`, `analysis-audit.json`,
`result-ap.json`, `result-roc.json`, `draws-ap.npz`, `draws-roc.npz`, `preflight.log`,
`hashes-before.json` and `hashes-after.json`. The parent directory preserves the failed
attempt, both runner versions and the approved-runner patch and hash record.

For reproduction, preserve those local scripts and input files in a clean checkout at the
release checkpoint. Run the same command with a new, unused `--execution` name.
The runner refuses an existing execution directory. It requires the exact checkpoint,
frozen hashes and pairing, and never overwrites historical evidence.

## Limits

These are unadjusted exploratory intervals conditional on the saved scores, labels and split.
They exclude model-fitting, score-generation and split-selection uncertainty. Ten positive
groups limit how much information the percentile bootstrap can use. No familywise coverage
or coverage calibration for this cell is established by the accepted synthetic tests.

The saved scores have six decimal places and cannot recover historical full-precision metrics.
File hashes freeze the present inputs without establishing their original generation commit.
The other 11 named comparisons remain blocked for the missing inputs recorded in the protocol.
No models were fitted or scored, and no truth or unavailable score file was reconstructed.
Coordinator acceptance remains before treating this new document as an accepted result.
