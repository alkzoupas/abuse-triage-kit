# Exploratory paired-comparison protocol

This checkpoint freezes one available comparison before computing paired intervals.
The owner approved the historical draft on 2026-12-03. The
[dated amendment](../PREREGISTRATION.md#2026-12-03-approved-exploratory-paired-detector-comparison-preflight-only)
preserves that draft verbatim. Coordinator review and commit must precede a separate
analysis release. No new paired estimates, intervals or outcomes were computed here.

## Scope and provenance

The executable comparison is `gb+sim2` minus `gb`, seed 9001, standard mode, s = 0.5,
5,000 generated accounts, `in_family`, `template_operator` against benign accounts.
The metrics are AP and ROC-AUC. These are two exploratory intervals for one comparison.
The existing v2 amendment declared this comparison. The
[prior findings](FINDINGS.md) supply historical context only.

The coordinator confirmed the narrower scope after inspecting availability. Only the main
checkout's saved inputs are authorized. No other saved-input location is known or authorized.
Scope follows saved-input availability and declared comparisons, without selection by outcomes.

`INPUT_ROOT` means the existing main checkout inspected by this preflight. The ignored
`results/story31-paired-preflight/input-inventory.json` records its exact local paths and hashes.
The relative paths below resolve under that root. Preserve all source files in place.

The [evaluation writer](../src/triage_kit/eval/run_eval.py) saves one score row per test
account in `scores_in_family.jsonl`. Its fields include `account_id`, `gb+sim2` and `gb`.
It rounds saved scores to six decimal places. This protocol uses those saved values exactly.
It cannot recover full-precision scores used for the historical aggregate metrics.

Saved labels contain `account_id`, `family`, `is_abuse` and `group_id`. Saved accounts provide
account identifiers and signup times. Metadata records the generator configuration.
The saved metrics identify the run and configuration. Their metric values are never inputs
to the paired calculation. The writer saves no per-score generation commit or fitted-model
artifact reference. File hashes freeze current inputs, without proving their original
generation commit. This provenance limit must accompany any later results.

## Frozen machine-readable inventory

This JSON block is the authoritative executable inventory. Local validation must compare
all input and source hashes before analysis. A hash mismatch or pairing failure stops release.

```json
{
  "schema_version": 1,
  "status": "preflight_requires_review_commit_and_separate_analysis_release",
  "approval_date": "2026-12-03",
  "code_base": "9e70620",
  "checkpoint_base": "47655f6",
  "comparison": {
    "id": "seed9001_standard_s0.50_n5000_in_family_template_operator_sim2_minus_gb",
    "run": "seed9001_s0.50_n5000",
    "seed": 9001,
    "mode": "standard",
    "strength": 0.5,
    "n_accounts": 5000,
    "split": "in_family",
    "family": "template_operator",
    "negative_family": "benign",
    "first": "gb+sim2",
    "second": "gb",
    "metrics": ["ap", "roc"],
    "selected_account_ids_sha256": "daf2d1649f59929cac752f0f216994d33f3b0471185e92bb03b32d82a0ee1a8e"
  },
  "inputs": {
    "scores": {"path": "results/seed9001_s0.50_n5000/scores_in_family.jsonl", "sha256": "1f5e310bc8936e4912a15ea451e578f21789c2a615bb14670b06d61803a6b700"},
    "labels": {"path": "data/seed9001_s0.50_n5000/truth/labels.jsonl", "sha256": "6d1ae88cb45e44e08351777726afda596453162bccf594275809b31cd6aea49c"},
    "accounts": {"path": "data/seed9001_s0.50_n5000/accounts.jsonl", "sha256": "6c7da6dca701d0a03892a0044e1dddce2a46c239eaf38110f524185cb45f4f33"},
    "metadata": {"path": "data/seed9001_s0.50_n5000/truth/meta.json", "sha256": "0cec0a236e7a985a1eaf88e9f7bc30300ecafc910e8e9e5b107127b3fe2d810e"},
    "published_metrics": {"path": "results/seed9001_s0.50_n5000/metrics.json", "sha256": "f5a0eb2b684bdb45f8a6ef64261e8e2dd4b0553cb72b8ddb1d4595aabbafb725"}
  },
  "sources": {
    "src/triage_kit/eval/metrics.py": "e9d8d492cc8850ac4ae3d8f2f354093a3b2dadf96cf790c3012a1ab96508cc40",
    "src/triage_kit/eval/run_eval.py": "f7a8d9ab775c3fabcf03f49fecc37c1702a9078a5edc89699b8d5eca720e6ade",
    "src/triage_kit/eval/splits.py": "2c1dc0c8c0934b8bb4da01403012dc34381b4fff75af255bcd9ecb697b0fb993",
    "tests/test_paired_bootstrap.py": "847f5f1df24536fee49608b9f9b394211f7971c5963c5820043c8fb587ec7bf4",
    "docs/FINDINGS.md": "f6f0c1c0b10cd3fa50e699d8aec7555c05c44f86f7902bb84a0dfb459dc74c56"
  },
  "bootstrap": {
    "api": "triage_kit.eval.metrics.paired_bootstrap",
    "difference": "first_minus_second",
    "n_boot": 1000,
    "seed": 20261203,
    "alpha": 0.05,
    "interval": "percentile_numpy_quantile_default_linear",
    "strata": ["positive_template_operator_units", "negative_benign_accounts"],
    "positive_unit": "group_id",
    "negative_unit": "account_id",
    "ap_continuity": false,
    "roc_continuity": true,
    "few_cluster_widening": false,
    "multiplicity_correction": false
  },
  "blocked_comparisons": [
    {"run": "seed9001_s0.50_n5000", "split": "heldout_1", "first": "gb+sim2", "missing": ["scores_heldout_1.jsonl"]},
    {"run": "seed9001_s0.25_n5000", "split": "in_family", "first": "gb+sim2", "missing": ["truth/labels.jsonl", "accounts.jsonl", "truth/meta.json"]},
    {"run": "seed9001_s0.50_n5000_cross_only", "split": "in_family", "first": "gb+sim2", "missing": ["truth/labels.jsonl", "accounts.jsonl", "truth/meta.json"]},
    {"run": "seed9001_s0.50_n5000_ordinary", "split": "in_family", "first": "gb+sim2", "missing": ["truth/labels.jsonl", "accounts.jsonl", "truth/meta.json"]},
    {"run": "seed9001_s0.50_n5000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["truth/labels.jsonl", "accounts.jsonl", "truth/meta.json"]},
    {"run": "seed9004_s0.50_n5000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["scores_in_family.jsonl", "truth/labels.jsonl", "accounts.jsonl", "truth/meta.json", "metrics.json"]},
    {"run": "seed9005_s0.50_n5000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["scores_in_family.jsonl", "truth/labels.jsonl", "accounts.jsonl", "truth/meta.json", "metrics.json"]},
    {"run": "seed9006_s0.50_n5000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["scores_in_family.jsonl", "truth/labels.jsonl", "accounts.jsonl", "truth/meta.json", "metrics.json"]},
    {"run": "seed9007_s0.50_n20000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["scores_in_family.jsonl", "truth/labels.jsonl", "accounts.jsonl", "truth/meta.json", "metrics.json"]},
    {"run": "seed9008_s0.50_n20000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["scores_in_family.jsonl", "truth/labels.jsonl", "accounts.jsonl", "truth/meta.json", "metrics.json"]},
    {"run": "seed9009_s0.50_n20000_ordinary", "split": "in_family", "first": "gb+sim3", "missing": ["scores_in_family.jsonl", "truth/labels.jsonl", "accounts.jsonl", "truth/meta.json", "metrics.json"]}
  ]
}
```

Every blocked row has `second = gb`, `family = template_operator` and metrics `ap` and `roc`.
Missing score and metrics paths belong under `results/<run>/`. Missing truth and account
paths belong under `data/<run>/`. Seed, mode, strength and population size are encoded in
each exact run identifier. No blocked row is authorized for calculation.

The v3 ordinary rows cover the original run and both declared confirmation sets. The v2
rows cover its original in-family and held-out expectation, weaker-signal expectation and
the two declared generator-mode comparisons. Other seeds, strengths, folds, families,
detector pairs, pooled cells and null controls are outside this checkpoint.
Other held-out comparisons and replication cells are excluded. No inference spans seeds.

## Pairing and resampling

1. Verify every input and source hash. Reject duplicate account identifiers in scores,
   labels or accounts. Require one matching label and account for each saved score row.
2. Select saved score rows whose labels identify benign accounts or `template_operator`.
   Sort by `account_id`. Hash the ordered identifiers joined by newlines, with a final newline.
   Require the frozen identifier hash. Never drop a row for a missing score.
3. Require both detector fields to be finite scores in [0, 1]. Keep their saved rounding
   and ties. Set y = 1 for `template_operator`, y = 0 for benign. Require both classes.
4. For template accounts, use the saved nonempty `group_id` as the resampling unit.
   For benign accounts, use `account_id` and require an empty group field. Require consistent
   class membership within units and no identifier collisions between classes or pseudo-units.
5. Pass the same ordered labels, scores and units to the accepted
   [`paired_bootstrap`](../src/triage_kit/eval/metrics.py) API for each metric.
   Hold the split, scores and labels fixed. Do not fit or score a detector.

The API draws positive and negative units separately, with replacement. AP draws the
observed number of units per class. Every member of a drawn group receives that group's
weight. Both detectors use the same weight matrix in each replicate.

For ROC-AUC, the API adds two pseudo-units per class, one above and one below each
detector's observed score range. Each class draws its real-unit count plus two.
The pseudo-unit weights are shared across detectors. Point estimates use real accounts only.
AP has no pseudo-units. The same frozen RNG seed starts each metric's independent API call.

AP is stepwise average precision, using one threshold per tied score block. ROC-AUC is
the probability a positive outscores a negative, with ties worth one half.
The API subtracts the second detector's metric from the first's in every shared draw.
It takes the 2.5th and 97.5th percentiles using NumPy's default linear interpolation.
Do not widen or clip difference intervals. Do not change the bootstrap count, seed or
scope after seeing outcomes. Undefined or nonfinite output is a blocker.

## Interpretation and release

The intervals condition on these saved scores, labels and split. They exclude model-fitting,
score-generation and split-selection uncertainty. Few template groups can limit percentile
interval accuracy. The accepted synthetic tests establish known-answer behavior and determinism.
They do not establish coverage for these evaluation cells.

The two intervals are unadjusted exploratory summaries. No familywise coverage is claimed.
An interval above or below zero describes the paired difference under this procedure.
It does not replace the original overlap winner rule, a declared gain threshold or any
historical hypothesis verdict. An interval containing zero does not establish equal performance.
This checkpoint creates no new pass or miss criterion.

After coordinator review, commit and a separate analysis release, use the frozen API calls:

```python
paired_bootstrap(y, first, second, units, n_boot=1000, seed=20261203, metric="ap", alpha=0.05)
paired_bootstrap(y, first, second, units, n_boot=1000, seed=20261203, metric="roc", alpha=0.05)
```

The local evidence report supplies the executable command for loading validated inputs and
calling these APIs. Do not execute it during preflight. Write any later output to a new
ignored file and preserve every historical result file. Missing or changed inputs require
coordinator action. Regenerating truth, refitting models or reconstructing unavailable scores
requires separate authorization and must never happen as an implicit fallback.
