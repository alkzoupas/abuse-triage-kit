"""Plant one bug at a time in a copy of the outlier comparison and see whether its tests notice."""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO, S = Path(sys.argv[1]), Path(sys.argv[2]) / "mut36"
MOD = "src/triage_kit/eval/outlier_second_stage.py"
M = {
    "00 no bug (must pass)": ("K = 50\n", "K = 50\n"),
    "01 LLM ahead of one score is enough": ("if all(lo > 0 for lo, _ in ends)", "if any(lo > 0 for lo, _ in ends)"),
    "02 outlier must win against both": ("if any(hi < 0 for _, hi in ends)", "if all(hi < 0 for _, hi in ends)"),
    "03 no rounding before the verdict": ("ends = [(round(lo, 6), round(hi, 6)) for", "ends = [(lo, hi) for"),
    "04 difference has the wrong sign": ("diff = est_a - est_b\n    plain, wide = _widened(diff, samples_a - samples_b", "diff = est_b - est_a\n    plain, wide = _widened(diff, samples_b - samples_a"),
    "05 replicates not paired": ("samples_a - samples_b, n_units", "samples_a - samples_b[::-1], n_units"),
    "06 absolute z instead of squared": ("np.sum(z**2, axis=1)", "np.sum(np.abs(z), axis=1)"),
    "07 mean of four forests": ("for s in RANDOM_STATES], axis=0)", "for s in RANDOM_STATES[:4]], axis=0)"),
    "08 forest sign flipped": ("= -forest.score_samples(X)", "= forest.score_samples(X)"),
    "09 missing v2 score filled": ("        if missing:\n", "        llm = {**llm, PRIMARY_LLM: {**dict.fromkeys(missing, 0.5), **llm[PRIMARY_LLM]}}\n        if False:\n"),
    "10 missing v1 filled with 0": ('llm["llm:v1"].get(a, 0.5)', 'llm["llm:v1"].get(a, 0.0)'),
    "11 hash not checked": ("    if got != sha256:", "    if False:"),
    "12 stage 1 also gets 100": ("two_stage(ya, s1a, scorers[name], w, k, k2=budget)", "two_stage(ya, s1a, scorers[name], w, budget, k2=budget)"),
    "13 only-counts swapped": ('"first_only": r * p * (1 - q),\n        "second_only": r * (1 - p) * q,', '"first_only": r * (1 - p) * q,\n        "second_only": r * p * (1 - q),'),
    "14 other bootstrap seed": ("70_000 +", "70_001 +"),
    "15 old data reused": ("data_root=Path(tmp))", "data_root=None)"),
    "16 dirty tree accepted": ("    if tree_changes():\n        raise", "    if False:\n        raise"),
    "17 second run accepted": ("    if path.exists():\n        raise", "    if False:\n        raise"),
    "18 fewer than 5": ("round(llm_missed, 6) < 4", "round(llm_missed, 6) < 5"),
    "19 similarity columns used": ("in outlier_scores(base).items()", "in outlier_scores(st.X).items()"),
    "20 primary read from in-family": ('c["condition"] == "heldout")', 'c["condition"] == "in_family")'),
    "21 primary read at budget 100": ('cell["budgets"][str(K)]["pairs"]', 'cell["budgets"]["100"]["pairs"]'),
    "22 misses count only score-only": ('parts["second_only"] + parts["neither"]', 'parts["second_only"]'),
    # Survivors named by the round 4 review.
    "23 plain interval decides": ('cis = [by_score[s]["ci95"] for', 'cis = [by_score[s]["ci95_plain"] for'),
    "24 below read from the lower end": ('by_score[s]["ci95"][1] < 0]', 'by_score[s]["ci95"][0] < 0]'),
    "25 no-interval stop removed": ("if any(end is None for ci in cis for end in ci):", "if False:"),
    "26 old values never added": ("    if st.cfg.name == EVAL_RUN:\n", "    if False:\n"),
    "27 scores on the wrong accounts": ("{a: float(values[pos[a]]) for a in st.test_ids}", "{a: float(values[i]) for i, a in enumerate(st.test_ids)}"),
}


def run(item):
    name, (old, new) = item
    d = S / name.split()[0]
    shutil.rmtree(d, ignore_errors=True)
    for p in ("src", "tests", "config", "evidence"):
        shutil.copytree(REPO / p, d / p, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for p in ("PREREGISTRATION.md", "pyproject.toml"):
        shutil.copy(REPO / p, d / p)
    t = (d / MOD).read_text()
    assert t.count(old) == 1, (name, t.count(old))
    (d / MOD).write_text(t.replace(old, new))
    env = {**os.environ, "PYTHONPATH": str(d / "src"), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([str(REPO / ".venv/bin/python"), "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_outlier_second_stage.py"], cwd=d, env=env, capture_output=True, text=True)
    why = next((x for x in r.stdout.splitlines() if x.startswith("FAILED")), "")[:110]
    return name, r.returncode, r.stdout.strip().splitlines()[-1], why


with ThreadPoolExecutor(5) as ex:
    for name, rc, last, why in ex.map(run, M.items()):
        print(f"{'caught' if rc == 1 else 'passed' if rc == 0 else 'ERROR'}  {name:38s} {last[:40]:42s} {why}")
