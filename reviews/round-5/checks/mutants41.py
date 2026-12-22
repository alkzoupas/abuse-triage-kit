"""Plant one bug at a time in a copy of the harder-data evaluation; do its tests notice?
usage: mutants41.py REPO SCRATCH [words of the bugs to run]"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
H, P = "src/triage_kit/eval/harder_data.py", "src/triage_kit/eval/splits.py"
M = [
    ("card testing keeps its relative", P, '"card_testing": ("promo_abuse",)', '"card_testing": ()'),
    ("leak check skips relatives", P, "bad = trained & {family, *RELATIVES[family]}\n    if bad:  #", "bad = trained & {family}\n    if bad:  #"),
    ("every type uses the all-types model", H, "relative_free = {fam: fit(hidden[fam].train_ids) for fam in FAMILIES}", "relative_free = {fam: in_family for fam in FAMILIES}"),
    ("all-abuse uses a relative-free model", H, "v = type_numbers(~benign, benign, in_family, second, k)", 'v = type_numbers(~benign, benign, relative_free["scraping"], second, k)'),
    ("outlier scores fitted on test accounts", H, "outliers = outlier_scores(base)  #", "outliers = {k: np.resize(v, len(base)) for k, v in outlier_scores(base[te]).items()}  #"),
    ("standard data scored", H, 'benign_mode="messy", habit_scale=habit_scale', 'benign_mode="standard"'),
    ("habit scale dropped", H, 'benign_mode="messy", habit_scale=habit_scale', 'benign_mode="messy"'),
    ("main verdict at 100 flags", H, '"question1": question1(_averaged(main_sets, K))', '"question1": question1(_averaged(main_sets, 100))'),
    ("half and double swapped", H, "main_sets, half, double = (", "main_sets, double, half = ("),
    ("normal instead of t", H, "stats.t.ppf(1 - alpha / 2, n - 1)", "stats.norm.ppf(1 - alpha / 2)"),
    ("one-sided interval", H, "stats.t.ppf(1 - alpha / 2, n - 1)", "stats.t.ppf(1 - alpha, n - 1)"),
    ("population spread", H, "x.std(ddof=1)", "x.std()"),
    ("end at 0 counts as above", H, "if m == leader or not leader_minus[m][\"lo\"] > 0]", "if m == leader or not leader_minus[m][\"lo\"] >= 0]"),
    ("random test looks at the leader only", H, 'if any(d["lo"] > 0 for d in vs_random.values()):', 'if vs_random[leader]["lo"] > 0:'),
    ("question 2 end at 0 counts as better", H, '"better": ci["lo"] > 0}', '"better": ci["lo"] >= 0}'),
    ("one null miss voids", H, '"passed": len(misses) < 2', '"passed": len(misses) < 1'),
    ("three null misses to void", H, '"passed": len(misses) < 2', '"passed": len(misses) < 3'),
    ("null control at 0.05", H, "ci = interval([v - 0.5 for v in values], NULL_ALPHA)", "ci = interval([v - 0.5 for v in values])"),
    ("null control one-sided", H, 'miss = ci["lo"] > 0 or ci["hi"] < 0', 'miss = ci["lo"] > 0'),
    ("void run still gets a verdict text", H, 'if not got["valid"]:', "if False:"),
    ("competitors include other abuse", H, "alone = positive | benign", "alone = positive | benign | True"),
    ("runs from a dirty tree", H, "if tree_changes():", "if False:"),
    ("second run allowed", H, "if _results_path().exists():", "if False:"),
    ("stale check B accepted", H, 'if check.get("code_hash") != check_b.code_hash():', "if False:"),
    ("failure message shows the data", H, "return False, (type(e).__name__, _frames(e))", "return False, (repr(e), _frames(e))"),
    ("late failure shows the data", H, "name = type(e).__name__\n", "name = repr(e)\n"),
    ("frames show the source line", H, "in {f.f_code.co_name}\\n'", "in {f.f_code.co_name} {e}\\n'"),
    ("result can be overwritten", H, "os.link(tmp, path)  #", "os.replace(tmp, path)  #"),
    ("rules changed since check B", H, "    if changed:\n", "    if False:\n"),
    ("habit holders not told apart", H, '"ordinary_habit" if held_habits(seed, a, habit_scale) else "ordinary_no_habit"', '"ordinary_no_habit"'),
    ("holders counted at full scale", H, "held_habits(seed, a, habit_scale)", "held_habits(seed, a)"),
    ("simple measure takes the best seed", H, 'round(math.fsum(v[fam]["pr_auc"] for v in seeds.values()) / len(seeds), 6)', 'max(v[fam]["pr_auc"] for v in seeds.values())'),
    ("README names the wrong half", H, 'X=METHOD_NAMES[reported["half_habits"]["highest"]]', 'X=METHOD_NAMES[reported["double_habits"]["highest"]]'),
]


def run(m):
    name, f, a, b = m
    d = Path(tempfile.mkdtemp(dir=scratch))
    for x in ("src", "tests", "config", "evidence/harder_data"):
        shutil.copytree(repo / x, d / x, ignore=shutil.ignore_patterns("__pycache__"))
    for x in ("pyproject.toml", "PREREGISTRATION.md", ".gitignore"):
        shutil.copy(repo / x, d / x)
    t = (d / f).read_text()
    if t.count(a) != 1:
        return f"STALE   {name} ({t.count(a)})"
    (d / f).write_text(t.replace(a, b))
    git = ["git", "-c", "user.name=x", "-c", "user.email=x@example.invalid", "-c", "core.hooksPath=/dev/null"]
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "copy"]):
        subprocess.run([*git, *c], cwd=d, check=True, capture_output=True)
    r = subprocess.run(
        [str(repo / ".venv/bin/python"), "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests/test_splits.py", "tests/test_harder_data.py"],
        cwd=d, capture_output=True, text=True, env={"PYTHONPATH": str(d / "src"), "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"},
    )
    last = [x for x in r.stdout.splitlines() if x.startswith("FAILED")]
    return f"{'caught ' if r.returncode == 1 and last else 'MISSED ' if r.returncode == 0 else 'ERROR  '} {name}  {last[0][27:110] if last else r.stdout[-200:] if r.returncode else ''}"


todo = [("no change", H, "import argparse\n", "import argparse\n"), *(m for m in M if len(sys.argv) < 4 or any(w in m[0] for w in sys.argv[3:]))]
with ThreadPoolExecutor(8) as ex:
    print("\n".join(ex.map(run, todo)))
