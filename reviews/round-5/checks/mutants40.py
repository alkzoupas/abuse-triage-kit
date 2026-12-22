"""Plant one bug at a time in a copy of the messy generator, oracle or check B; do the tests notice?
usage: mutants40.py REPO SCRATCH [words of the bugs to run]"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
G, E = "src/triage_kit/generator/", "src/triage_kit/eval/"
M = [
    ("habits share one stream", G + "habits.py", "SeedSequence([_STREAM, seed, key, index])", "SeedSequence([_STREAM, seed, key])"),
    ("data set seed ignored", G + "habits.py", "SeedSequence([_STREAM, seed, key, index])", "SeedSequence([_STREAM, key, index])"),
    ("scale ignored in the data", G + "habits.py", "if u < share * world.habit_scale:", "if u < share:"),
    ("password never on a new phone", G + "habits.py", "new_phone = bool(rng.random() < 0.3)", "new_phone = bool(rng.random() < 0.0)"),
    ("profile update without new phone", G + "habits.py", "if new_phone and rng.random() < 0.5:", "if rng.random() < 0.5:"),
    ("card amount redrawn each try", G + "habits.py", 's.add("payment_attempt", gap=gap, amount=amount, success=False)', 's.add("payment_attempt", gap=gap, amount=_amount(rng, 30, 0.8), success=False)'),
    ("browser gaps slower", G + "habits.py", "rng.lognormal(np.log(2), 0.9)", "rng.lognormal(np.log(3), 0.9)"),
    ("coupon starts after 10 minutes", G + "habits.py", "_u(rng, 30, 600)", "_u(rng, 600, 1200)"),
    ("coupon success rate", G + "habits.py", "success=bool(rng.random() < 0.8)", "success=bool(rng.random() < 0.6)"),
    ("four-star reviews", G + "habits.py", "rating=5", "rating=4"),
    ("bulk ids restart at one", G + "habits.py", "n = n_listed", "n = 0"),
    ("habit events past the end kept", G + "habits.py", "if e.ts < world.end_ts] for sess in sessions", "] for sess in sessions"),
    ("habits put before the signup session", G + "benign.py", "sessions.extend(extra)", "sessions[:0] = extra"),
    ("standard config names the mode", G + "__init__.py", 'del d["benign_mode"], d["habit_scale"]', 'del d["habit_scale"]'),
    ("last sealed seed open", G + "__init__.py", "range(9101, 9141)", "range(9101, 9140)"),
    ("run without wrap", E + "oracle.py", "(ids[i - 1] + 1) % n_listings", "ids[i - 1] + 1"),
    ("oracle ignores the mode", E + "oracle.py", 'if meta["config"].get("benign_mode") == "messy":', "if False:"),
    ("check 2 one way only", E + "check_b.py", "return max(average_precision(ya, xa), average_precision(ya, -xa))", "return average_precision(ya, xa)"),
    ("check 4 counts everyone", E + "check_b.py", 'np.flatnonzero(of == "benign")', "np.arange(len(of))"),
    ("template_sim left out", E + "check_b.py", "X = np.column_stack([feature_matrix(data), sim])\n    names = [*FEATURE_NAMES, \"template_sim\"]", "X = feature_matrix(data)\n    names = [*FEATURE_NAMES]"),
    ("check 3 uses s = 0.5", E + "check_b.py", '"zero": columns(0.0, "messy")', '"zero": columns(0.5, "messy")'),
    ("any seed may pass check 1", E + "check_b.py", "return bool(groups) and all(g and all(ok(x) for x in g) for g in groups)", "return bool(groups) and any(g and all(ok(x) for x in g) for g in groups)"),
]


def run(m):
    name, f, a, b = m
    d = Path(tempfile.mkdtemp(dir=scratch))
    for x in ("src", "tests", "config"):
        shutil.copytree(repo / x, d / x)
    for x in ("pyproject.toml", "PREREGISTRATION.md"):
        shutil.copy(repo / x, d / x)
    (d / "reviews/round-5/checks").mkdir(parents=True)
    shutil.copy(repo / "reviews/round-5/checks/standard_digests.json", d / "reviews/round-5/checks")
    t = (d / f).read_text()
    if t.count(a) != 1:
        return f"STALE   {name}"
    (d / f).write_text(t.replace(a, b))
    git = ["git", "-c", "user.name=x", "-c", "user.email=x@example.invalid", "-c", "core.hooksPath=/dev/null"]
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "copy"]):  # check B asks git for its commit
        subprocess.run([*git, *c], cwd=d, check=True, capture_output=True)
    r = subprocess.run(
        [str(repo / ".venv/bin/python"), "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests/test_habits.py", "tests/test_check_b.py", "tests/test_messy_oracle.py", "tests/test_sealed_seeds.py"],
        cwd=d, capture_output=True, text=True, env={"PYTHONPATH": str(d / "src"), "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"},
    )
    last = [x for x in r.stdout.splitlines() if x.startswith("FAILED")]
    return f"{'caught ' if r.returncode == 1 and last else 'MISSED ' if r.returncode == 0 else 'ERROR  '} {name}  {last[0][:90] if last else r.stdout[-200:] if r.returncode else ''}"


with ThreadPoolExecutor(6) as ex:
    print("\n".join(ex.map(run, [("no change", G + "habits.py", "import hashlib", "import hashlib"), *(m for m in M if len(sys.argv) < 4 or any(w in m[0] for w in sys.argv[3:]))])))
