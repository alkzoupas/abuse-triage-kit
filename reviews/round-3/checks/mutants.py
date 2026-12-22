"""Plant one bug at a time in a scratch copy and see whether tests/test_takeover_feature.py notices."""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO, S = Path(sys.argv[1]), Path(sys.argv[2]) / "mut"
F, O = "src/triage_kit/detectors/features.py", "src/triage_kit/eval/oracle.py"
FG = 'if e.type != "login_fail":\n            seen_dev.add'
OG = 'if e.type != "login_fail":\n            seen.add'
M = {
    "0 no bug (must pass)": (F, FG, FG),
    "1 feature: original bug": (F, FG, "if True:\n            seen_dev.add"),
    "2 oracle: original bug": (O, OG, "if True:\n            seen.add"),
    "3 feature: only the first device is ever known": (F, FG, "if not seen_dev:\n            seen_dev.add"),
    "4 feature: only login events make a device known": (F, FG, 'if e.type == "login":\n            seen_dev.add'),
    "5 feature: 2-hour window": (F, "x.ts - e.ts <= HOUR", "x.ts - e.ts <= 2 * HOUR"),
    "6 feature: first login counts as new": (F, 'e.type == "login" and seen_dev and', 'e.type == "login" and'),
    "7 feature: payout change ignored": (F, '("profile_update", "payout_change") and x.ts', '("profile_update",) and x.ts'),
    "8 feature: profile update ignored": (F, '("profile_update", "payout_change") and x.ts', '("payout_change",) and x.ts'),
    "9 oracle: only login events make a device known": (O, OG, 'if e.type == "login":\n            seen.add'),
    # Survivors named by the round 3 code review.
    "10 feature: exactly one hour does not count": (F, "x.ts - e.ts <= HOUR", "x.ts - e.ts < HOUR"),
    "11 feature: look-ahead cut to 2 events": (F, "ev[i + 1 : i + 12]", "ev[i + 1 : i + 3]"),
    "12 oracle: first login counts as new": (O, "e.device_id not in seen and seen:", "e.device_id not in seen:"),
    "13 oracle: no one-hour limit": (O, " and x.ts - e.ts < HOUR for x in later", " for x in later"),
}


def run(item):
    name, (path, old, new) = item
    d = S / name.split()[0]
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(REPO / "src", d / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(REPO / "tests", d / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    t = (d / path).read_text()
    assert t.count(old) == 1, (name, t.count(old))
    (d / path).write_text(t.replace(old, new))
    env = {**os.environ, "PYTHONPATH": str(d / "src"), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([str(REPO / ".venv/bin/python"), "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_takeover_feature.py"], cwd=d, env=env, capture_output=True, text=True)
    return name, r.returncode, r.stdout.strip().splitlines()[-1]


with ThreadPoolExecutor(4) as ex:
    for name, rc, last in ex.map(run, M.items()):
        print(f"{'caught' if rc == 1 else 'passed' if rc == 0 else 'ERROR'}  {name:52s} {last}")
