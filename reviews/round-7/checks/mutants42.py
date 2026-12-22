"""Plant one bug at a time in a copy of the API pass; do its tests notice?
usage: mutants42.py REPO SCRATCH [words of the bugs to run]"""

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
E = "src/triage_kit/eval/"
J, L, S, A = E + "llm_journal.py", E + "llm_pass.py", E + "second_stage.py", "src/triage_kit/detectors/llm/anthropic_provider.py"
R = "src/triage_kit/report.py"
M = [
    ("no flush to disk", J, "    os.fsync(f.fileno())\n", ""),
    ("no flush", J, "    f.flush()\n    os.fsync(f.fileno())\n", ""),
    ("no lock", J, "fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)", "pass"),
    ("bool is a score", J, "and not isinstance(x, bool) and 0", "and 0"),
    ("no upper limit", J, "0 <= x <= 1", "0 <= x"),
    ("no lower limit", J, "0 <= x <= 1", "x <= 1"),
    ("cut-off line kept", J, 'end = data.rfind(b"\\n") + 1', "end = len(data)"),
    ("prompt hash not compared", J, 'if prompt_hashes.get(d["account_id"]) != d["prompt_sha256"]:', "if False:"),
    ("settings not compared", J, "            if differ:\n", "            if False:\n"),
    ("only shared settings compared", J, "if k not in d or k not in want or d[k] != want[k]", "if k in d and k in want and d[k] != want[k]"),
    ("bad line skipped", J, '            raise Refused(f"the journal has an unreadable line {number}")', "            continue"),
    ("refusal read as a reply", L, 'if resp.stop_reason == "refusal":', "if False:"),
    ("cut-off reply read", L, 'if resp.stop_reason == "max_tokens":', "if False:"),
    ("unknown stop reason accepted", L, 'if resp.stop_reason not in ("end_turn", "stop_sequence") or not m:', "if not m:"),
    ("402 goes on", L, "(400, 401, 402, 403, 404, 413)", "(400, 401, 403, 404, 413)"),
    ("413 goes on", L, "(400, 401, 402, 403, 404, 413)", "(400, 401, 402, 403, 404)"),
    ("six errors to stop", L, "ERRORS_IN_A_ROW = 5", "ERRORS_IN_A_ROW = 6"),
    ("four errors to stop", L, "ERRORS_IN_A_ROW = 5", "ERRORS_IN_A_ROW = 4"),
    ("errors counted in total", L, 'errors = errors + 1 if row["status"] == "error" else 0', 'errors = errors + (row["status"] == "error")'),
    ("one worker too many", L, "while len(running) < workers and", "while len(running) <= workers and"),
    ("everything handed out", L, "while len(running) < workers and not", "while not"),
    ("saved after more is handed out", L, "                save(row)\n", "                pool.submit(save, row)\n"),
    ("bug swallowed", L, "    if bug:\n        raise bug\n", ""),
    ("goes on after a bug", L, "not (failed or bug or stop.is_set())", "not (failed or stop.is_set())"),
    ("Ctrl-C ends as done", L, "        return 130\n", "        return 0\n"),
    ("error message printed", L, "API error: {name} (status", "API error: {error} (status"),
    ("errors not asked again", L, 'again = {"error"} | (set', "again = set() | (set"),
    ("--retry-failed ignored", L, "if a.retry_failed else set()", "if False else set()"),
    ("journal not cut back", L, "            journal.truncate(whole)\n", ""),
    ("client made before the journal is read", L, "            raw = journal_path.read_bytes()", "            (client_factory or anthropic_provider._make_real_client)()\n            raw = journal_path.read_bytes()"),
    ("dry run leaves a journal", L, "if a.yes else nullcontext() as journal", "if True else nullcontext() as journal"),
    ("prompt version ignored", L, "render_prompt(by_id[x], a.prompt_version)", "render_prompt(by_id[x])"),
    ("v2 overwrites v1", L, '("" if a.prompt_version == "v1" else "_v2")', '""'),
    ("tokens of the last attempt only", L, '"tokens_in_total": sum(r["tokens_in"] for r in rows)', '"tokens_in_total": sum(r["tokens_in"] for r in latest.values())'),
    ("complete with errors in it", L, 'x in latest and latest[x]["status"] != "error" for x in all_ids', "x in latest for x in all_ids"),
    ("complete after a pilot", L, "for x in all_ids),", "for x in test_ids),"),
    ("bundle written in place", L, "tmp = path.with_name(path.name + \".tmp\")", "tmp = path"),
    ("projection for the asked only", L, 'mean_in * b["n_test"], mean_out * b["n_test"]', 'mean_in * b["n_asked"], mean_out * b["n_asked"]'),
    ("placeholder mark lost", L, '    unit = f"{prices[\'currency\']}{tag}"', '    unit = f"{prices[\'currency\']}"'),
    ("fallback attempts not counted", A, "counted = attempts or [resp.usage]", "counted = [resp.usage]"),
    ("any attempt is a fallback", A, 'any(u.type == "fallback_message" for u in attempts)', "bool(attempts)"),
    ("model asked for, not answered", A, 'getattr(resp, "model", None)', "self.model"),
    ("no score ranks at 0.5", S, "no_score = -1.0 if api else 0.5", "no_score = 0.5"),
    ("no score ranks at 0", S, "no_score = -1.0 if api else 0.5", "no_score = 0.0 if api else 0.5"),
    ("subagent ranks last too", S, "no_score = -1.0 if api else 0.5", "no_score = -1.0"),
    ("partial bundle used", S, 'if b.get("complete") is not True:', "if False:"),
    ("other data used", S, 'if b.get("events_sha256") != hashlib.sha256(events).hexdigest():', "if False:"),
    ("API result over the subagent one", S, "name = f\"second_stage_api_{model.replace('/', '_')}.json\"", 'name = "second_stage.json"'),
    # added after the round 7 review
    ("no stop on replies without a score", L, " or unscored >= UNSCORED_IN_A_ROW", ""),
    ("21 unscored to stop", L, "UNSCORED_IN_A_ROW = 20", "UNSCORED_IN_A_ROW = 21"),
    ("19 unscored to stop", L, "UNSCORED_IN_A_ROW = 20", "UNSCORED_IN_A_ROW = 19"),
    ("unscored counted in total", L, 'unscored = 0 if row["status"] == "ok" else unscored + 1', 'unscored = unscored + (row["status"] != "ok")'),
    ("error printed before the save", L, 'notes.append(f"API error:', 'print(f"API error:'),
    ("account not named", L, " on account {account_id}", ""),
    ("second Ctrl-C ignored", L, "            os._exit(130)\n", "            pass\n"),
    ("closed stderr breaks Ctrl-C", L, "with suppress(OSError):", "with nullcontext():"),
    ("negative limit accepted", L, "type=_zero_or_more", "type=int"),
    ("estimate leaves the prompt out", L, "with prompt {a.prompt_version}, ", "with "),
    ("mixed settings compared", S, "for key in API_SETTINGS:", "for key in ():"),
    ("effort may differ", S, '("max_tokens", "effort", "fallbacks")', '("max_tokens", "fallbacks")'),
    ("settings not in the result", S, "result.update({key: first.get(key) for key in API_SETTINGS})", "pass"),
    ("tokens per scored account", R, 'n = b["n_asked"] if asked else b["n_scored"]', 'n = b["n_scored"]'),
    ("division by zero", R, 'b.get("tokens_in_total") is None or not n', 'b.get("tokens_in_total") is None'),
    ("partial pass not said", R, 'partial = "" if b["complete"] else', 'partial = "" if True else'),
    ("failures not said", R, '        if "n_asked" in b:\n            out.append(_coverage(b))\n', ""),
    ("no token counts, always", R, 'if b.get("tokens_in_total") is None\n                    else ""', 'if True\n                    else ""'),
]


def run(m):
    name, f, a, b = m
    d = Path(tempfile.mkdtemp(dir=scratch, prefix="mut42_"))
    for x in ("src", "tests", "config"):
        shutil.copytree(repo / x, d / x, ignore=shutil.ignore_patterns("__pycache__"))
    for x in ("pyproject.toml", "PREREGISTRATION.md"):
        shutil.copy(repo / x, d / x)
    t = (d / f).read_text()
    if t.count(a) != 1:
        return f"STALE   {name} ({t.count(a)})"
    (d / f).write_text(t.replace(a, b))
    tests = ["test_llm.py", "test_llm_pass.py", "test_llm_pass_resume.py", "test_llm_pass_review.py", "test_second_stage_reviewer.py"]
    try:
        r = subprocess.run(
            [str(repo / ".venv/bin/python"), "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *(f"tests/{x}" for x in tests)],
            cwd=d, capture_output=True, text=True, timeout=150, env={"PYTHONPATH": str(d / "src"), "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"},
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return f"caught  {name}  (the tests hang)"
    finally:
        shutil.rmtree(d)
    last = [x for x in r.stdout.splitlines() if x.startswith("FAILED")]
    word = "caught " if r.returncode == 1 and last else "MISSED " if r.returncode == 0 else "ERROR  "
    return f"{word} {name}  {last[0][:110] if last else r.stdout[-200:] if r.returncode else ''}"


todo = [("no change", L, "import argparse\n", "import argparse\n"), *(m for m in M if len(sys.argv) < 4 or any(w in m[0] for w in sys.argv[3:]))]
with ThreadPoolExecutor(7) as ex:
    for line in ex.map(run, todo):
        print(line, flush=True)
