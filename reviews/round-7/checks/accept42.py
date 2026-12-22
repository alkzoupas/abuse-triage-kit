"""Coordinator check of story 42, written from the brief before the code was seen.

usage: accept42.py SRC [OLD_SRC]     SRC is the src folder to test, OLD_SRC the one before the story
A fake client stands in for the API. No network, no key, seed 5 only.
"""

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FAKE_KEY = "not-a-key-KEYMARK"
BASE = ["--seed", "5", "--s", "1.0", "--n", "1500", "--model", "example-llm"]
JOURNAL, BUNDLE = "llm_pass_example-llm.jsonl", "llm_bundle_example-llm.json"

CHILD = r'''
import hashlib, json, os, re, sys, threading, time, types
from types import SimpleNamespace as NS
conf = json.loads(os.environ["FAKE"])
A = types.ModuleType("anthropic")
class AnthropicError(Exception): pass
class APIError(AnthropicError):
    def __init__(self, message="MSGMARK"): super().__init__(message); self.message = message
class APIStatusError(APIError):
    def __init__(self, code): super().__init__(); self.status_code = code; self.request_id = "req_x"
class APIConnectionError(APIError): pass
class APITimeoutError(APIConnectionError): pass
class BadRequestError(APIStatusError): pass
class AuthenticationError(APIStatusError): pass
class PermissionDeniedError(APIStatusError): pass
class NotFoundError(APIStatusError): pass
class RateLimitError(APIStatusError): pass
class InternalServerError(APIStatusError): pass
for c in (AnthropicError, APIError, APIStatusError, APIConnectionError, APITimeoutError, BadRequestError,
          AuthenticationError, PermissionDeniedError, NotFoundError, RateLimitError, InternalServerError):
    setattr(A, c.__name__, c)
def real(*a, **k): raise RuntimeError("a real client was asked for")
A.Anthropic = real
sys.modules["anthropic"] = A
KIND = {400: BadRequestError, 401: AuthenticationError, 403: PermissionDeniedError, 404: NotFoundError,
        429: RateLimitError, 500: InternalServerError}
lock, live, peak, count = threading.Lock(), 0, 0, 0
log = os.open(conf["log"], os.O_APPEND | os.O_CREAT | os.O_WRONLY)
def create(**kw):
    global live, peak, count
    prompt = kw["messages"][0]["content"]
    aid = re.search(r"^id=(\S+) created=", prompt, re.M).group(1)
    with lock:
        live += 1; peak = max(peak, live); n = count; count += 1
        os.write(log, (json.dumps({"id": aid, "v2": "of any kind" not in prompt, "peak": peak}) + "\n").encode())
    try:
        h = int(hashlib.sha256(aid.encode()).hexdigest(), 16)
        time.sleep(conf.get("delay", 0) * (1 + h % 3))
        plan = conf.get("plan", {}); p = plan.get(aid, plan.get("#%d" % n, plan.get("*", {})))
        if "code" in p:
            raise APITimeoutError() if p["code"] == 0 else KIND.get(p["code"], APIStatusError)(p["code"])
        if p.get("bug"): raise ZeroDivisionError("bug")
        text = p.get("text", json.dumps({"verdict": "flag", "score": round(h % 1000 / 1000, 3), "rationale": "RATMARK"}))
        it = p.get("iterations")
        usage = NS(input_tokens=100 + h % 7, output_tokens=10 + h % 5, iterations=[NS(**x) for x in it] if it else None)
        return NS(content=[NS(type="text", text=text)], stop_reason=p.get("stop", "end_turn"), stop_details=None,
                  model=p.get("model", kw["model"]), usage=usage)
    finally:
        with lock: live -= 1
client = NS(messages=NS(create=create), beta=NS(messages=NS(create=create)))
def factory():
    with open(conf["log"] + ".made", "a") as f: f.write("x")
    return client
from triage_kit.eval import llm_pass
sys.exit(llm_pass.main(sys.argv[1:], env={"ANTHROPIC_API_KEY": conf["fake_key"]}, client_factory=factory))
'''

SRC = OLD = ""
fails: list[str] = []
outputs: list[str] = []


def check(name: str, ok: object, info: object = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"   {str(info)[:300]}"), flush=True)
    if not ok:
        fails.append(name)


class Box:
    """One results folder with its own call log. The data folder is shared."""

    def __init__(self, root: Path, data: Path) -> None:
        self.root, self.data, self.log = root, data, root / "calls.log"
        root.mkdir(parents=True)

    def cmd(self, *extra: str) -> list[str]:
        return [sys.executable, "-c", CHILD, *BASE, "--data-root", str(self.data), "--results-root", str(self.root / "res"), *extra]

    def variables(self, **conf: object) -> dict[str, str]:
        fake = {"log": str(self.log), "fake_key": FAKE_KEY, **conf}
        return {**os.environ, "PYTHONPATH": SRC, "OMP_NUM_THREADS": "1", "FAKE": json.dumps(fake)}

    def run(self, *extra: str, **conf: object) -> subprocess.CompletedProcess[str]:
        r = subprocess.run(self.cmd(*extra), env=self.variables(**conf), capture_output=True, text=True, cwd=self.root, timeout=120)
        outputs.append(r.stdout + r.stderr)
        return r

    def start(self, *extra: str, **conf: object) -> subprocess.Popen[bytes]:
        return subprocess.Popen(self.cmd(*extra), env=self.variables(**conf), cwd=self.root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def calls(self) -> list[dict]:
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def made(self) -> int:
        p = Path(str(self.log) + ".made")
        return len(p.read_text()) if p.exists() else 0

    def file(self, name: str) -> Path:
        hits = list((self.root / "res").rglob(name))
        return hits[0] if hits else self.root / "missing"

    def saved(self) -> dict[str, dict]:
        """Whole journal lines, the latest per account."""
        p, out = self.file(JOURNAL), {}
        if p.exists():
            for line in p.read_bytes().split(b"\n")[:-1]:
                d = json.loads(line)
                if d["kind"] == "call":
                    out[d["account_id"]] = d
        return out

    def wait_for(self, p: subprocess.Popen[bytes], n: int) -> None:
        while p.poll() is None and len(self.saved()) < n:
            time.sleep(0.003)

    def bundle(self, name: str = BUNDLE) -> dict:
        p = self.file(name)
        return json.loads(p.read_text()) if p.exists() else {}


def kill_loop(b: Box, clean: bytes) -> None:
    rng, kills, bad, done = random.Random(7), 0, [], None
    for _ in range(40):
        before, n0 = set(b.saved()), len(b.calls())
        p = b.start("--limit", "150", "--workers", "6", "--yes", delay=0.02)
        b.wait_for(p, len(before) + rng.randint(1, 25))
        done = p.poll()
        if done is None:
            p.send_signal(signal.SIGKILL)
            kills += 1
        p.wait()
        bad += [c["id"] for c in b.calls()[n0:] if c["id"] in before]
        if done is not None:
            break
    calls = [c["id"] for c in b.calls()]
    check("killed several times, then finished", kills >= 4 and done == 0, (kills, done))
    check("no saved account is asked again after a kill", kills and not bad, bad[:5])
    check("each kill loses at most the calls in flight", kills and len(calls) - len(set(calls)) <= 6 * kills, (len(calls), len(set(calls)), kills))
    same = clean and b.file(BUNDLE).exists() and b.file(BUNDLE).read_bytes() == clean
    check("the bundle after kills equals an uninterrupted one, byte for byte", kills and same)


def replies(b: Box, ids: list[str]) -> None:
    good = '{"verdict": "flag", "score": %s, "rationale": "x"}'
    cases = [
        ("ok", 0.0, {"text": good % "0"}),
        ("ok", 1.0, {"text": good % "1"}),
        ("ok", 0.25, {"text": "Sure.\n```json\n" + good % "0.25" + "\n```"}),
        *[("malformed", None, {"text": good % x}) for x in ("NaN", "Infinity", "85", "-0.1", "true", '"0.5"', "null", "1e999")],
        ("malformed", None, {"text": '{"verdict": "flag", "rationale": "x"}'}),
        ("malformed", None, {"text": ""}),
        ("malformed", None, {"text": "[0.5]"}),
        ("malformed", None, {"text": good % "0.2" + "\n" + good % "0.9"}),
        ("refused", None, {"stop": "refusal", "text": good % "0.3"}),
        ("truncated", None, {"stop": "max_tokens", "text": good % "0.3"}),
        ("malformed", None, {"stop": "something_new", "text": good % "0.3"}),
        ("error", None, {"code": 529}),
        ("error", None, {"code": 0}),
    ]
    plan = {a: c[2] for a, c in zip(ids, cases, strict=False)}
    fb = ids[len(cases)]
    attempts = [("message", 1000, 5, "example-llm"), ("fallback_message", 2000, 50, "other-llm")]
    plan[fb] = {"model": "other-llm", "iterations": [dict(zip(("type", "input_tokens", "output_tokens", "model"), x, strict=True)) for x in attempts]}
    r = b.run("--limit", "40", "--workers", "1", "--yes", plan=plan)
    s, bd = b.saved(), b.bundle()
    check("a pass with bad replies ends normally", r.returncode == 0, r.stderr[-300:])
    got = {a: (s.get(a, {}).get("status"), s.get(a, {}).get("score")) for a in ids[: len(cases)]}
    wrong = [(c[2], got[a]) for a, c in zip(ids, cases, strict=False) if got[a] != (c[0], c[1])]
    check("every kind of reply gets the right status and score", not wrong, wrong)
    bad = {a: c[0] for a, c in zip(ids, cases, strict=False) if c[0] != "ok"}
    check("failed accounts are named and never scored", bd.get("unscored") == bad and not set(bad) & set(bd.get("scores", {})), bd.get("unscored"))
    f = s.get(fb, {})
    check("a fallback answer is recorded with all its tokens", (f.get("served_by"), f.get("fell_back"), f.get("tokens_in"), f.get("tokens_out")) == ("other-llm", True, 3000, 55), f)
    check("the bundle counts who answered", bd.get("n_fell_back") == 1 and bd.get("served_by", {}).get("other-llm") == 1, bd.get("served_by"))
    part = bd.get("complete") is False and bd.get("n_scored") == len(bd.get("scores", {})) == 40 - len(bad)
    check("a partial pass is not complete", part, (bd.get("n_scored"), bd.get("n_asked")))
    t0, n0 = bd.get("tokens_in_total", 0), len(b.calls())
    b.run("--limit", "40", "--yes")
    again = {c["id"] for c in b.calls()[n0:]}
    check("a restart asks only the calls that failed", again == {a for a, k in bad.items() if k == "error"}, len(again))
    n1 = len(b.calls())
    b.run("--limit", "40", "--retry-failed", "--yes")
    again = {c["id"] for c in b.calls()[n1:]}
    check("--retry-failed asks the other failures too", again == {a for a, k in bad.items() if k != "error"}, len(again))
    bd = b.bundle()
    check("earlier attempts still count as spent tokens", bd.get("tokens_in_total", 0) > t0 and bd.get("unscored") == {}, (t0, bd.get("tokens_in_total")))


def refusals(b: Box) -> None:
    b.run("--limit", "10", "--yes")
    made, n = b.made(), len(b.calls())
    text = b.file(JOURNAL).read_bytes() if b.file(JOURNAL).exists() else b""
    for name, extra in {"effort": ["--effort", "high"], "max tokens": ["--max-tokens", "999"], "fallbacks": ["--no-fallbacks"]}.items():
        r = b.run("--limit", "20", "--yes", *extra)
        check(f"other {name}: refused before a client exists", r.returncode == 2 and b.made() == made and len(b.calls()) == n, (r.returncode, r.stdout[-200:]))
    n = len(b.calls())
    r = b.run("--limit", "10", "--prompt-version", "v2", "--yes")
    v2 = b.calls()[n:]
    own = b.bundle("llm_bundle_example-llm_v2.json").get("prompt_version") == "v2"
    check("v2 is its own pass with its own files", r.returncode == 0 and len(v2) == 10 and all(c["v2"] for c in v2) and own, len(v2))
    if not text:
        check("a journal exists", False)
        return
    check("the v1 journal is untouched by all that", b.file(JOURNAL).read_bytes() == text)
    lines = text.split(b"\n")
    last = lines[-2] + b"\n"
    head, bad = text[: len(text) - len(last)], []
    for cut in (1, 2, len(last) // 2, len(last) - 1):
        b.file(JOURNAL).write_bytes(head + last[:cut])
        n = len(b.calls())
        r = b.run("--limit", "10", "--yes")
        whole = b.file(JOURNAL).read_bytes()
        clean = whole.startswith(head) and len(whole.split(b"\n")) == len(lines) and all(json.loads(x) for x in whole.split(b"\n")[:-1])
        if r.returncode or len(b.calls()) - n != 1 or not clean:
            bad.append((cut, r.returncode, len(b.calls()) - n))
    check("a cut-off last line costs one call and is cleaned up", not bad, bad)
    n = len(b.calls())
    b.file(JOURNAL).write_bytes(lines[0] + b"\n{broken\n" + b"\n".join(lines[1:]))
    r = b.run("--limit", "20", "--yes")
    check("damage in the middle is refused", r.returncode != 0 and len(b.calls()) == n, r.returncode)
    b.file(JOURNAL).write_bytes(text)
    ev = next(b.data.rglob("events.jsonl"))
    old = ev.read_bytes()
    ev.write_bytes(b"\n".join(old.rstrip(b"\n").split(b"\n")[:-1]) + b"\n")  # one event fewer, still valid data
    r = b.run("--limit", "20", "--yes")
    check("changed data is refused", r.returncode == 2 and len(b.calls()) == n, (r.returncode, r.stderr[-200:]))
    ev.write_bytes(old)


def errors(mk) -> None:
    for code in (400, 401, 402, 403, 404, 413):
        b = mk(f"e{code}")
        r = b.run("--limit", "60", "--workers", "3", "--yes", plan={"#10": {"code": code}}, delay=0.004)
        s, n = b.saved(), len(b.calls())
        kept = len(s) == n - 1 and all(d["status"] == "ok" for d in s.values())
        check(f"{code} stops the pass and keeps what was paid for", r.returncode == 1 and n <= 14 and kept, (r.returncode, n, len(s)))
    b = mk("e529")
    r = b.run("--limit", "200", "--workers", "1", "--yes", plan={"*": {"code": 529}})
    check("five failures in a row stop the pass", r.returncode == 1 and len(b.calls()) == 5, (r.returncode, len(b.calls())))
    b = mk("emix")
    r = b.run("--limit", "40", "--workers", "1", "--yes", plan={f"#{i}": {"code": 529} for i in (0, 1, 2, 3, 5, 6, 7, 8)})
    check("failures with a success between them do not", r.returncode == 0 and len(b.calls()) == 40, (r.returncode, len(b.calls())))
    b = mk("ebug")
    r = b.run("--limit", "40", "--workers", "2", "--yes", plan={"#9": {"bug": True}}, delay=0.004)
    raised = r.returncode not in (0, 2) and "ZeroDivisionError" in r.stderr
    check("a bug raises, and the finished calls are kept", raised and len(b.saved()) == len(b.calls()) - 1, (r.returncode, len(b.saved()), len(b.calls())))


def together(mk) -> None:
    b = mk("two")
    p = b.start("--limit", "150", "--workers", "5", "--yes", delay=0.02)
    b.wait_for(p, 5)
    other = Path(str(b.log) + "2")
    r = subprocess.run(b.cmd("--limit", "150", "--yes"), env=b.variables(log=str(other)), capture_output=True, text=True, cwd=b.root)
    alive = p.poll() is None
    quiet = not other.exists() or not other.read_text()
    check("a second pass at the same time is refused before any call", alive and r.returncode != 0 and quiet, (alive, r.returncode, r.stderr[-200:]))
    p.wait()
    peak = max((c["peak"] for c in b.calls()), default=0)
    check("calls overlap, never more than --workers", 2 <= peak <= 5, peak)
    b = mk("int")
    p = b.start("--limit", "150", "--workers", "4", "--yes", delay=0.02)
    b.wait_for(p, 10)
    p.send_signal(signal.SIGINT)
    check("Ctrl-C saves the running calls and exits 130", p.wait() == 130 and 10 <= len(b.saved()) == len(b.calls()) < 150, (p.returncode, len(b.saved()), len(b.calls())))


def second_stage(b: Box) -> None:
    from triage_kit.eval.truth import load_truth

    where = b.root / "cwd"
    where.mkdir()
    (where / "data").symlink_to(b.data)
    (where / "results").symlink_to(b.root / "res")

    def ss(src: str, *extra: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "triage_kit.eval.second_stage", *BASE, "--boot", "20", *extra]
        return subprocess.run(cmd, env={**os.environ, "PYTHONPATH": src, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, cwd=where)

    b.run("--limit", "10", "--yes")
    r = ss(SRC, "--reviewer", "api")
    none = not b.file("second_stage_api_example-llm.json").exists()
    check("second_stage refuses a partial API bundle", r.returncode == 2 and none, (r.returncode, r.stderr[-200:]))
    # Every reply is 0.1, but takeover accounts are refused. At 0.5 they would rank first. Last, they add nothing.
    labels = load_truth(next(b.data.rglob("events.jsonl")).parent).labels
    plan = {"*": {"text": '{"score": 0.1}'}, **{a: {"stop": "refusal", "text": ""} for a, v in labels.items() if v.get("family") == "ato"}}
    b.file(JOURNAL).unlink(missing_ok=True)
    r = b.run("--yes", plan=plan)
    bd = b.bundle()
    refused = bd.get("unscored", {})
    check("a full pass is complete although some were refused", r.returncode == 0 and bd.get("complete") is True and len(refused) > 5, (r.returncode, len(refused)))
    r = ss(SRC, "--reviewer", "api")
    p = b.file("second_stage_api_example-llm.json")
    cells = json.loads(p.read_text())["cells"] if p.exists() else []
    got = [c["stage2"]["llm:v1"]["added_recall"] for c in cells if c["family"] == "ato"]
    check("refused accounts rank last in the second stage", r.returncode == 0 and got and max(got) == 0, (r.returncode, got, r.stderr[-200:]))
    if OLD:
        everyone = sorted({c["id"] for c in b.calls()})
        for v in ("", "_v2"):  # one account in 50 has no score, as in a real subagent bundle
            sc = {a: int(hashlib.sha256((a + v).encode()).hexdigest(), 16) % 1000 / 1000 for i, a in enumerate(everyone) if i % 50}
            (b.file(BUNDLE).parent / f"llm_bundle_subagent_example-llm{v}.json").write_text(json.dumps({"scores": sc}))
        res = []
        for src in (OLD, SRC):
            r = ss(src)
            p = b.file("second_stage.json")
            res.append(p.read_bytes() if p.exists() else r.stderr[-200:].encode())
            p.unlink(missing_ok=True)
        check("the subagent path writes the same bytes as before the story", res[0] == res[1] and res[0].startswith(b"{"), res[1][:200])


def main() -> int:
    global SRC, OLD
    SRC, OLD = str(Path(sys.argv[1]).resolve()), str(Path(sys.argv[2]).resolve()) if len(sys.argv) > 2 else ""
    sys.path.insert(0, SRC)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        data = root / "data"

        def mk(name: str, where: Path = data) -> Box:
            return Box(root / name, where)

        first = mk("clean")
        r = first.run("--limit", "150", "--workers", "1", "--yes")
        check("a plain pass works", r.returncode == 0 and len(first.calls()) == 150, r.stderr[-300:])
        clean = first.file(BUNDLE).read_bytes() if first.file(BUNDLE).exists() else b""
        ids = sorted(c["id"] for c in first.calls())
        dry = mk("dry")
        r = dry.run("--limit", "20")
        check("without --yes nothing is called or saved", r.returncode == 0 and not dry.made() and not dry.file(JOURNAL).exists(), r.returncode)
        n = len(first.calls())
        r = first.run("--limit", "150", "--yes")
        check("a finished pass asks for nothing", r.returncode == 0 and len(first.calls()) == n)
        shutil.copytree(data, root / "data2")  # the check that changes the data gets its own copy
        jobs = [
            lambda: kill_loop(mk("kill"), clean),
            lambda: replies(mk("replies"), ids),
            lambda: refusals(mk("refuse", root / "data2")),
            lambda: errors(mk),
            lambda: together(mk),
            lambda: second_stage(mk("second")),
        ]
        with ThreadPoolExecutor(6) as ex:
            for f in [ex.submit(j) for j in jobs]:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    check("a check ran to its end", False, repr(e))
        text = "".join(outputs) + "".join(p.read_text() for p in root.rglob("llm_*.json*"))
        marks = [m for m in ("KEYMARK", "MSGMARK", "RATMARK", "TIMELINE") if m in text]
        check("no key, error message or rationale in any output or file", not marks, marks)
    print(f"{len(fails)} failed")
    return bool(fails)


if __name__ == "__main__":
    sys.exit(main())
