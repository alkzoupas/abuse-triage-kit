"""Run the API pass through the real anthropic SDK against a fake server on this machine.

usage: python real_sdk.py SRC      with a Python that has anthropic installed
Nothing leaves the machine and nothing is billed: the base URL is 127.0.0.1 and the key is made up.
"""

import json
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SRC = str(Path(sys.argv[1]).resolve())
MODEL = "example-llm"
seen: list[dict] = []
plan: dict[int, dict] = {}  # by order of first request for an account
order: dict[str, int] = {}
lock = threading.Lock()
fails: list[str] = []


def check(name: str, ok: object, info: object = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"   {str(info)[:400]}"), flush=True)
    if not ok:
        fails.append(name)


class Api(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        m = re.search(r"^id=(\S+) created=", body["messages"][0]["content"], re.M)
        aid = m.group(1) if m else "?"
        with lock:
            n = order.setdefault(aid, len(order))
            seen.append({"id": aid, "n": n, "path": self.path, "beta": self.headers.get("anthropic-beta"), "keys": sorted(body), "fallbacks": body.get("fallbacks"), "effort": body.get("output_config")})
        p = plan.get(n, {})
        if p.get("drop"):
            self.close_connection = True
            self.connection.close()
            return
        code = p.get("code", 200)
        if code != 200:
            out = {"type": "error", "error": {"type": p.get("type", "api_error"), "message": "MSGMARK"}, "request_id": "req_1"}
        else:
            text = json.dumps({"verdict": "flag", "score": 0.5, "rationale": "RATMARK"})
            usage = {"input_tokens": 100, "output_tokens": 10, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
            out = {
                "id": f"msg_{n}", "type": "message", "role": "assistant", "model": p.get("model", MODEL),
                "content": p.get("content", [{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": text}]),
                "stop_reason": p.get("stop", "end_turn"), "stop_sequence": None, "usage": {**usage, **p.get("usage", {})}, **p.get("more", {}),
            }  # fmt: skip
        raw = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.send_header("request-id", "req_1")
        if code != 200:
            self.send_header("retry-after-ms", "1")
        self.end_headers()
        self.wfile.write(raw)


def go(root: Path, port: int, name: str, *extra: str) -> tuple[subprocess.CompletedProcess[str], dict[str, dict], dict]:
    seen.clear()
    order.clear()
    cmd = [sys.executable, "-m", "triage_kit.eval.llm_pass", "--seed", "5", "--s", "1.0", "--n", "1500", "--model", MODEL, "--yes",
           "--workers", "1", "--data-root", str(root / "data"), "--results-root", str(root / name), *extra]  # fmt: skip
    # a clean set of variables and an empty home: no real key or sign-in can be found
    clean = {"PATH": "/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": SRC, "OMP_NUM_THREADS": "2",
             "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_API_KEY": "not-a-key-KEYMARK"}  # fmt: skip
    r = subprocess.run(cmd, env=clean, capture_output=True, text=True, cwd=root, timeout=120)
    j = list((root / name).rglob("llm_pass_*.jsonl"))
    rows = [json.loads(x) for x in j[0].read_text().splitlines()] if j else []
    b = list((root / name).rglob("llm_bundle_*.json"))
    text = r.stdout + r.stderr + "".join(p.read_text() for p in [*j, *b])
    marks = [m for m in ("KEYMARK", "MSGMARK", "RATMARK") if m in text]
    check(f"{name}: no key, error message or rationale leaks", not marks, marks)
    return r, {x["account_id"]: x for x in rows if x["kind"] == "call"}, json.loads(b[0].read_text()) if b else {}


def main() -> int:
    import anthropic

    print("anthropic", anthropic.__version__)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    text = [{"type": "text", "text": '{"score": 0.7}'}]
    step = {"input_tokens": 100, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        plan.clear()
        plan.update({
            2: {"stop": "refusal", "content": [], "more": {"stop_details": {"type": "refusal", "category": "cyber", "explanation": None}}},
            3: {"stop": "max_tokens", "content": [{"type": "text", "text": '{"score": 0.'}]},
            4: {"model": "other-llm", "content": [{"type": "fallback", "from": {"model": MODEL}, "to": {"model": "other-llm"}}, *text],
                "usage": {"iterations": [{"type": "message", "model": MODEL, **step}, {"type": "fallback_message", "model": "other-llm", **step, "input_tokens": 300, "output_tokens": 40}]}},
            5: {"usage": {"iterations": None}},
            6: {"code": 529, "type": "overloaded_error"},
            7: {"drop": True},
            8: {"code": 429, "type": "rate_limit_error"},
            9: {"stop": "a_new_reason"},
        })  # fmt: skip
        r, s, b = go(root, port, "mixed", "--limit", "14")
        ids = {n: a for a, n in order.items()}
        got = {n: s.get(ids.get(n, ""), {}) for n in range(14)}
        want = {2: "refused", 3: "truncated", 6: "error", 7: "error", 8: "error", 9: "malformed"}
        wrong = {n: got[n].get("status") for n in range(14) if got[n].get("status") != want.get(n, "ok")}
        check("mixed: ends normally", r.returncode == 0, r.stdout[-300:] + r.stderr[-300:])
        check("mixed: every real SDK reply and error gets the right status", not wrong, wrong)
        f = got[4]
        check("mixed: a fallback is seen through the SDK's own types", (f.get("fell_back"), f.get("served_by"), f.get("tokens_in"), f.get("tokens_out")) == (True, "other-llm", 400, 41), f)
        check("mixed: plain replies did not fall back", not any(got[n].get("fell_back") for n in (0, 1, 5)))
        tries = {n: sum(x["n"] == n for x in seen) for n in range(14)}
        check("mixed: only the SDK retries, two times", {n: t for n, t in tries.items() if t != 1} == {6: 3, 7: 3, 8: 3}, tries)
        check("mixed: the fallback beta and setting are sent", all("server-side-fallback-2026-07-01" in (x["beta"] or "") and x["fallbacks"] == "default" for x in seen), seen[:1])
        check("mixed: nothing unexpected is sent", {tuple(x["keys"]) for x in seen} == {("fallbacks", "max_tokens", "messages", "model")}, {tuple(x["keys"]) for x in seen})
        check("mixed: the bundle is partial and names the failures", b.get("complete") is False and len(b.get("unscored", {})) == len(want), b.get("unscored"))
        plan.clear()
        r, s, b = go(root, port, "mixed", "--limit", "14")
        check("mixed: the next run asks the three failed calls only", r.returncode == 0 and len(seen) == 3 and len(b.get("unscored", {})) == 3, len(seen))
        r, s, b = go(root, port, "plain", "--limit", "5", "--no-fallbacks", "--effort", "low")
        check("plain: --no-fallbacks sends no beta and no fallbacks", r.returncode == 0 and len(s) == 5 and not any(x["beta"] or x["fallbacks"] for x in seen) and all(x["effort"] == {"effort": "low"} for x in seen), seen[:1])
        for code, kind in ((400, "invalid_request_error"), (401, "authentication_error"), (402, "billing_error"), (403, "permission_error"), (404, "not_found_error"), (413, "request_too_large")):
            plan.clear()
            plan[3] = {"code": code, "type": kind}
            r, s, b = go(root, port, f"stop{code}", "--limit", "12")
            check(f"{code}: stops, keeps the three replies before it", r.returncode == 1 and len(s) == 3 and len(seen) == 4, (r.returncode, len(s), len(seen), r.stdout[-200:], r.stderr[-200:]))
    server.shutdown()
    print(f"{len(fails)} failed")
    return bool(fails)


if __name__ == "__main__":
    sys.exit(main())
