"""Story 42: the API pass keeps every paid reply and records what each one was.

Dev seed 5 and a fake client only. A fake `anthropic` module stands in for the SDK's errors.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from triage_kit.detectors.llm.anthropic_provider import AnthropicProvider
from triage_kit.detectors.llm.types import LLMResponse
from triage_kit.eval import llm_pass

ROOT = Path(__file__).resolve().parents[1]
KEY = "sk-test-not-a-real-key-123"
RUN = "seed5_s1.00_n1500"
SECRET = "secret-detail-of-the-error"


def reply(score: object = 0.25, stop: str | None = "end_turn", text: str | None = None) -> Any:
    if text is None:
        text = f'{{"verdict": "flag", "score": {score}, "rationale": "why-text"}}'
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        stop_reason=stop,
        model="example-llm",
    )


class Client:
    """`act(i, prompt)` answers call number i (from 1): a response, or an error to raise."""

    def __init__(self, act: Callable[[int, str], Any] | None = None) -> None:
        self.act = act or (lambda i, p: reply())
        self.n = 0
        self.lock = threading.Lock()
        self.messages = self
        self.beta = SimpleNamespace(messages=self)

    def create(self, **kw: Any) -> Any:
        with self.lock:
            self.n += 1
            i = self.n
        got = self.act(i, kw["messages"][0]["content"])
        if isinstance(got, BaseException):
            raise got
        return got


class APIError(Exception):
    pass


class APIStatusError(APIError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"{SECRET} {KEY}")
        self.status_code = status_code


class APIConnectionError(APIError):
    pass


@pytest.fixture(autouse=True)
def _fake_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("anthropic")
    for cls in (APIError, APIStatusError, APIConnectionError):
        setattr(mod, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, "anthropic", mod)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    # a dry run writes the data set once for the whole module
    llm_pass.main(args(root, root / "none", limit=1), env={"ANTHROPIC_API_KEY": KEY})
    return root


def args(data: Path, res: Path, *extra: str, limit: int = 6, yes: bool = False) -> list[str]:
    base = f"--seed 5 --s 1.0 --n 1500 --model example-llm --limit {limit}".split()
    paths = ["--data-root", str(data), "--results-root", str(res)]
    return base + paths + (["--yes"] if yes else []) + list(extra)


def run(data: Path, res: Path, client: Client | None, *extra: str, limit: int = 6) -> int:
    factory = (lambda: client) if client else (lambda: pytest.fail("no client wanted"))
    return llm_pass.main(
        args(data, res, *extra, limit=limit, yes=True),
        env={"ANTHROPIC_API_KEY": KEY},
        client_factory=factory,
    )


def journal(res: Path, suffix: str = "") -> Path:
    return res / RUN / f"llm_pass_example-llm{suffix}.jsonl"


def calls(res: Path, suffix: str = "") -> list[dict[str, Any]]:
    p = journal(res, suffix)
    if not p.exists():
        return []
    whole = p.read_bytes().split(b"\n")[:-1]
    return [d for d in map(json.loads, whole) if d["kind"] == "call"]


def bundle(res: Path, suffix: str = "") -> dict[str, Any]:
    return json.loads((res / RUN / f"llm_bundle_example-llm{suffix}.json").read_text())


# -- journal, resume, bundle --------------------------------------------------------------


def test_journal_and_bundle_of_a_first_pass(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(data_root, tmp_path, Client()) == 0
    events = hashlib.sha256((data_root / RUN / "events.jsonl").read_bytes()).hexdigest()
    first = json.loads(journal(tmp_path).read_text().splitlines()[0])
    assert first == {
        "kind": "settings",
        "run": RUN,
        "model": "example-llm",
        "prompt_version": "v1",
        "max_tokens": 4000,
        "effort": None,
        "fallbacks": True,
        "events_sha256": events,
    }
    lines = calls(tmp_path)
    assert len(lines) == 6
    assert set(lines[0]) == {
        "kind", "account_id", "prompt_sha256", "status", "score", "stop_reason",
        "served_by", "fell_back", "tokens_in", "tokens_out",
    }  # fmt: skip
    text = journal(tmp_path).read_text()
    assert "why-text" not in text and "TIMELINE" not in text
    b = bundle(tmp_path)
    assert b["n_scored"] == b["n_asked"] == 6 and b["n_test"] > 6 and b["complete"] is False
    assert b["events_sha256"] == events and b["unscored"] == {}
    assert b["served_by"] == {"example-llm": 6} and b["n_fell_back"] == 0
    assert (b["max_tokens"], b["effort"], b["fallbacks"]) == (4000, None, True)
    out = capsys.readouterr().out
    assert "6 asked" in out and "6 scored" in out and "100 in" in out and "10 out" in out
    n = b["n_test"]  # the projection is for all of them, at 1 and 5 USD per million tokens
    assert (
        f"Projected for all {n} test accounts: ~{100 * n:,} input tokens, "
        f"~{10 * n:,} output tokens, ~{150 * n / 1e6:.2f} USD"
    ) in out
    assert all("PLACEHOLDER" in line for line in out.splitlines() if "USD" in line)


def test_resume_asks_only_what_is_left_and_estimates_it(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(data_root, tmp_path, Client(), limit=4)
    capsys.readouterr()
    dry = llm_pass.main(args(data_root, tmp_path, limit=10), env={"ANTHROPIC_API_KEY": KEY})
    out = capsys.readouterr().out
    assert dry == 0 and "6 accounts," in out and "4 already saved" in out
    more = Client()
    assert run(data_root, tmp_path, more, "--workers", "2", limit=10) == 0
    assert more.n == 6 and len(calls(tmp_path)) == 10
    assert run(data_root, tmp_path, None, limit=10) == 0  # nothing left: no client at all
    assert bundle(tmp_path)["n_asked"] == 10


def test_only_ok_replies_have_a_score(data_root: Path, tmp_path: Path) -> None:
    cases: list[tuple[Any, str, float | None]] = [
        (reply(0), "ok", 0.0),
        (reply(1, stop="stop_sequence"), "ok", 1.0),
        (reply(text='Sure: {"score": 0.5} done'), "ok", 0.5),
        (reply(stop="refusal"), "refused", None),
        (reply(stop="max_tokens"), "truncated", None),
        (reply(stop="pause_turn"), "malformed", None),
        (reply(stop=None), "malformed", None),
        (reply("true"), "malformed", None),
        (reply('"0.4"'), "malformed", None),
        (reply("NaN"), "malformed", None),
        (reply("Infinity"), "malformed", None),
        (reply(85), "malformed", None),
        (reply(-0.1), "malformed", None),
        (reply(text='{"verdict": "abuse"}'), "malformed", None),
        (reply(text='{"score": 0.1} {"score": 0.9}'), "malformed", None),
        (reply(text="no json"), "malformed", None),
        (reply(text="[0.5]"), "malformed", None),
    ]
    client = Client(lambda i, p: cases[i - 1][0])
    assert run(data_root, tmp_path, client, "--workers", "1", limit=len(cases)) == 0
    assert [(c["status"], c["score"]) for c in calls(tmp_path)] == [c[1:] for c in cases]
    b = bundle(tmp_path)
    assert sorted(b["scores"].values()) == [0.0, 0.5, 1.0] and b["n_scored"] == 3
    assert sorted(b["unscored"].values()).count("malformed") == 12
    assert set(b["scores"]) | set(b["unscored"]) == {c["account_id"] for c in calls(tmp_path)}


def test_retry_failed_and_errors_and_tokens_of_every_line(data_root: Path, tmp_path: Path) -> None:
    first = {1: reply(stop="refusal"), 2: APIConnectionError(), 3: reply(text="nonsense")}
    run(data_root, tmp_path, Client(lambda i, p: first.get(i, reply())), "--workers", "1")
    assert bundle(tmp_path)["complete"] is False
    again = Client()
    run(data_root, tmp_path, again, "--workers", "1")
    assert again.n == 1  # the error only
    retry = Client()
    run(data_root, tmp_path, retry, "--retry-failed", "--workers", "1")
    assert retry.n == 2  # the refused and the malformed one
    b = bundle(tmp_path)
    assert b["n_scored"] == 6 and b["unscored"] == {}
    assert len(calls(tmp_path)) == 9
    assert b["tokens_in_total"] == 8 * 100 and b["tokens_out_total"] == 8 * 10


def test_cut_off_last_line_is_dropped_and_cut_back(data_root: Path, tmp_path: Path) -> None:
    run(data_root, tmp_path, Client())
    p = journal(tmp_path)
    good = p.read_bytes()
    p.write_bytes(good[:-20])
    client = Client()
    assert run(data_root, tmp_path, client) == 0
    assert client.n == 1 and len(calls(tmp_path)) == 6
    assert all(json.loads(line) for line in p.read_bytes().splitlines())


def _edit(line: int, **changes: object) -> Callable[[list[str]], None]:
    def apply(lines: list[str]) -> None:
        lines[line] = json.dumps({**json.loads(lines[line]), **changes})

    return apply


def _drop_effort(lines: list[str]) -> None:
    settings = json.loads(lines[0])
    del settings["effort"]
    lines[0] = json.dumps(settings)


@pytest.mark.parametrize(
    "damage,extra,named",
    [
        (_drop_effort, (), "effort"),
        (_edit(0, temperature=1), (), "temperature"),
        (lambda ls: ls.__setitem__(2, "{broken"), (), "line 3"),
        (lambda ls: ls.__setitem__(-1, "{broken"), (), "line 7"),
        (_edit(1, status="great"), (), "line 2"),
        (_edit(1, score=7), (), "line 2"),
        (_edit(1, prompt_sha256="0" * 64), (), "prompt_sha256"),
        (_edit(0, events_sha256="0" * 64), (), "events_sha256"),
        (lambda ls: None, ("--max-tokens", "900"), "max_tokens"),
        (lambda ls: None, ("--effort", "low"), "effort"),
        (lambda ls: None, ("--no-fallbacks",), "fallbacks"),
    ],
)
def test_refuses_a_journal_that_does_not_fit(
    data_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    damage: Callable[[list[str]], None],
    extra: tuple[str, ...],
    named: str,
) -> None:
    run(data_root, tmp_path, Client())
    p = journal(tmp_path)
    lines = p.read_text().splitlines()
    damage(lines)
    p.write_text("\n".join(lines) + "\n")
    before = p.read_bytes()
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        run(data_root, tmp_path, None, *extra, limit=8)
    assert stop.value.code == 2 and named in capsys.readouterr().out
    assert p.read_bytes() == before


def test_bundle_bytes_do_not_depend_on_reply_order(data_root: Path, tmp_path: Path) -> None:
    def act(i: int, prompt: str) -> Any:
        return reply(int(hashlib.sha256(prompt.encode()).hexdigest()[:2], 16) / 255)

    run(data_root, tmp_path, Client(act), limit=12)
    path = tmp_path / RUN / "llm_bundle_example-llm.json"
    first = path.read_bytes()
    lines = journal(tmp_path).read_text().splitlines()
    body = lines[1:]
    random.Random(1).shuffle(body)
    journal(tmp_path).write_text("\n".join([lines[0], *body]) + "\n")
    path.unlink()
    run(data_root, tmp_path, None, limit=12)
    assert path.read_bytes() == first
    assert sorted(f.name for f in (tmp_path / RUN).iterdir()) == [
        "llm_bundle_example-llm.json",
        "llm_pass_example-llm.jsonl",
    ]


def test_prompt_v2_has_its_own_files(data_root: Path, tmp_path: Path) -> None:
    seen: list[str] = []

    def act(i: int, prompt: str) -> Any:
        seen.append(prompt)
        return reply()

    assert run(data_root, tmp_path, Client(act), "--prompt-version", "v2", limit=2) == 0
    assert "hijacked accounts" not in seen[0]
    assert bundle(tmp_path, "_v2")["prompt_version"] == "v2" and len(calls(tmp_path, "_v2")) == 2
    assert not journal(tmp_path).exists()


def test_workers_must_be_at_least_one(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stop:
        run(data_root, tmp_path, None, "--workers", "0")
    assert stop.value.code == 2 and "at least 1" in capsys.readouterr().err


# -- hand-out and writing -----------------------------------------------------------------


def test_a_crash_while_writing_the_bundle_leaves_the_earlier_one(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run(data_root, tmp_path, Client(), limit=3)
    path = tmp_path / RUN / "llm_bundle_example-llm.json"
    before = path.read_bytes()
    write_text = Path.write_text

    def half_then_die(self: Path, text: str, *a: Any, **k: Any) -> int:
        if self.name.startswith("llm_bundle"):
            write_text(self, text[: len(text) // 2])
            raise OSError("disk full")
        return write_text(self, text, *a, **k)

    monkeypatch.setattr(Path, "write_text", half_then_die)
    with pytest.raises(OSError, match="disk full"):
        run(data_root, tmp_path, Client())
    assert path.read_bytes() == before


@pytest.mark.parametrize("workers", [1, 3, None])
def test_hands_out_no_more_than_workers_and_saves_before_more(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int | None
) -> None:
    n = workers or 4
    handed: list[int] = []
    real = llm_pass.ThreadPoolExecutor

    class Spy(real):  # type: ignore[valid-type, misc]
        def submit(self, *a: Any, **k: Any) -> Any:
            handed.append(len(handed) + 1 - len(calls(tmp_path)))  # this one and unsaved ones
            return super().submit(*a, **k)

    monkeypatch.setattr(llm_pass, "ThreadPoolExecutor", Spy)
    together = threading.Barrier(n, timeout=10)

    def act(i: int, prompt: str) -> Any:
        together.wait()  # passes only if n calls really are running at once
        return reply()

    synced: list[tuple[bool, int]] = []
    fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        synced.append((threading.current_thread() is threading.main_thread(), len(calls(tmp_path))))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    extra = ("--workers", str(workers)) if workers else ()
    assert run(data_root, tmp_path, Client(act), *extra, limit=3 * n) == 0
    assert len(handed) == 3 * n and max(handed) == n
    assert all(main for main, _ in synced)
    assert set(range(1, 3 * n + 1)) <= {count for _, count in synced}


# -- failing calls ------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413])
def test_setup_errors_stop_the_pass(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    client = Client(lambda i, p: APIStatusError(status) if i == 2 else reply())
    assert run(data_root, tmp_path, client, "--workers", "1") == 1
    assert client.n == 2 and [c["status"] for c in calls(tmp_path)] == ["ok"]
    got = capsys.readouterr()
    assert f"APIStatusError (status {status})" in got.out
    assert SECRET not in got.out + got.err and KEY not in got.out + got.err
    assert not list(tmp_path.rglob("llm_bundle*"))


def test_setup_error_lets_running_calls_finish(data_root: Path, tmp_path: Path) -> None:
    together = threading.Barrier(3, timeout=10)
    failed = threading.Event()

    def act(i: int, prompt: str) -> Any:
        together.wait()
        if i == 1:
            failed.set()
            return APIStatusError(401)
        failed.wait(10)
        return reply()

    client = Client(act)
    assert run(data_root, tmp_path, client, "--workers", "3", limit=9) == 1
    saved = [c["status"] for c in calls(tmp_path)]
    assert saved.count("ok") >= 2 and set(saved) == {"ok"} and len(saved) == client.n - 1


def test_other_api_errors_are_saved_and_five_in_a_row_stop(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def four_ok_four(i: int, prompt: str) -> Any:
        return reply() if i == 5 else APIStatusError(529 if i % 2 else 429)

    assert run(data_root, tmp_path / "a", Client(four_ok_four), "--workers", "1", limit=9) == 0
    assert [c["status"] for c in calls(tmp_path / "a")].count("error") == 8
    down = Client(lambda i, p: APIConnectionError(SECRET))
    assert run(data_root, tmp_path / "b", down, "--workers", "1", limit=9) == 1
    assert down.n == 5 and len(calls(tmp_path / "b")) == 5
    assert calls(tmp_path / "b")[0] | {"account_id": "", "prompt_sha256": ""} == {
        "kind": "call", "account_id": "", "prompt_sha256": "", "status": "error", "score": None,
        "stop_reason": None, "served_by": None, "fell_back": False, "tokens_in": 0,
        "tokens_out": 0,
    }  # fmt: skip
    got = capsys.readouterr()
    assert "APIConnectionError" in got.out and SECRET not in got.out + got.err


def test_a_bug_saves_the_finished_calls_and_raises(data_root: Path, tmp_path: Path) -> None:
    client = Client(lambda i, p: RuntimeError("bug") if i == 3 else reply())
    with pytest.raises(RuntimeError, match="bug"):
        run(data_root, tmp_path, client, "--workers", "1")
    assert client.n == 3 and len(calls(tmp_path)) == 2


# -- real processes -----------------------------------------------------------------------

CHILD = """
import os, sys, time
from tests.test_llm_pass_resume import Client, reply, run
from pathlib import Path

data, res, gate = map(Path, sys.argv[1:4])

def act(i, prompt):
    if i > 3:  # calls 4 and on wait for the parent
        while not gate.exists():
            time.sleep(0.05)
    return reply()

raise SystemExit(run(data, res, Client(act), "--workers", "2", limit=8))
"""


def start_child(data_root: Path, tmp_path: Path) -> subprocess.Popen[str]:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(data_root), str(tmp_path), str(tmp_path / "gate")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 30
    while len(calls(tmp_path)) < 3:
        if child.poll() is not None or time.monotonic() > deadline:
            child.kill()
            pytest.fail(f"child did not get going: {child.communicate()[1][-2000:]}")
        time.sleep(0.05)
    return child


def test_a_killed_pass_keeps_its_replies_and_frees_the_lock(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    child = start_child(data_root, tmp_path)
    try:
        before = journal(tmp_path).read_bytes()
        with pytest.raises(SystemExit) as stop:  # second process on the same journal
            run(data_root, tmp_path, None, limit=8)
        assert stop.value.code == 2 and "another process" in capsys.readouterr().out
        assert journal(tmp_path).read_bytes() == before
    finally:
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=30)
    assert child.returncode == -signal.SIGKILL and len(calls(tmp_path)) == 3
    rest = Client()
    assert run(data_root, tmp_path, rest, limit=8) == 0
    assert rest.n == 5 and bundle(tmp_path)["n_scored"] == 8


def test_ctrl_c_saves_the_running_calls_and_exits_130(data_root: Path, tmp_path: Path) -> None:
    child = start_child(data_root, tmp_path)
    try:
        time.sleep(0.2)  # let calls 4 and 5 be handed out
        child.send_signal(signal.SIGINT)
        assert child.stderr is not None
        assert "Ctrl-C" in child.stderr.readline()
        (tmp_path / "gate").touch()
        child.communicate(timeout=30)
    finally:
        child.kill()
    assert child.returncode == 130 and len(calls(tmp_path)) == 5
    assert not list(tmp_path.rglob("llm_bundle*"))


# -- provider -----------------------------------------------------------------------------


def test_response_from_the_readme_interface_still_works() -> None:
    r = LLMResponse("x", 1, 2)
    assert (r.stop_reason, r.served_by, r.fell_back) == (None, None, False)


def test_provider_reports_model_fallback_and_tokens_of_every_attempt() -> None:
    r = reply()
    r.model = "other-model"
    r.usage.iterations = [
        SimpleNamespace(type="message", input_tokens=100, output_tokens=0),
        SimpleNamespace(type="fallback_message", input_tokens=120, output_tokens=30),
    ]
    got = AnthropicProvider(model="m", client=Client(lambda i, p: r)).complete("hi")
    assert (got.stop_reason, got.served_by, got.fell_back) == ("end_turn", "other-model", True)
    assert (got.tokens_in, got.tokens_out) == (220, 30)
    r.usage.iterations = r.usage.iterations[:1]  # attempts listed, none of them a fallback
    assert AnthropicProvider(model="m", client=Client(lambda i, p: r)).complete("hi").fell_back is (
        False
    )
    plain = reply()
    del plain.model
    plain.usage.iterations = None
    got = AnthropicProvider(model="m", client=Client(lambda i, p: plain)).complete("hi")
    assert (got.served_by, got.fell_back, got.tokens_in, got.tokens_out) == (None, False, 100, 10)


# -- second stage on the API pass ---------------------------------------------------------


def test_second_stage_reads_what_the_pass_wrote(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triage_kit.eval import second_stage

    monkeypatch.chdir(tmp_path)
    shutil.copytree(data_root / RUN, tmp_path / "data" / RUN)
    first = {1: reply(stop="refusal"), 2: APIConnectionError()}
    client = Client(lambda i, p: first.get(i, reply()))
    run(tmp_path / "data", tmp_path / "results", client, "--workers", "1", limit=0)
    # every account was asked, but one call failed: not complete
    assert bundle(tmp_path / "results")["complete"] is False
    with pytest.raises(SystemExit) as stop:
        second_stage.run(5, 1.0, 1500, "example-llm", n_boot=5, reviewer="api")
    assert stop.value.code == 2
    run(tmp_path / "data", tmp_path / "results", Client(), limit=0)  # asks that one again
    out = second_stage.run(5, 1.0, 1500, "example-llm", n_boot=5, reviewer="api")
    d = json.loads(out.read_text())
    assert out.name == "second_stage_api_example-llm.json"
    assert d["reviewer"] == "api" and d["llm_present"] == ["llm:v1"]
    assert d["unscored"] == {"llm:v1": {"refused": 1}} and d["n_fell_back"] == {"llm:v1": 0}
