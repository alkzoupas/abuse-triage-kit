"""Optional real-LLM pass (owner-run, costs money).

    ANTHROPIC_API_KEY=... python -m triage_kit.eval.llm_pass --seed 9001 --s 0.5 \
        --model claude-opus-5-5 [--limit 200] --yes

Scores the test accounts of one run with a real model. Every reply is saved as it
arrives (results/<run>/llm_pass_<model>.jsonl), so a pass that stops is taken up
where it stopped. A pass that ends writes a scores-only bundle
(results/<run>/llm_bundle_<model>.json) that the report loads. Prompt v2 adds
"_v2" to both names. Prints a cost estimate first, from config/prices.yaml
(placeholder values unless you edit them), and does nothing without --yes.
Never prints the key or any env var.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

from triage_kit.detectors.llm import anthropic_provider
from triage_kit.detectors.llm.anthropic_provider import AnthropicProvider
from triage_kit.detectors.llm.render import PROMPT_VERSION, render_prompt
from triage_kit.detectors.llm.types import LLMProvider, LLMResponse, approx_tokens
from triage_kit.eval import llm_journal
from triage_kit.eval.llm_bundle import bundle_metrics
from triage_kit.eval.metrics import load_prices
from triage_kit.eval.run_eval import ROOT, RunConfig
from triage_kit.eval.splits import make_splits
from triage_kit.eval.truth import load_truth
from triage_kit.generator import GeneratorConfig, generate, write_generated
from triage_kit.schema import read_dataset

SETUP_STATUSES = (400, 401, 402, 403, 404, 413)  # the next call would fail the same way
ERRORS_IN_A_ROW = 5
UNSCORED_IN_A_ROW = 20  # replies of any status but "ok": mostly paid for, and worth nothing


def status_of(resp: LLMResponse) -> tuple[str, float | None]:
    """What a reply is worth. Only "ok" has a score."""
    if resp.stop_reason == "refusal":
        return "refused", None
    if resp.stop_reason == "max_tokens":
        return "truncated", None
    m = re.search(r"\{.*\}", resp.text, flags=re.DOTALL)
    if resp.stop_reason not in ("end_turn", "stop_sequence") or not m:
        return "malformed", None
    try:
        score = json.loads(m.group(0)).get("score")
    except (ValueError, RecursionError):
        return "malformed", None
    if not llm_journal.is_score(score):
        return "malformed", None
    return "ok", round(float(score), 6)


def _sdk_errors() -> tuple[type[Exception], ...]:
    try:
        import anthropic  # optional dependency
    except ImportError:
        return ()
    return (anthropic.APIError,)


def _ask(
    prov: LLMProvider, account_id: str, prompt: str, prompt_hash: str
) -> tuple[str, dict[str, Any] | None, Exception | None]:
    """One call, in a worker thread: the account, its journal line, and the API error if any.
    A setup error has no line. Any other exception is a bug and is left to raise."""
    error: Exception | None = None
    try:
        resp = prov.complete(prompt)
    except Exception as e:
        if not isinstance(e, _sdk_errors()):
            raise
        if getattr(e, "status_code", None) in SETUP_STATUSES:
            return account_id, None, e
        resp, error = LLMResponse("", 0, 0), e
    status, score = ("error", None) if error else status_of(resp)
    row = {
        "kind": "call",
        "account_id": account_id,
        "prompt_sha256": prompt_hash,
        "status": status,
        "score": score,
        "stop_reason": resp.stop_reason,
        "served_by": resp.served_by,
        "fell_back": resp.fell_back,
        "tokens_in": resp.tokens_in,
        "tokens_out": resp.tokens_out,
    }
    return account_id, row, error


@contextmanager
def _ctrl_c(stop: threading.Event) -> Iterator[None]:
    """The first Ctrl-C sets `stop`, so running calls are still saved. The second ends the
    process at once: saved lines are on disk already."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handle(*_: object) -> None:
        if stop.is_set():
            os._exit(130)
        stop.set()
        with suppress(OSError):  # raising here would lose the running calls
            os.write(
                2,
                b"Ctrl-C: saving the running calls, then stopping. "
                b"Press Ctrl-C again to stop at once and lose them.\n",
            )

    before = signal.signal(signal.SIGINT, handle)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def _run_calls(
    prov: LLMProvider,
    todo: Sequence[tuple[str, str, str]],
    workers: int,
    save: Callable[[dict[str, Any]], None],
) -> int:
    """Ask for every item of `todo`, at most `workers` at a time, saving each reply before
    more is handed out. Returns 0 when done, 1 for an API that fails, 130 for Ctrl-C."""
    stop = threading.Event()
    failed, bug = False, None
    errors, unscored = 0, 0  # in a row
    notes: list[str] = []  # printed at the end: a print that fails must not lose a reply
    queue = iter(todo)
    running: set[Future[tuple[str, dict[str, Any] | None, Exception | None]]] = set()
    with _ctrl_c(stop), ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(running) < workers and not (failed or bug or stop.is_set()):
                item = next(queue, None)
                if item is None:
                    break
                running.add(pool.submit(_ask, prov, *item))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                crash = future.exception()
                if crash:
                    bug = bug or crash
                    continue
                account_id, row, error = future.result()
                if error:  # class and status only: a message could hold anything
                    status = getattr(error, "status_code", None)
                    name = type(error).__name__
                    notes.append(f"API error: {name} (status {status}) on account {account_id}")
                if row is None:
                    failed = True
                    continue
                save(row)
                errors = errors + 1 if row["status"] == "error" else 0
                unscored = 0 if row["status"] == "ok" else unscored + 1
                if unscored == UNSCORED_IN_A_ROW:
                    notes.append(f"Stopping: {unscored} replies in a row without a score.")
                failed = failed or errors >= ERRORS_IN_A_ROW or unscored >= UNSCORED_IN_A_ROW
    for note in notes:
        print(note)
    if bug:
        raise bug
    if stop.is_set():
        return 130
    return 1 if failed else 0


def _print_summary(b: Mapping[str, Any], price: Mapping[str, float], unit: str) -> None:
    n = Counter(b["unscored"].values())
    failures = ", ".join(f"{n[s]} {s}" for s in llm_journal.FAILURES)
    print(
        f"Saved results: {b['n_asked']} asked, {b['n_scored']} scored, {failures}; "
        f"{b['n_fell_back']} answered by a fallback model."
    )
    replied = b["n_asked"] - n["error"]
    if not replied:
        return
    mean_in, mean_out = b["tokens_in_total"] / replied, b["tokens_out_total"] / replied
    print(f"Mean tokens per account: {mean_in:,.0f} in, {mean_out:,.0f} out.")
    all_in, all_out = mean_in * b["n_test"], mean_out * b["n_test"]
    cost = (all_in * price["input_per_mtok"] + all_out * price["output_per_mtok"]) / 1e6
    print(
        f"Projected for all {b['n_test']} test accounts: ~{all_in:,.0f} input tokens, "
        f"~{all_out:,.0f} output tokens, ~{cost:.2f} {unit}"
    )


def _at_least_one(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _zero_or_more(text: str) -> int:
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return n


def main(
    argv: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    client_factory: Callable[[], Any] | None = None,
) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--s", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument(
        "--limit",
        type=_zero_or_more,
        default=0,
        help="score only the first N test accounts; 0 means all",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=4000,
        help="limit on each reply's output tokens; thinking counts towards it",
    )
    ap.add_argument("--effort", default=None, help="optional output_config effort level")
    ap.add_argument(
        "--no-fallbacks", action="store_true", help="disable server-side refusal fallbacks"
    )
    ap.add_argument("--prompt-version", choices=("v1", "v2"), default=PROMPT_VERSION)
    ap.add_argument("--workers", type=_at_least_one, default=4, help="calls at a time")
    ap.add_argument(
        "--retry-failed",
        action="store_true",
        help="ask again where the saved reply was refused, truncated or malformed",
    )
    ap.add_argument("--prices", type=Path, default=ROOT / "config" / "prices.yaml")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--yes", action="store_true", help="actually call the API (costs money)")
    a = ap.parse_args(argv)
    env = os.environ if env is None else env

    if not env.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set; nothing to do. (Only its presence is checked.)")
        raise SystemExit(2)

    cfg = RunConfig(
        seed=a.seed, s=a.s, n_accounts=a.n, data_root=a.data_root, results_root=a.results_root
    )
    data_dir = cfg.data_root / cfg.name
    if not (data_dir / "events.jsonl").exists():
        write_generated(generate(GeneratorConfig(seed=a.seed, s=a.s, n_accounts=a.n)), data_dir)
    data = read_dataset(data_dir)
    labels = load_truth(data_dir).labels  # used ONLY to pick the test split, never sent
    split = make_splits([ae.account for ae in data], labels)[0]
    all_ids = sorted(split.test_ids)
    test_ids = all_ids[: a.limit] if a.limit else all_ids
    by_id = {ae.account_id: ae for ae in data}
    prompts = {x: render_prompt(by_id[x], a.prompt_version) for x in all_ids}
    hashes = {x: hashlib.sha256(t.encode()).hexdigest() for x, t in prompts.items()}

    prices = load_prices(a.prices)
    if a.model not in prices["models"]:
        print(f"No price for {a.model!r} in {a.prices}; add one before running.")
        raise SystemExit(2)
    p = prices["models"][a.model]
    tag = (
        " (PLACEHOLDER prices from config; edit config/prices.yaml)"
        if prices["placeholder"]
        else ""
    )
    unit = f"{prices['currency']}{tag}"

    settings = {
        "run": cfg.name,
        "model": a.model,
        "prompt_version": a.prompt_version,
        "max_tokens": a.max_tokens,
        "effort": a.effort,
        "fallbacks": not a.no_fallbacks,
        "events_sha256": hashlib.sha256((data_dir / "events.jsonl").read_bytes()).hexdigest(),
    }
    out = cfg.results_root / cfg.name
    stem = a.model.replace("/", "_") + ("" if a.prompt_version == "v1" else "_v2")
    journal_path = out / f"llm_pass_{stem}.jsonl"
    try:
        # without --yes the journal is only read, never created, locked or cut
        with llm_journal.open_locked(journal_path) if a.yes else nullcontext() as journal:
            raw = journal_path.read_bytes() if journal_path.exists() else b""
            rows, whole = llm_journal.parse(raw, settings, hashes)
            latest = {r["account_id"]: r for r in rows}
            again = {"error"} | (set(llm_journal.FAILURES) if a.retry_failed else set())
            todo = [x for x in test_ids if x not in latest or latest[x]["status"] in again]

            est_in = sum(approx_tokens(prompts[x]) for x in todo)
            est_out = a.max_tokens * len(todo)  # every reply at the full limit
            est = (est_in * p["input_per_mtok"] + est_out * p["output_per_mtok"]) / 1e6
            print(
                f"{len(todo)} accounts, ~{est_in:,} input tokens, <= {est_out:,} output tokens. "
                f"{len(test_ids) - len(todo)} already saved."
            )
            print(
                f"Estimated cost: about {est:.2f} {unit}, with prompt {a.prompt_version}, "
                f"fallbacks {'off' if a.no_fallbacks else 'on'}, max tokens {a.max_tokens}. "
                "Output is counted at the full token limit, and SDK retries are not counted."
            )
            if journal is None:
                print("Dry run. Re-run with --yes to call the API.")
                return 0

            def save(row: dict[str, Any]) -> None:
                llm_journal.append(journal, row)
                rows.append(row)

            prov = None
            if todo:
                # look up through the module so the test-suite guard can intercept it
                client = (client_factory or anthropic_provider._make_real_client)()
                prov = AnthropicProvider(
                    model=a.model,
                    client=client,
                    max_tokens=a.max_tokens,
                    effort=a.effort,
                    fallbacks=not a.no_fallbacks,
                )
            journal.truncate(whole)
            if not whole:
                llm_journal.append(journal, {"kind": "settings", **settings})
            if prov:
                items = [(x, prompts[x], hashes[x]) for x in todo]
                code = _run_calls(prov, items, a.workers, save)
                if code:
                    print(f"Stopped. Replies are saved in {journal_path}; run again to go on.")
                    return code

            latest = {r["account_id"]: r for r in rows}
            scores = {x: r["score"] for x, r in sorted(latest.items()) if r["status"] == "ok"}
            served = Counter(r["served_by"] for r in latest.values() if r["served_by"])
            bundle = {
                "provider": "anthropic",
                **settings,
                "n_test": len(all_ids),
                "n_asked": len(latest),
                "n_scored": len(scores),
                "complete": all(x in latest and latest[x]["status"] != "error" for x in all_ids),
                "scores": scores,
                "unscored": {x: r["status"] for x, r in latest.items() if r["status"] != "ok"},
                "served_by": dict(served),
                "n_fell_back": sum(r["fell_back"] for r in latest.values()),
                "tokens_in_total": sum(r["tokens_in"] for r in rows),
                "tokens_out_total": sum(r["tokens_out"] for r in rows),
                # per-family metrics on the in-family test cells (scored accounts only)
                "metrics": bundle_metrics(
                    RunConfig(seed=a.seed, s=a.s, n_accounts=a.n, n_boot=1000),
                    split,
                    labels,
                    scores,
                ),
            }
            path = out / f"llm_bundle_{stem}.json"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(bundle, sort_keys=True, indent=1) + "\n")
            os.replace(tmp, path)
    except llm_journal.Refused as e:
        print(f"Refusing: {e}")
        raise SystemExit(2) from None
    _print_summary(bundle, p, unit)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
