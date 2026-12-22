"""The journal of an API pass: a settings line, then one line per finished call.

Only the main thread writes it. Each line is flushed and fsynced, so a pass that dies keeps
every reply it was given. No prompt, rationale or error text goes in.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - not on this platform: no lock
    fcntl = None  # type: ignore[assignment]

FAILURES = ("refused", "truncated", "malformed", "error")
CALL_KEYS = frozenset(
    "kind account_id prompt_sha256 status score stop_reason served_by fell_back tokens_in "
    "tokens_out".split()
)


class Refused(Exception):
    """The journal cannot be used; nothing may be asked."""


def is_score(x: object) -> bool:
    """A finite number from 0 to 1 (NaN and Infinity fail the comparison)."""
    return isinstance(x, int | float) and not isinstance(x, bool) and 0 <= x <= 1


def open_locked(path: Path) -> IO[bytes]:
    """Open for appending, locked until closed. The lock goes when the process does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+b")
    if fcntl is not None:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            raise Refused(f"another process is using {path}") from None
    return f


def append(f: IO[bytes], row: Mapping[str, Any]) -> None:
    f.write(json.dumps(row, sort_keys=True).encode() + b"\n")
    f.flush()
    os.fsync(f.fileno())


def _is_call(d: Any) -> bool:
    if not isinstance(d, dict) or set(d) != CALL_KEYS or d["kind"] != "call":
        return False
    ok = d["status"] == "ok"
    return (
        (ok or d["status"] in FAILURES)
        and (is_score(d["score"]) if ok else d["score"] is None)
        and all(isinstance(d[k], str) for k in ("account_id", "prompt_sha256"))
        and all(d[k] is None or isinstance(d[k], str) for k in ("stop_reason", "served_by"))
        and isinstance(d["fell_back"], bool)
        and all(type(d[k]) is int for k in ("tokens_in", "tokens_out"))
    )


def parse(
    data: bytes, settings: Mapping[str, Any], prompt_hashes: Mapping[str, str]
) -> tuple[list[dict[str, Any]], int]:
    """The call lines, and the length in bytes of the whole lines.

    A last line with no newline was cut off by a crash and is left out. Anything else that
    cannot be read, or that belongs to another pass, raises `Refused`."""
    end = data.rfind(b"\n") + 1
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(data[:end].split(b"\n")[:-1], 1):
        try:
            d = json.loads(line)
        except (ValueError, RecursionError):
            d = None
        if number == 1 and isinstance(d, dict) and d.get("kind") == "settings":
            want = {"kind": "settings", **settings}
            differ = [
                f"{k} (journal {d.get(k)!r}, now {want.get(k)!r})"
                for k in sorted(d.keys() | want.keys())
                if k not in d or k not in want or d[k] != want[k]
            ]
            if differ:
                raise Refused(f"the journal was made with other settings: {', '.join(differ)}")
        elif number > 1 and _is_call(d):
            if prompt_hashes.get(d["account_id"]) != d["prompt_sha256"]:
                raise Refused(f"prompt_sha256 differs for account {d['account_id']}")
            rows.append(d)
        else:
            raise Refused(f"the journal has an unreadable line {number}")
    return rows, end
