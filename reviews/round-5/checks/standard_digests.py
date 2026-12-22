"""Digest of generated standard datasets, taken before the messy mode was written.
usage: standard_digests.py  -> prints {name: sha256} for dev seeds (compare with standard_digests.json)"""
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from triage_kit.generator import GeneratorConfig, generate, write_generated

CASES = [(sd, s, "standard") for sd in (101, 102, 103) for s in (0.0, 0.5, 1.0)]
CASES += [(101, 0.5, "cross_only"), (101, 0.5, "ordinary")]


def digest(case):
    seed, s, mode = case
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory() as t:
        write_generated(generate(GeneratorConfig(seed=seed, s=s, template_mode=mode)), Path(t))
        for f in sorted(p for p in Path(t).rglob("*") if p.is_file()):
            h.update(str(f.relative_to(t)).encode() + b"\0" + f.read_bytes())
    return f"{seed}_s{s}_{mode}", h.hexdigest()


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        json.dump(dict(ex.map(digest, CASES)), sys.stdout, indent=1)
        print()
