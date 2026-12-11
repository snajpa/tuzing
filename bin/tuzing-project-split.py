#!/usr/bin/env python3
"""Create deterministic project-disjoint train/validation/holdout splits.

This writes the split contract consumed by tuzing-doc-bundles.py. It is a draft
that must be reviewed for semantic leakage before teacher generation or training;
hash assignment prevents accidental per-document or per-turn leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tempfile
import os


def score(seed: str, project: str) -> str:
    return hashlib.sha256(f"{seed}\0{project}".encode("utf-8")).hexdigest()


def counts(total: int, validation_ratio: float, holdout_ratio: float) -> tuple[int, int]:
    if total < 3:
        raise ValueError("at least three projects are required for project-disjoint splits")
    validation = max(1, round(total * validation_ratio))
    holdout = max(1, round(total * holdout_ratio))
    while validation + holdout >= total:
        if validation >= holdout and validation > 1:
            validation -= 1
        elif holdout > 1:
            holdout -= 1
        else:
            raise ValueError("ratios leave no training project")
    return validation, holdout


def build(projects: list[str], seed: str, validation_ratio: float,
          holdout_ratio: float, excluded: dict[str, str]) -> dict:
    available = sorted(set(projects) - set(excluded), key=lambda name: (score(seed, name), name))
    validation_n, holdout_n = counts(len(available), validation_ratio, holdout_ratio)
    holdout = sorted(available[:holdout_n])
    validation = sorted(available[holdout_n:holdout_n + validation_n])
    train = sorted(available[holdout_n + validation_n:])
    return {
        "format": "tuzing-document-project-splits-v1",
        "seed": seed,
        "method": "sha256-project-disjoint-v1",
        "train": train,
        "validation": validation,
        "holdout": holdout,
        "exclude": dict(sorted(excluded.items())),
        "review_required": True,
        "review_note": "Inspect project relationships and move related families into one split before use.",
    }


def parse_excludes(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        name, sep, reason = value.partition("=")
        if not name or not sep or not reason:
            raise ValueError("--exclude must be PROJECT=REASON")
        result[name] = reason
    return result


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(name, path)
    except BaseException:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--projects-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", default="tuzing-project-split-v1")
    ap.add_argument("--validation-ratio", type=float, default=0.10)
    ap.add_argument("--holdout-ratio", type=float, default=0.10)
    ap.add_argument("--exclude", action="append", default=[], metavar="PROJECT=REASON")
    args = ap.parse_args()
    if not 0 < args.validation_ratio < 1 or not 0 < args.holdout_ratio < 1:
        ap.error("ratios must be between zero and one")
    root = pathlib.Path(args.projects_root)
    if not root.is_dir():
        ap.error(f"projects root is not a directory: {root}")
    try:
        excluded = parse_excludes(args.exclude)
        projects = sorted(path.name for path in root.iterdir()
                          if path.is_dir() and not path.is_symlink() and not path.name.startswith("."))
        unknown = sorted(set(excluded) - set(projects))
        if unknown:
            raise ValueError(f"excluded projects do not exist: {unknown}")
        result = build(projects, args.seed, args.validation_ratio, args.holdout_ratio, excluded)
    except ValueError as exc:
        ap.error(str(exc))
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write(pathlib.Path(args.out), text)
    print(text, end="")


if __name__ == "__main__":
    main()
