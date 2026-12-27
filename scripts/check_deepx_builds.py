#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check DX-M1 release labels and coverage in the language benchmark CSV."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LANGUAGE_CATEGORY = re.compile(r"^(llm|vlm|omni|tts)-(decode(?:r)?|prefill|e2e)(?:-|$)")
PACK_CARD = re.compile(
    r"https://huggingface\.co/(Xylolabs/[^/]+-DEEPX)/blob/([0-9a-f]{40})/BENCHMARKS\.md(?:#L\d+)?"
)
STATUS = {"published pack", "earlier published pack", "earlier series", "not established"}


def check(collection=None, heads=None):
    errors = []
    counts = Counter()
    current = defaultdict(list)
    with (DATA / "deepx-dx-m1-open-runtime.csv").open(newline="") as file:
        rows = csv.DictReader(file)
        if not {"category", "build_status", "build_source"}.issubset(rows.fieldnames or ()):
            return ["Missing DX-M1 build label columns"], counts, current
        for line, row in enumerate(rows, 2):
            if not LANGUAGE_CATEGORY.match(row["category"]):
                continue
            status, source = row["build_status"], row["build_source"]
            counts[status] += 1
            if status not in STATUS or not (source or "").strip():
                errors.append(f"DX-M1 line {line}: missing or invalid build status or source ({status!r})")
                continue
            if status != "published pack":
                continue
            match = PACK_CARD.fullmatch(source)
            if not match:
                errors.append(f"DX-M1 line {line}: expected a pinned benchmark card")
                continue
            repo, revision = match.groups()
            if heads is not None and heads.get(repo) != revision:
                errors.append(f"DX-M1 line {line}: {repo} is not pinned to the supplied public head")
            if not (row["decode_tok_s"] or row["wall_ms"]):
                errors.append(f"DX-M1 line {line}: missing published performance value")
            current[repo].append((line, row))
    with (DATA / "published-packs.csv").open(newline="") as file:
        expected = {
            row["repo"]: Decimal(row["decode_tok_s"])
            for row in csv.DictReader(file) if row["npu"] == "DEEPX DX-M1"
        }
    if collection is not None:
        repos = {item["id"] for item in collection if item["type"] == "model"}
        spoken = {item["id"] for item in collection if item.get("pipeline_tag") == "text-to-speech"}
        for repo in sorted((current.keys() | expected.keys()) - repos):
            errors.append(f"DX-M1 pack is outside the supplied Hub collection: {repo}")
        for repo in sorted(spoken - current.keys()):
            errors.append(f"No published speech synthesis timing for {repo}")
    for repo, rate in expected.items():
        if not any(row["decode_tok_s"] and Decimal(row["decode_tok_s"]) == rate for _, row in current.get(repo, ())):
            errors.append(f"No published build row matches {repo} at {rate} tok/s")
    return errors, counts, current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, help="JSON response from the public DEEPX collection API")
    parser.add_argument("--models", type=Path, help="JSON response from the public Hub model search")
    args = parser.parse_args()
    collection = json.loads(args.collection.read_text())["items"] if args.collection else None
    heads = {m["id"]: m["sha"] for m in json.loads(args.models.read_text())} if args.models else None
    errors, counts, current = check(collection, heads)
    for error in errors:
        print(error)
    print(", ".join(f"{status}: {count}" for status, count in sorted(counts.items())))
    print(f"Public packs with a DX-M1 timing: {len(current)}")
    raise SystemExit(bool(errors))
