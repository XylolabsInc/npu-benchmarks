#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check that the platform and model card counts in the README equal the rows in the CSVs.

    python3 scripts/check_readme_counts.py

Exit status: 0 when they agree, 1 when one differs.
"""
import csv
import pathlib
import re
import sys
from decimal import Decimal

from check_deepx_builds import check as check_deepx_builds

ROOT = pathlib.Path(__file__).resolve().parent.parent
COUNTS = (
    (r"\| ([\d,]+) LLM/VLM rows", "tenstorrent-blackhole-llm.csv"),
    (r"\+ ([\d,]+) ASR/TTS/vision", "tenstorrent-blackhole-tasks.csv"),
    (r"\+ ([\d,]+) multi-user rows", "tenstorrent-blackhole-batch.csv"),
    (r"\| ([\d,]+) open-stack rows \(", "deepx-dx-m1-open-runtime.csv"),
    (r"\+ ([\d,]+) openpilot rows \|", "deepx-dx-m1.csv"),
    (r"\| ([\d,]+) open-stack rows across \d+ `-Mobilint-ARIES`", "mobilint-mla100.csv"),
    (r"\| ([\d,]+) rows across \d+ `-QC`", "qualcomm-qcs6490.csv"),
    (r"\| ([\d,]+) Core ML package rows", "apple-neural-engine.csv"),
    (r"\| ([\d,]+) LLM rows \+ speech tables", "cross-hardware-llm.csv"),
    (r"\b([\d,]+) performance rows\b", "model-card-performance.csv"),
    (r"\b([\d,]+) accuracy rows\b", "model-card-accuracy.csv"),
)

def dx_m1_counts():
    metrics = {
        "TTFT, 128-token prompt": "TTFT",
        "TPOT, 128 output tokens": "TPOT",
        "TPOT, 32 output tokens": "TPOT",
    }
    results = {}
    with (ROOT / "data/stock-vs-ours.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["npu"] != "DEEPX DX-M1" or row["build_status"] != "published pack":
                continue
            metric = metrics[row["workload"]]
            timings = results.setdefault(row["model"], {})
            if metric in timings:
                raise ValueError(f"Duplicate DX-M1 {metric} for {row['model']}")
            timings[metric] = Decimal(row["ours_value"]) < Decimal(row["stock_value"])
    for model, timings in results.items():
        if timings.keys() != {"TTFT", "TPOT"}:
            raise ValueError(f"Missing DX-M1 TTFT or TPOT for {model}")
    return (
        len(results),
        sum(timing["TPOT"] for timing in results.values()),
        sum(timing["TTFT"] for timing in results.values()),
        sum(all(timing.values()) for timing in results.values()),
    )


def problems():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    out = []
    for pattern, name in COUNTS:
        with open(ROOT / "data" / name, newline="", encoding="utf-8") as f:
            rows = sum(1 for _ in csv.DictReader(f))
        found = re.findall(pattern, text)
        if len(found) != 1:
            out.append(f"{name}: expected one count in README.md, found {len(found)}")
        elif int(found[0].replace(",", "")) != rows:
            out.append(f"{name}: README.md says {found[0]}, the CSV has {rows:,} rows")
    build_errors, _, _ = check_deepx_builds()
    out.extend(build_errors)
    total, decode, first, both = dx_m1_counts()
    expected = (f"Across {total} published packs, {decode} have lower TPOT, {first} have lower TTFT, "
                f"and {both} have both against DEEPX v0.4.3 alpha.")
    for doc in ("README.md", "docs/deepx-dx-m1.md", "docs/stock-vs-ours.md"):
        if expected not in (ROOT / doc).read_text(encoding="utf-8"):
            out.append(f"{doc}: {expected}")
    return out


if __name__ == "__main__":
    bad = problems()
    print("\n".join(bad) or f"OK: {len(COUNTS)} row counts in README.md match the CSVs")
    total, decode, first, both = dx_m1_counts()
    print(f"DX-M1 published packs: {total}, lower TPOT: {decode}, lower TTFT: {first}, both: {both}")
    sys.exit(1 if bad else 0)
