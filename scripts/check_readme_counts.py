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

ROOT = pathlib.Path(__file__).resolve().parent.parent
COUNTS = (
    (r"\| ([\d,]+) LLM/VLM rows", "tenstorrent-blackhole-llm.csv"),
    (r"\+ ([\d,]+) ASR/TTS/vision", "tenstorrent-blackhole-tasks.csv"),
    (r"\+ ([\d,]+) multi-user rows", "tenstorrent-blackhole-batch.csv"),
    (r"\| ([\d,]+) open-stack rows across \d+ `-DEEPX`", "deepx-dx-m1-open-runtime.csv"),
    (r"\+ ([\d,]+) openpilot rows \|", "deepx-dx-m1.csv"),
    (r"\| ([\d,]+) open-stack rows across \d+ `-Mobilint-ARIES`", "mobilint-mla100.csv"),
    (r"\| ([\d,]+) rows across \d+ `-QC`", "qualcomm-qcs6490.csv"),
    (r"\| ([\d,]+) Core ML package rows", "apple-neural-engine.csv"),
    (r"\| ([\d,]+) LLM rows \+ speech tables", "cross-hardware-llm.csv"),
    (r"\b([\d,]+) performance rows\b", "model-card-performance.csv"),
    (r"\b([\d,]+) accuracy rows\b", "model-card-accuracy.csv"),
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
    return out


if __name__ == "__main__":
    bad = problems()
    print("\n".join(bad) or f"OK: {len(COUNTS)} row counts in README.md match the CSVs")
    sys.exit(1 if bad else 0)
