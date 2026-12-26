#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check the tables in docs/tenstorrent-blackhole.md against the Blackhole CSVs.

Every table row with a model, a variant and pp512 / tg128 columns must equal a CSV row of the same
model and variant, so a new measurement cannot reach the CSV and miss the page. The CSV itself must
not repeat a row. The speech recognition and text-to-speech tables must hold the newest CSV row of
every configuration, and nothing else. The multi-user tables must match the batch CSV.

    python3 scripts/check_doc_tables.py

Exit status: 0 when every row matches, 1 when one does not.
"""
import collections
import csv
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "tenstorrent-blackhole.md"
CSV = ROOT / "data" / "tenstorrent-blackhole-llm.csv"
TASKS = ROOT / "data" / "tenstorrent-blackhole-tasks.csv"
BATCH = ROOT / "data" / "tenstorrent-blackhole-batch.csv"
COLUMNS = (("pp512", "pp512_tok_s"), ("tg128 d0", "tg128_d0_tok_s"), ("tg128 d4096", "tg128_d4096_tok_s"),
           ("chip power", "decode_power_w"))
BATCH_COLUMNS = {
    "model": "model",
    "variant": "variant",
    "chips": "chips",
    "tdp / chip (w)": "tdp_limit_w",
    "runner": "runner",
    "users": "users",
    "context per user (tokens)": "context_tokens_per_user",
    "prompt per user (tokens)": "prompt_tokens_per_user",
    "decode per user (tokens)": "decode_tokens_per_user",
    "power meter": "power_meter",
    "conditions": "conditions",
    "all users (tok/s)": "total_tok_s",
    "each user (tok/s)": "per_user_tok_s",
    "energy (j/token)": "energy_j_per_tok",
    "separate ops (tok/s)": "separate_ops_tok_s",
    "fused kernels (tok/s)": "fused_kernels_tok_s",
    "change (%)": "change_pct",
}


def number(text):
    m = re.search(r"\d[\d,]*\.?\d*", text or "")
    return m.group().replace(",", "") if m else None


def same(doc, value):
    """True when the CSV value, rounded to the digits the page shows, is the page's number."""
    a, b = number(doc), number(value)
    if a is None:
        return True
    if b is None:
        return False
    digits = len(a.partition(".")[2])
    return abs(float(a) - float(b)) <= 0.5 * 10 ** -digits + 1e-9


def tables(text):
    """Yield (line number, {header: cell}) for every Markdown table row."""
    header = None
    for n, line in enumerate(text.split("\n"), 1):
        if not line.startswith("|"):
            header = None
            continue
        cells = [re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", c).replace("`", "").replace("*", "").strip()
                 for c in line.strip().strip("|").split("|")]
        if header is None:
            header = [c.lower() for c in cells]
        elif not set(line) <= set("|-: "):
            yield n, dict(zip(header, cells))


def column(row, prefix):
    return next((v for h, v in row.items() if h.startswith(prefix)), None)


def problems(doc=None, rows=None):
    text = DOC.read_text(encoding="utf-8") if doc is None else doc
    if rows is None:
        with open(CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    out = [f"{CSV.name}: the row for {k[2]} {k[3]} ({k[0]}) is listed {n} times"
           for k, n in collections.Counter(tuple(r.values()) for r in rows).items() if n > 1]
    index = collections.defaultdict(list)
    for r in rows:
        index[r["model"], r["variant"]].append(r)
    for n, row in tables(text):
        model, variant = row.get("model"), row.get("variant")
        if not model or not variant or column(row, "pp512") is None or column(row, "tg128 d0") is None:
            continue
        variant = re.sub(r" \((eager|traced)\)$", "", variant)
        found = index.get((model, variant))
        if not found:
            out.append(f"{DOC.name}:{n} {model} {variant}: no such row in the CSV")
        elif not any(all(same(column(row, h), r[c]) for h, c in COLUMNS) for r in found):
            out.append(f"{DOC.name}:{n} {model} {variant}: no CSV row has these numbers")
    return out


def speech_problems(doc=None, rows=None):
    """Compare the ASR and TTS tables with the newest CSV row of each (model, variant, mode)."""
    text = DOC.read_text(encoding="utf-8") if doc is None else doc
    if rows is None:
        with open(TASKS, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    newest = {}
    for r in rows:
        key = r["model"], r["variant"], r["mode"]
        if r["task"] in ("asr", "tts") and (key not in newest or r["date"] >= newest[key]["date"]):
            newest[key] = r
    want = {(r["model"], r["variant"], r["primary_value"], r["power_w"], r["date"]): r["mode"]
            for r in newest.values()}
    out, seen = [], set()
    for n, row in tables(text):
        rtf = row.get("warm rtf") or row.get("rtf")
        if not rtf or not row.get("model") or not row.get("variant"):
            continue
        power = number(row.get("chip power (w)")) or ""
        key = row["model"], row["variant"], rtf, power, row.get("date")
        seen.add(key)
        if key not in want:
            out.append(f"{DOC.name}:{n} {row['model']} {row['variant']}: not the newest CSV row")
    out += [f"{TASKS.name}: {k[0]} {k[1]} ({mode}, {k[4]}) is missing from {DOC.name}"
            for k, mode in want.items() if k not in seen]
    return out


def batch_problems():
    """Compare both multi-user tables, including their run conditions, with the batch CSV."""
    with BATCH.open(newline="", encoding="utf-8") as f:
        expected = collections.Counter(tuple(r[key] for key in BATCH_COLUMNS.values()) for r in csv.DictReader(f))
    actual = collections.Counter(
        tuple(row.get(header, "") for header in BATCH_COLUMNS)
        for _, row in tables(DOC.read_text(encoding="utf-8"))
        if "users" in row and "power meter" in row
    )
    if actual == expected:
        return []
    missing = sum((expected - actual).values())
    extra = sum((actual - expected).values())
    return [f"{BATCH.name}: {missing} CSV rows have no match and {extra} rows in {DOC.name} have no match"]


if __name__ == "__main__":
    bad = problems() + speech_problems() + batch_problems()
    print("\n".join(bad) or "OK: Blackhole speed, speech and multi-user tables match the CSVs")
    sys.exit(1 if bad else 0)
