#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check data/model-card-*.csv against the Hugging Face cards they cite.

For every row the script downloads the card at the pinned revision in `source`
and asserts that `value` appears on the cited line. With --latest it also reports
rows whose value no longer appears anywhere in the current card on `main`.

    python3 scripts/check_model_card_data.py [--latest]
"""
import argparse
import collections
import concurrent.futures
import csv
import os
import re
import sys
import urllib.request

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
FILES = ("model-card-accuracy.csv", "model-card-performance.csv")
# Only the two card text files are ever requested: HF counts /resolve/ requests for weights and configs as downloads.
SOURCE_RE = re.compile(r"^https://huggingface\.co/(Xylolabs/[A-Za-z0-9._-]+)/blob/([0-9a-f]{40})/(README\.md|BENCHMARKS\.md)#L(\d+)$")


def token():
    tok = os.environ.get("HF_TOKEN")
    p = os.path.expanduser("~/.cache/huggingface/token")
    if not tok and os.path.exists(p):
        tok = open(p).read().strip()
    return tok or None


def fetch(url, tok):
    headers = {"User-Agent": "npu-benchmarks-model-cards/1.0"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read().decode("utf-8")
        except Exception:
            if attempt == 3:
                raise
    return ""


def normalize(text):
    t = text.replace("`", "").replace("**", "").replace("\\*", "*")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\b(\d+) of (\d+)\b", r"\1/\2", t)
    return t


def contains(line, value):
    pat = r"(?<![\d.])" + re.escape(value).replace(r"\ \+\ ", r"\s*\+\s*") + r"(?![\d])"
    return re.search(pat, normalize(line)) is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--latest", action="store_true", help="also report values missing from the card on main")
    a = ap.parse_args()
    rows = []
    for name in FILES:
        with open(os.path.join(DATA, name), newline="") as f:
            for i, r in enumerate(csv.DictReader(f), start=2):
                rows.append((name, i, r))
    bad_source = [(n, i) for n, i, r in rows if not SOURCE_RE.match(r["source"])]
    cards = {}
    for n, i, r in rows:
        m = SOURCE_RE.match(r["source"])
        if m:
            cards[(m.group(1), m.group(2), m.group(3))] = None
            if a.latest:
                cards[(m.group(1), "main", m.group(3))] = None
    tok = token()

    def get(key):
        repo, rev, fname = key
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
        try:
            return key, fetch(url, tok), None
        except Exception as e:
            return key, "", f"{url}: {e}"

    fetch_errors = {}
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        for key, text, err in ex.map(get, list(cards)):
            cards[key] = text.split("\n")
            if err:
                fetch_errors[key] = err

    failures = []
    drift = []
    per_file = collections.Counter()
    for n, i, r in rows:
        m = SOURCE_RE.match(r["source"])
        if not m:
            continue
        repo, rev, fname, line = m.group(1), m.group(2), m.group(3), int(m.group(4))
        lines = cards[(repo, rev, fname)]
        if (repo, rev, fname) in fetch_errors:
            failures.append(f"{n}:{i} {r['repo']} cannot fetch {fetch_errors[(repo, rev, fname)]}")
            continue
        if line > len(lines) or not contains(lines[line - 1], r["value"]):
            failures.append(f"{n}:{i} {r['repo']} {r['label']}={r['value']} not on {fname}#L{line} @ {rev[:10]}")
            continue
        per_file[n] += 1
        if a.latest:
            cur = cards[(repo, "main", fname)]
            if (repo, "main", fname) in fetch_errors:
                drift.append(f"{n}:{i} {r['repo']} card no longer published: {fetch_errors[(repo, 'main', fname)]}")
                continue
            if not any(contains(l, r["value"]) for l in cur):
                drift.append(f"{n}:{i} {r['repo']} {r['label']}={r['value']} no longer in {repo}/{fname} on main")
    for n, i in bad_source:
        failures.append(f"{n}:{i} malformed source URL")
    for name in FILES:
        print(f"{name}: {per_file[name]} values found on their cited card line")
    print(f"{len(cards)} card files fetched")
    if drift:
        print(f"{len(drift)} values changed on main since the pinned revision:")
        for d in drift[:50]:
            print("  " + d)
    if failures:
        print(f"FAIL: {len(failures)} rows")
        for f_ in failures[:100]:
            print("  " + f_)
        return 1
    print("OK: every value appears in its source card")
    return 0


if __name__ == "__main__":
    sys.exit(main())
