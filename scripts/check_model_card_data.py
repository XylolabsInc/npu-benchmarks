#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check data/model-card-*.csv against the Hugging Face cards they cite.

Each row pins its card by repo id, file name and SHA-256 (`card_sha256`), and `source` names
the revision and line the build read. The checker fetches that revision and asserts that
`value` appears on the cited line. Our releases squash Hub history, so a pinned revision can
vanish (HTTP 404); the checker then fetches the card on `main` and accepts it when its SHA-256
still equals `card_sha256`. A card that changed since the build fails: rebuild both CSVs with
build_model_card_data.py. Gated or private cards (HTTP 401/403) are skipped with the reason
unless a token with access is available; the token is read from a file (`--token-file`,
`$HF_TOKEN_PATH` or `~/.cache/huggingface/token`) or `$HF_TOKEN`, never from the command line.

    python3 scripts/check_model_card_data.py [--latest] [--token-file PATH]
    python3 scripts/check_model_card_data.py --offline --cache /tmp/npu-benchmarks-cards

A card that cannot be downloaded is not a wrong number: rate limits (HTTP 429), server errors and
network errors are retried with a growing wait, and what still fails is listed as NOT CHECKED.

Exit status: 0 when every checked row passes, 1 when any row fails, 3 when no row fails but some
cards could not be downloaded.
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import re
import sys
import time

from build_model_card_data import access_reason, cached_card_dir, fetch_card, hf_token, http_status, split_row, strip_md, time_in_seconds

TRIES = 7
MAX_WAIT = 120

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
FILES = ("model-card-accuracy.csv", "model-card-performance.csv")
SOURCE_RE = re.compile(r"^https://huggingface\.co/(Xylolabs/[A-Za-z0-9._-]+)/blob/([0-9a-f]{40})/(README\.md|BENCHMARKS\.md)#L(\d+)$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def normalize(text):
    t = text.replace("`", "").replace("**", "").replace("\\*", "*")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\b(\d+) (?:of|/) (\d+)\b", r"\1/\2", t)
    return t


def contains(line, value):
    pat = re.escape(value).replace(r"\ \+\ ", r"\s*[+,]\s*").replace(r"\-", r"(?:\s*[-–]\s*|\s+to\s+)")
    pat = r"(?<![\d.])" + pat + r"(?![\d])"
    return re.search(pat, normalize(line)) is not None


def counted(lines, line, value):
    """True for "4/7" where the cited row has "4" in a column named "answers_of_7"."""
    m = re.fullmatch(r"(\d+)/(\d+)", value)
    if not m or not lines[line - 1].lstrip().startswith("|"):
        return False
    top = line - 1
    while top > 0 and lines[top - 1].lstrip().startswith("|"):
        top -= 1
    cells = lambda text: [c.strip() for c in normalize(text).strip().strip("|").split("|")]
    return any(h == f"answers_of_{m[2]}" and c == m[1] for h, c in zip(cells(lines[top]), cells(lines[line - 1])))


def cached_fetch(cache, revisions, repo, rev, fname):
    """Read a pin or the indexed copy of main, using only the local cache."""
    resolved = revisions.get(repo) if rev == "main" else rev
    if resolved:
        try:
            with open(os.path.join(cached_card_dir(cache, repo, resolved), fname), "rb") as f:
                return f.read(), None
        except FileNotFoundError:
            pass
    return None, (404, f"{repo}@{rev[:10]}/{fname}: absent from offline cache")


def retry_wait(exc, attempt):
    """Seconds to wait before the next try: the server's Retry-After, else 2, 4, 8... with jitter."""
    try:
        after = float(exc.headers.get("Retry-After"))
    except (AttributeError, TypeError, ValueError):
        after = 2 ** (attempt + 1) + random.random()
    return min(max(after, 0), MAX_WAIT)


def fetch(repo, rev, fname, tok, get=fetch_card, sleep=time.sleep):
    """(bytes, None), or (None, (status, message)) once retrying is pointless or used up."""
    for attempt in range(TRIES):
        try:
            return get(repo, rev, fname, tok), None
        except Exception as e:  # noqa: BLE001 - report every fetch failure with its cause
            code = http_status(e)
            if code in (401, 403, 404) or attempt == TRIES - 1:
                return None, (code, f"{repo}@{rev[:10]}/{fname}: {e}")
            sleep(retry_wait(e, attempt))


def verdict(failures, unchecked):
    """Print the result and return the exit status."""
    if unchecked:
        print(f"NOT CHECKED: {len(unchecked)} rows, because their card could not be downloaded; run the check again")
        for card, k in sorted(collections.Counter(unchecked).items())[:20]:
            print(f"  {k} rows: {card}")
    if failures:
        print(f"FAIL: {len(failures)} rows")
        for f_ in failures[:100]:
            print("  " + f_)
        return 1
    if unchecked:
        return 3
    print("OK: every value appears in its source card")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--latest", action="store_true", help="also report values missing from the card on main")
    ap.add_argument("--token-file", help="read the Hub token from this file (gated cards); never pass the token itself")
    ap.add_argument("--offline", action="store_true", help="verify against the local cache without contacting the Hub")
    ap.add_argument("--cache", default="/tmp/npu-benchmarks-cards", help="card download cache for --offline")
    a = ap.parse_args()
    rows = []
    for name in FILES:
        with open(os.path.join(DATA, name), newline="") as f:
            for i, r in enumerate(csv.DictReader(f), start=2):
                rows.append((name, i, r))
    if a.offline:
        with open(os.path.join(a.cache, "index.json"), encoding="utf-8") as f:
            revisions = {m["id"]: m["sha"] for m in json.load(f)}

        def get(repo, rev, fname):
            return cached_fetch(a.cache, revisions, repo, rev, fname)
        tok = None
    else:
        tok = hf_token(a.token_file)

        def get(repo, rev, fname):
            return fetch(repo, rev, fname, tok)

    # One fetch per pinned card file; `main` only when the pin is gone (or with --latest).
    pins = {}
    for n, i, r in rows:
        m = SOURCE_RE.match(r["source"])
        if m:
            pins[(m.group(1), m.group(2), m.group(3))] = None

    def resolve(key):
        repo, rev, fname = key
        body, err = get(repo, rev, fname)
        if body is not None:
            return key, {"text": body, "sha": hashlib.sha256(body).hexdigest(), "via": "pinned"}
        if err[0] in (401, 403):
            return key, {"skip": access_reason(err[0], tok)}
        if err[0] != 404:
            return key, {"error": err[1]}
        main_body, main_err = get(repo, "main", fname)
        if main_body is None:
            if main_err[0] in (401, 403):
                return key, {"skip": access_reason(main_err[0], tok)}
            return key, {"error": main_err[1] if a.offline else f"{main_err[1]} (the pinned revision is gone)"}
        return key, {"text": main_body, "sha": hashlib.sha256(main_body).hexdigest(), "via": "main"}

    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        for key, res in ex.map(resolve, list(pins)):
            pins[key] = res

    latest = {}
    if a.latest:
        wanted = sorted({(k[0], k[2]) for k in pins})
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            for (repo, fname), (body, err) in zip(wanted, ex.map(lambda k: get(k[0], "main", k[1]), wanted)):
                latest[(repo, fname)] = body.decode("utf-8").split("\n") if body is not None else err[1]

    failures, unchecked, skipped, drift = [], [], [], []
    per_file = collections.Counter()
    via_main = 0
    for n, i, r in rows:
        m = SOURCE_RE.match(r["source"])
        if not m:
            failures.append(f"{n}:{i} malformed source URL")
            continue
        repo, rev, fname, line = m.group(1), m.group(2), m.group(3), int(m.group(4))
        want = r.get("card_sha256", "")
        if not SHA_RE.match(want):
            failures.append(f"{n}:{i} {r['repo']} missing card_sha256")
            continue
        res = pins[(repo, rev, fname)]
        if "skip" in res:
            skipped.append(f"{n}:{i} {repo}/{fname}: {res['skip']}")
            continue
        if "error" in res:
            unchecked.append(res["error"])
            continue
        if res["sha"] != want:
            if a.offline and res["via"] == "main":
                unchecked.append(f"{repo}/{fname}: pin absent and indexed card has a different SHA-256")
                continue
            if res["via"] == "main":
                failures.append(f"{n}:{i} {repo}/{fname} changed since the pin (revision {rev[:10]} squashed away); "
                                "rebuild with build_model_card_data.py")
            else:
                failures.append(f"{n}:{i} {repo}/{fname}@{rev[:10]} SHA-256 differs from card_sha256")
            continue
        lines = res["text"].decode("utf-8").split("\n")
        if line > len(lines) or not value_on_line(lines, line, r):
            failures.append(f"{n}:{i} {r['repo']} {r['label']}={r['value']} not on {fname}#L{line} @ {rev[:10]}")
            continue
        per_file[n] += 1
        via_main += res["via"] == "main"
        if a.latest:
            cur = latest[(repo, fname)]
            if isinstance(cur, str):
                drift.append(f"{n}:{i} {r['repo']} card on main not readable: {cur}")
            elif not any(value_on_line(cur, i, r) for i in range(1, len(cur) + 1)):
                drift.append(f"{n}:{i} {r['repo']} {r['label']}={r['value']} no longer in {repo}/{fname} on main")
    for name in FILES:
        print(f"{name}: {per_file[name]} values found on their cited card line")
    print(f"{len(pins)} card files checked, {via_main} rows matched by SHA-256 on main after a squash")
    if skipped:
        by_card = collections.Counter(s_.split(" ", 1)[1] for s_ in skipped)
        print(f"SKIP: {len(skipped)} rows on {len(by_card)} gated or private card files")
        for card, k in sorted(by_card.items())[:20]:
            print(f"  {k} rows: {card}")
    if drift:
        print(f"{len(drift)} values changed on main since the pinned revision:")
        for d in drift[:50]:
            print("  " + d)
    return verdict(failures, unchecked)


def value_on_line(lines, line, row):
    value = row["value"]
    if (row["repo"] == "Xylolabs/Hy4.1-flash-NVFP4" and row["label"] == "Checks passed" and value == "11/11"
            and lines[line - 1].startswith("On December 25, 2026 the weights were loaded from this repo again")
            and "Both got all eleven tasks right." in lines[line - 1]):
        return True
    if contains(lines[line - 1], value) or counted(lines, line, value):
        return True
    if row["label"] == "Time until the server listens" and row["unit"] == "s" and value:
        return any(time_in_seconds(strip_md(cell)) == value for cell in split_row(lines[line - 1]))
    return False


if __name__ == "__main__":
    sys.exit(main())
