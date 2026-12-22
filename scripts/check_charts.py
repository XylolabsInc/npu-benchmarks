#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Re-render every chart into a temporary directory and compare it with assets/charts.

    python3 scripts/check_charts.py

Exit 0 when every committed PNG matches a fresh render and no chart is missing or extra.
Outside Linux x86_64, where the committed charts are rendered, a chart also matches when no
color value differs by more than one level. Exit 1 when a chart's pixels differ (the committed
chart is stale) or a file is missing or extra; 3 when only the bytes differ and the pixels match, which means a different
matplotlib, Pillow or zlib build than the one in requirements-charts.txt.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "assets" / "charts"


def pixels(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def one_level_apart(a: np.ndarray, b: np.ndarray) -> bool:
    """True when the images have the same size and no color value differs by more than one."""
    return a.shape == b.shape and int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max(initial=0)) <= 1


def main() -> int:
    reference_platform = (platform.system(), platform.machine()) == ("Linux", "x86_64")
    with tempfile.TemporaryDirectory(prefix="npb-charts-") as tmp:
        out = Path(tmp)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "render_charts.py"), "--out", str(out)],
                       check=True, stdout=subprocess.DEVNULL)
        fresh = {p.name: p for p in out.glob("*.png")}
        committed = {p.name: p for p in CHARTS.glob("*.png")}
        same, enc_only, close, stale = [], [], [], []
        for name in sorted(fresh.keys() & committed.keys()):
            a, b = fresh[name], committed[name]
            if a.read_bytes() == b.read_bytes():
                same.append(name)
            elif pixels(a).shape == pixels(b).shape and (pixels(a) == pixels(b)).all():
                enc_only.append(name)
            elif not reference_platform and one_level_apart(pixels(a), pixels(b)):
                close.append(name)
            else:
                stale.append(name)
        missing = sorted(fresh.keys() - committed.keys())
        extra = sorted(committed.keys() - fresh.keys())
    print(f"{len(same)} of {len(fresh)} charts byte-identical to a fresh render")
    if close:
        print(f"{len(close)} match within one color level (rendered on {platform.system()} {platform.machine()}):")
        for n in close:
            print(f"  {n}")
    for label, names in (("pixels differ (stale, re-render and commit)", stale),
                         ("bytes differ, pixels match (different encoder build)", enc_only),
                         ("not committed", missing), ("committed but no longer rendered", extra)):
        if names:
            print(f"{len(names)} {label}:")
            for n in names:
                print(f"  {n}")
    if stale or missing or extra:
        return 1
    return 3 if enc_only and reference_platform else 0


if __name__ == "__main__":
    sys.exit(main())
