#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Render reproducible light and dark benchmark charts directly from data/*.csv.

PNGs are written by ``write_png``: raw pixels from matplotlib, one fixed filter, zlib level 9 and
no text chunks (no Software or date stamp), so the same matplotlib wheel on the same platform
gives the same bytes. ``scripts/check_charts.py`` re-renders and compares.

    python3 scripts/render_charts.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Callable, Sequence

import chartstyle as cs
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, NullFormatter, PercentFormatter
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "assets" / "charts"

# Official public theoretical peak memory bandwidth (decimal GB/s = 10^9 B/s).
PEAK_BW_GBS: dict[str, float] = {
    "NVIDIA H200 (1 GPU)": 4800.0,
    "Blackhole 4c TP4": 2048.0,
    "Blackhole 2c TP2": 1024.0,
    "Apple M5 Max": 614.0,
    "DGX Spark GB10 x2": 546.0,
    "Blackhole 1c": 512.0,
    "DGX Spark GB10": 273.0,
    "Apple iPad M5": 153.0,
    "Apple M4": 120.0,
    "Apple iPad M4": 120.0,
    "Snapdragon 8 Elite Gen 5": 84.8,
    "DEEPX DX-M1": 44.8,
    "QCS6490 DragonWing (Kryo)": 25.6,
    "QCS6490 DragonWing (HTP v68)": 25.6,
}

# Active decoder weight bytes streamed per decode token (decimal GB = 10^9 B),
# measured from published safetensors headers / GGUF sizes (excluding unused
# vision/audio/MTP towers and untied input embedding lookup tables).
ACTIVE_GB: dict[tuple[str, str], float] = {
    # MLX 4-bit (measured from Xylolabs/*-MLX-4bit safetensors headers)
    ("Nanbeige4.3-33B", "MLX 4-bit"): 18.453,
    ("Gemma-4-31B", "MLX 4-bit"): 17.974,
    ("Qwen3.5-27B", "MLX 4-bit"): 14.779,
    ("Qwen3.8-27B", "MLX 4-bit"): 14.418,
    ("Gemma-4-12B", "MLX 4-bit"): 6.896,
    ("Qwen3.5-9B", "MLX 4-bit"): 5.065,
    ("Qwen3-8B", "MLX 4-bit"): 4.367,
    ("Llama-3.1-8B-Instruct", "MLX 4-bit"): 4.348,
    ("Mistral-7B-Instruct-v0.3", "MLX 4-bit"): 4.128,
    # GGUF Q4_K_M / UD-Q4_K_M / Q4_0 (file size minus untied token_embd)
    ("Gemma-4-31B", "GGUF Q4_K_M"): 18.308,
    ("Qwen3.5-27B", "GGUF Q4_K_M"): 16.091,
    ("Qwen3.8-27B", "GGUF Q4_K_M"): 15.844,
    ("Qwen3.8-27B", "GGUF UD-Q4_K_M"): 15.844,
    ("Qwen3.8-27B", "FP8"): 25.730,
    ("Qwen3.5-9B", "GGUF Q4_K_M"): 4.944,
    ("Llama-3.1-8B-Instruct", "GGUF Q4_K_M"): 4.694,
    ("Qwen3-8B", "GGUF Q4_K_M"): 4.678,
    ("Mistral-7B-Instruct-v0.3", "GGUF Q4_K_M"): 4.293,
    ("Qwen3-4B", "GGUF Q4_0 / Q4_1 / Q6_K"): 2.250,
    # Tenstorrent Blackhole Tensix packed (measured from bfp*-packed/ headers,
    # excluding visual/audio/MTP towers and untied BF16 embed_tokens)
    ("Qwen3.5-27B", "bfp4-packed"): 16.279,
    ("Qwen3.8-27B", "bfp4-packed"): 15.087,
    ("Llama-3.1-8B-Instruct", "bfp8-packed"): 8.467,
    ("Gemma-4-12B", "bfp4-packed"): 8.146,
    ("Llama-3.1-8B-Instruct", "bfp4-packed"): 6.095,
    ("Qwen3.5-9B", "bfp4-packed"): 5.928,
    ("Qwen3-8B", "bfp4-packed"): 5.907,
    ("Mistral-7B-Instruct-v0.3", "bfp4-packed"): 4.195,
    # Edge NPUs (exact compiled artifact / active weight footprints)
    ("LiquidAI/LFM3-1.7B", "INT8 DXNN"): 1.620,
    ("kakaocorp/kanana-2-o-1.3b", "W4A16+W8"): 0.740,
    ("Kanana-2-o-1.3b", "GGUF Q4_K_M"): 0.800,
}

# --------------------------------------------------------------------------- style

DPI = 220
PANEL_TITLE_SIZE = 11.5
GROUP_SIZE = cs.TICK_SIZE + 0.3
VALUE_SIZE = cs.SMALL_SIZE - 0.6
KEY_SIZE = cs.SMALL_SIZE + 0.6
CALLOUT_SIZE = cs.SMALL_SIZE - 0.2
REF_DASH = (0, (5, 3))

# Hardware configuration -> (chartstyle target, variant). The vendor hue identifies the hardware; negative
# variants are deeper steps and positive ones lighter tints for a vendor's other configurations. Four-step
# sets use -2..1: in light mode tints 1 and 2 sit only 1.1-1.4:1 apart.
HW: dict[str, tuple[str, int]] = {
    "m5": ("apple", 0),          # Apple M5 Max
    "m4": ("apple", 1),          # Apple M4 and iPad M4
    "ipad_m5": ("apple", -1),    # Apple iPad M5
    "h200": ("nvidia", 0),
    "gb10": ("nvidia", 1),       # DGX Spark GB10
    "gb10x2": ("nvidia", -1),    # DGX Spark GB10 x2 (TP2)
    "snap": ("qualcomm", -1),    # Snapdragon 8 Elite Gen 5
    "qc": ("qualcomm", 0),       # QCS6490 DragonWing Hexagon HTP v68 NPU
    "qc_cpu": ("qualcomm", 1),   # QCS6490 DragonWing Kryo CPU
    "bh": ("tenstorrent", 0),    # Blackhole 1 chip
    "bh4": ("tenstorrent", -2),  # Blackhole 4 chips TP4
    "bh2": ("tenstorrent", -1),  # Blackhole 2 chips TP2
    "bh_base": ("tenstorrent", 1),  # Blackhole 1 chip without custom kernels
    "dx": ("deepx", 0),          # DX-M1 open runtime
    "dx_vendor": ("deepx", 1),   # DX-M1 vendor DX-RT
    "mla": ("mobilint", 0),      # MLA100
}
HW["bh1"] = HW["bh"]


def disp(text: str) -> str:
    """Barlow's hyphens touch, so "--kernels" reads as an em dash; a hair space keeps the two apart."""
    return text.replace("--", "- -")


def hw(th: cs.Theme, key: str) -> str:
    target, variant = HW[key]
    return th.hw_color(target, variant)


def by_vendor(items, key: Callable) -> list:
    """Stable sort into the validated adjacent-bar vendor order (chartstyle.HW_ROLES)."""
    rank = {role: i for i, role in enumerate(cs.HW_ROLES)}
    return sorted(items, key=lambda it: rank.get(HW[key(it)][0], len(rank)))


def swatch(color: str, label: str) -> Line2D:
    return Line2D([], [], marker="s", linestyle="None", markersize=9, markerfacecolor=color,
                  markeredgecolor="none", label=disp(label))


def mark(th: cs.Theme, color: str, marker: str, label: str) -> Line2D:
    return Line2D([], [], marker=marker, linestyle="None", markersize=7, markerfacecolor=color,
                  markeredgecolor=th.surface, markeredgewidth=0.8, label=disp(label))


def ref_key(th: cs.Theme, label: str) -> Line2D:
    return Line2D([], [], color=th.ink2, lw=1.0, linestyle=REF_DASH, label=label)


def ref_line(th: cs.Theme, ax, x: float) -> None:
    ax.axvline(x, color=th.ink2, lw=1.0, linestyle=REF_DASH, zorder=2)


def axis_titles(th: cs.Theme, ax, x: str | None = None, y: str | None = None) -> None:
    """Same caps axis titles as chartstyle.finish, for every panel."""
    kw = dict(color=th.ink2, fontsize=cs.LABEL_SIZE, fontfamily=cs.LABEL_FONT, fontweight=500)
    if x:
        ax.set_xlabel(x.upper(), labelpad=7, **kw)
    if y:
        ax.set_ylabel(y.upper(), labelpad=9, **kw)


def new_figure(th: cs.Theme, size: tuple[float, float], n: int):
    fig = plt.figure(figsize=size, dpi=DPI)
    axes = [fig.add_axes((0.1 + 0.45 * i, 0.1, 0.4, 0.8)) for i in range(n)]
    return fig, axes


def log_axis(ax, lo: float, hi: float, ticks: Sequence[float], fmt: Callable[[float], str]) -> None:
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(list(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v)))
    ax.xaxis.set_minor_formatter(NullFormatter())


def hbars(th: cs.Theme, ax, groups, *, bar_gap: float = 0.28, group_gap: float = 1.1,
          base: float = 0.0) -> None:
    """Grouped horizontal bars drawn top to bottom, values at bar ends in secondary ink.

    groups: [(group label, [(value, colour, text[, text_x])])]. ``base`` is the bar root (the
    left x limit on log axes).
    """
    cs.style_axes(th, ax, grid_axes="x")
    ax.tick_params(axis="y", which="both", left=False, right=False)
    halo = [patheffects.withStroke(linewidth=2.6, foreground=th.surface)]
    y = 0.0
    ticks, labels = [], []
    for label, entries in groups:
        start = y
        for value, color, text, *rest in entries:
            yc = -(y + 0.5)
            ax.barh(yc, value - base, height=1.0, left=base, color=color, edgecolor="none", zorder=3)
            if text:
                ax.annotate(disp(text), (rest[0] if rest else value, yc), xytext=(4, 0), textcoords="offset points",
                            va="center", ha="left", fontsize=VALUE_SIZE, color=th.ink2, zorder=4,
                            annotation_clip=False, path_effects=halo)
            y += 1.0 + bar_gap
        y = (y - bar_gap) if entries else (y + 1.0)
        ticks.append(-(start + y) / 2)
        labels.append(disp(label))
        y += group_gap
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, color=th.ink, fontsize=GROUP_SIZE, fontweight=500)
    ax.set_ylim(-(y - group_gap + 0.6), 0.6)


def place_callouts(th: cs.Theme, fig, ax, items: Sequence[tuple[str, tuple[float, float]]]) -> None:
    """Label scatter points without covering any marker or earlier label; a hairline leads back to the point.

    Run after compose() so the axes are at their final size. Each label takes the nearest free spot on
    rings of growing radius around its point.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    box = ax.get_window_extent(r)
    obstacles: list[Bbox] = []

    def block(x: float, y: float, rad: float) -> None:
        obstacles.append(Bbox.from_extents(x - rad, y - rad, x + rad, y + rad))

    for line in ax.get_lines():
        rad = line.get_markersize() * px / 2 + 1.5 * px
        for x, y in ax.transData.transform(line.get_xydata()):
            if box.x0 - rad <= x <= box.x1 + rad and box.y0 - rad <= y <= box.y1 + rad:
                block(x, y, rad)
    halo = [patheffects.withStroke(linewidth=3.0, foreground=th.surface)]
    leader = cs.mix(th.grid, th.ink2, 0.45)
    angles = range(0, 360, 15)
    taken: list[Bbox] = []
    leaders: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def crosses(a, b, c, d) -> bool:
        def orient(p, q, r_):
            return (q[0] - p[0]) * (r_[1] - p[1]) - (q[1] - p[1]) * (r_[0] - p[0])
        return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0

    def seg_dist(q, a, b) -> float:
        ax_, ay_, bx_, by_ = a[0], a[1], b[0], b[1]
        L2 = (bx_ - ax_) ** 2 + (by_ - ay_) ** 2
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((q[0] - ax_) * (bx_ - ax_) + (q[1] - ay_) * (by_ - ay_)) / L2))
        return math.hypot(q[0] - ax_ - t * (bx_ - ax_), q[1] - ay_ - t * (by_ - ay_))

    # Earlier leaders plus their continuation past the point: a new leader running along either makes two labels
    # on near-coincident points read as one line through both.
    guides: list[tuple[tuple[float, float], tuple[float, float]]] = []
    targets = [tuple(ax.transData.transform(xy)) for _, xy in items]

    for idx, (text, xy) in enumerate(items):
        text = disp(text)
        others = [t for j, t in enumerate(targets) if j != idx]
        best = None
        for dist in (9, 16, 24, 32, 40, 50, 62, 76, 92, 110, 130, 150):
            for a in angles:
                dx, dy = dist * math.cos(math.radians(a)), dist * math.sin(math.radians(a))
                ha = "left" if dx > 1 else "right" if dx < -1 else "center"
                va = "bottom" if dy > 1 else "top" if dy < -1 else "center"
                t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                                fontsize=CALLOUT_SIZE)
                bb = t.get_window_extent(r)
                t.remove()
                if not (bb.x0 >= box.x0 + 4 * px and bb.x1 <= box.x1 - 4 * px
                        and bb.y0 >= box.y0 + 4 * px and bb.y1 <= box.y1 - 4 * px):
                    continue
                padded = bb.padded(3 * px)
                if any(padded.overlaps(o) for o in taken):
                    continue
                p0 = tuple(ax.transData.transform(xy))
                p1 = (p0[0] + dx * px, p0[1] + dy * px)
                if any(crosses(p0, p1, a, b) for a, b in leaders):
                    continue
                if any(o.contains(p0[0] + (p1[0] - p0[0]) * k / 10, p0[1] + (p1[1] - p0[1]) * k / 10)
                       for o in taken for k in range(1, 10)):
                    continue
                hits = sum(padded.overlaps(o) for o in obstacles)
                cost = hits * 1000 + dist * 0.3
                if dist > 9:
                    # Leader samples past the point's own marker: markers it runs over, another labelled point
                    # it passes (reads as pointing there) and earlier leaders it runs alongside.
                    n = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (3 * px)))
                    samples = [(p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n)
                               for k in range(n + 1) if math.hypot(dx, dy) * k / n > 6]
                    cost += 3 * sum(any(o.contains(*q) for q in samples) for o in obstacles)
                    if any(math.hypot(q[0] - t[0], q[1] - t[1]) < 6 * px for q in samples for t in others):
                        cost += 500
                    if any(seg_dist(q, a, b) < 6 * px for q in samples for a, b in guides):
                        cost += 300
                if best is None or cost < best[0]:
                    best = (cost, dist, dx, dy, ha, va, bb)
        assert best is not None, f"no room for callout {text!r}"
        _, dist, dx, dy, ha, va, bb = best
        arrow = None
        if dist > 9:
            arrow = {"arrowstyle": "-", "color": leader, "lw": 0.7, "shrinkA": 1, "shrinkB": 4}
        ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=CALLOUT_SIZE,
                    color=th.ink, arrowprops=arrow, path_effects=halo, zorder=6)
        taken.append(bb.padded(3 * px))
        if arrow:  # keep later labels and leaders off this leader
            x0, y0 = ax.transData.transform(xy)
            leaders.append(((x0, y0), (x0 + dx * px, y0 + dy * px)))
            norm = math.hypot(dx, dy)
            guides.append(((x0, y0), (x0 + dx * px, y0 + dy * px)))
            guides.append(((x0, y0), (x0 - dx / norm * 60 * px, y0 - dy / norm * 60 * px)))
            for k in range(1, 12):
                block(x0 + dx * px * k / 12, y0 + dy * px * k / 12, 1.5 * px)


def _wrap(fig, source: str | Sequence[str], max_w_pt: float) -> list[str]:
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    out: list[str] = []
    for para in [source] if isinstance(source, str) else source:
        cur = ""
        for word in disp(para).split(" "):
            trial = f"{cur} {word}" if cur else word
            t = fig.text(0, 0, trial, fontsize=cs.SMALL_SIZE)
            fits = t.get_window_extent(r).width / px <= max_w_pt
            t.remove()
            if fits or not cur:
                cur = trial
            else:
                out.append(cur)
                cur = word
        if cur:
            out.append(cur)
    return out


def _row_major(handles: list, ncol: int) -> list:
    """Reorder for matplotlib's column-major legend fill so the key reads left to right."""
    n = len(handles)
    full, extra = divmod(n, ncol)
    per_col = [full + 1] * extra + [full] * (ncol - extra)
    return [handles[row * ncol + col] for col in range(ncol) for row in range(per_col[col])]


def _key(th: cs.Theme, fig, handles: list, max_w_px: float, loc: str):
    r = fig.canvas.get_renderer()
    hl = 1.8 if any(h.get_linestyle() not in ("None", "", " ") for h in handles) else 1.0
    for ncol in range(len(handles), 0, -1):
        leg = fig.legend(handles=_row_major(handles, ncol), loc=loc, bbox_to_anchor=(0, 0), ncol=ncol,
                         frameon=False, fontsize=KEY_SIZE, labelcolor=th.ink2, handletextpad=0.4,
                         columnspacing=1.6, borderaxespad=0.0, borderpad=0.0, handlelength=hl)
        bb = leg.get_window_extent(r)
        if bb.width <= max_w_px or ncol == 1:
            return leg, bb.height
        leg.remove()
    raise AssertionError("unreachable")


def compose(th: cs.Theme, fig, axes: list, *, fig_no: int, title: str, source: Sequence[str],
            ratios: Sequence[float] | None = None, panel_titles: Sequence[str | None] | None = None,
            panel_keys: Sequence[list | None] | None = None, key: list | None = None,
            gap_pt: float = 36.0, margin_pt: float = 16.0) -> None:
    """Lay out 1-2 panels: FIG tag + title, optional shared key, panel titles and keys, footer."""
    n = len(axes)
    ratios = list(ratios or [1.0] * n)
    panel_titles = list(panel_titles or [None] * n)
    panel_keys = list(panel_keys or [None] * n)
    W, H = fig.get_figwidth() * 72.0, fig.get_figheight() * 72.0
    px = fig.dpi / 72.0
    r = fig.canvas.get_renderer()
    lines = _wrap(fig, source, W - 2 * margin_pt)
    bottom = 12 + cs.SMALL_SIZE * 1.35 * len(lines) + 14 + cs.LABEL_SIZE * 1.3 + 7 + cs.TICK_SIZE * 1.3 + 10

    # Horizontal: room for tick labels on the left and value labels / last tick on the right. Two passes
    # because value labels pinned in data units move with the axes width.
    spans: list[tuple[float, float, float]] = []
    for _ in range(3):
        fig.canvas.draw()
        lefts, rights = [], []
        for ax in axes:
            bb, tb = ax.get_window_extent(r), ax.get_tightbbox(r)
            lefts.append(max(0.0, bb.x0 - tb.x0) / px)
            rights.append(max(0.0, tb.x1 - bb.x1) / px)
        avail = W - 2 * margin_pt - sum(lefts) - sum(rights) - gap_pt * (n - 1)
        x = margin_pt
        spans = []
        for i, ax in enumerate(axes):
            w = avail * ratios[i] / sum(ratios)
            spans.append((x, x + lefts[i], w))
            ax.set_position(((x + lefts[i]) / W, bottom / H, w / W, 0.5))
            x += lefts[i] + w + rights[i] + gap_pt

    # Keys: as many columns as fit the panel (or the full width for a shared key).
    keys = []
    for i, handles in enumerate(panel_keys):
        if handles:
            edge, x0, w = spans[i]
            keys.append(_key(th, fig, handles, (x0 + w - edge) * px, "upper left"))
        else:
            keys.append(None)
    shared = _key(th, fig, key, (W - 2 * margin_pt) * px, "lower left") if key else None

    pk_block = (8 + max(h for _, h in filter(None, keys)) / px) if any(keys) else 0.0
    pt_block = (10 + PANEL_TITLE_SIZE * 1.0) if any(panel_titles) else 0.0
    sk_block = (shared[1] / px + 12) if shared else 0.0
    top = 18 + cs.TITLE_SIZE * 0.95 + 4 + 12 + sk_block + pt_block + pk_block
    for ax in axes:
        p = ax.get_position()
        ax.set_position((p.x0, bottom / H, p.width, (H - top - bottom) / H))
    fig.canvas.draw()

    axes_top = H - top
    inv = fig.transFigure.inverted()
    for i, ax in enumerate(axes):
        edge = inv.transform((min(ax.yaxis.get_tightbbox(r).x0, ax.get_window_extent(r).x0), 0))[0]
        if keys[i]:
            keys[i][0].set_bbox_to_anchor((edge, (axes_top + pk_block) / H), transform=fig.transFigure)
        if panel_titles[i]:
            fig.text(edge, (axes_top + pk_block + 10 + 2.5) / H, disp(panel_titles[i]), ha="left", va="baseline",
                     color=th.ink, fontsize=PANEL_TITLE_SIZE, fontweight=600)
    if shared:
        edge = inv.transform((min(axes[0].yaxis.get_tightbbox(r).x0, axes[0].get_window_extent(r).x0), 0))[0]
        shared[0].set_bbox_to_anchor((edge, (axes_top + pk_block + pt_block + 12) / H), transform=fig.transFigure)
    cs.finish(th, fig, axes[0], title_text=disp(title), tag=f"Fig. {fig_no}", source=lines)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def write_png(fig, path: Path) -> Path:
    """Deterministic PNG: matplotlib's pixels, Up filter on every row, zlib level 9, no metadata text."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as im:
        dpi = im.info.get("dpi", (fig.dpi, fig.dpi))[0]
        px = np.asarray(im.convert("RGBA"))
    if (px[..., 3] == 255).all():
        px, color_type = px[..., :3], 2
    else:
        color_type = 6
    h, w, c = px.shape
    rows = px.reshape(h, w * c)
    up = np.empty_like(rows)
    up[0] = rows[0]
    up[1:] = rows[1:] - rows[:-1]  # uint8 wraps mod 256, as the PNG Up filter expects
    raw = np.hstack([np.full((h, 1), 2, dtype=np.uint8), up]).tobytes()
    ppm = round(dpi / 0.0254)
    data = (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
            + _chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
            + _chunk(b"IDAT", zlib.compress(raw, 9))
            + _chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def save(fig, name: str, dark: bool) -> None:
    write_png(fig, OUT / f"{name}-{'dark' if dark else 'light'}.png")


# --------------------------------------------------------------------------- data


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def get_best_ch(
    rows: list[dict[str, str]],
    model: str,
    accelerator: str,
    precision_substr: str | None = None,
) -> float | None:
    vals = []
    for r in rows:
        if r["model"] != model or r["accelerator"] != accelerator or not r["decode_tok_s"]:
            continue
        if precision_substr and precision_substr.lower() not in r["precision"].lower():
            continue
        vals.append(float(r["decode_tok_s"]))
    return max(vals) if vals else None


def get_dx_llm(
    rows: list[dict[str, str]],
    model: str,
    vendor: bool = False,
    driver_substr: str | None = None,
) -> float:
    vals = []
    for r in rows:
        if r["model"] != model or not r["decode_tok_s"]:
            continue
        if driver_substr and driver_substr not in r["driver_stack"]:
            continue
        if vendor and "Vendor" in r["runtime_stack"]:
            vals.append(float(r["decode_tok_s"]))
        if (
            not vendor
            and ("dx-open-runtime" in r["runtime_stack"] or "zoo_llm_mega" in r["runtime_stack"])
            and r["category"] in ("llm-decode", "vlm-decoder")
        ):
            vals.append(float(r["decode_tok_s"]))
    if vals:
        return max(vals)
    raise KeyError(f"Missing DX-M1 LLM row for {model} (vendor={vendor}, driver={driver_substr})")


def get_dx_vision(rows: list[dict[str, str]], model: str) -> tuple[float, float]:
    # Returns (open_v3_fps, speedup_vs_vendor)
    for r in rows:
        if r["model"] == model and r["single_fps"]:
            fps = float(r["single_fps"])
            # Parse "1.12x stock DX-RT" from conditions to recover baseline cleanly
            import re

            m = re.search(r"(\d+\.\d+)x stock DX-RT", r["conditions"])
            spd = float(m.group(1)) if m else 1.0
            return fps, spd
    raise KeyError(f"Missing DX-M1 vision row for {model}")


def get_tt_best(
    rows: list[dict[str, str]], model: str, chips: int, kernels_only: bool | None = None
) -> float | None:
    vals = []
    for r in rows:
        if r["model"].lower() != model.lower() or int(r["chips"]) != chips or not r["tg128_d0_tok_s"]:
            continue
        has_k = "--kernels" in r["mode"] or "kernels" in r["suite"]
        if kernels_only is True and not has_k:
            continue
        if kernels_only is False and has_k:
            continue
        vals.append(float(r["tg128_d0_tok_s"]))
    return max(vals) if vals else None


# --------------------------------------------------------------------------- charts


def render_chart_1_cross_hardware(
    ch: list[dict[str, str]],
    tt: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (15.5, 9.4), 2)

    # Panel A: Mid/Large Models (7B-35B) across major platforms
    models_a = [
        "Gemma-4-31B",
        "Qwen3.8-27B",
        "Qwen3.5-27B",
        "Qwen3.6-35B-A3B",
        "gpt-oss-20b",
        "Llama-3.1-8B-Instruct",
        "Qwen3.5-9B",
        "Qwen3-8B",
        "Mistral-7B-Instruct-v0.3",
    ]
    labels_a = [
        "Gemma-4-31B",
        "Qwen3.8-27B",
        "Qwen3.5-27B",
        "Qwen3.6-35B-A3B",
        "gpt-oss-20b",
        "Llama-3.1-8B",
        "Qwen3.5-9B",
        "Qwen3-8B",
        "Mistral-7B-v0.3",
    ]
    series_a = [
        ("NVIDIA H200 (GGUF Q4)", "h200", lambda m: get_best_ch(ch, m, "NVIDIA H200 (1 GPU)")),
        ("Apple M5 Max (MLX 4-bit)", "m5", lambda m: get_best_ch(ch, m, "Apple M5 Max", "MLX 4-bit")),
        (
            "Blackhole 4c TP4 (--kernels)",
            "bh4",
            lambda m: get_best_ch(ch, m, "Blackhole p300c (4 chips TP4, --kernels)"),
        ),
        (
            "Blackhole 1c (--kernels / base)",
            "bh1",
            lambda m: get_best_ch(ch, m, "Blackhole p300c (1 chip, --kernels)")
            or get_best_ch(ch, m, "Blackhole p300c (1 chip)"),
        ),
        ("DGX Spark GB10", "gb10", lambda m: get_best_ch(ch, m, "NVIDIA GB10")),
        ("Apple M4 (GGUF Q4)", "m4", lambda m: get_best_ch(ch, m, "Apple M4")),
        ("Mobilint MLA100 (mxcc)", "mla", lambda m: get_best_ch(ch, m, "Mobilint MLA100 (ARIES, aries-open)")),
    ]
    series_a = by_vendor(series_a, lambda s: s[1])

    groups_a = []
    for m, label in zip(models_a, labels_a):
        pts = [(lbl, key, fn(m)) for lbl, key, fn in series_a if fn(m) is not None]
        groups_a.append((label, [(val, hw(th, key), f"{val:.1f}") for _, key, val in pts]))
    hbars(th, ax1, groups_a, group_gap=1.0)
    ax1.set_xlim(0, 380)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Decode throughput, tokens/s (higher is better)")

    # Panel B: Compact & Edge Models (0.6B-4B) incl. Blackhole, M5 Max, M4, iPad M5, Snapdragon, DX-M1, QCS6490
    qcs_kanana_htp = next(
        float(r["decode_tok_s"]) for r in qc if "kanana-2-o-1.3b" in r["model"].lower() and "HTP" in r["target"] and "UINT8" in r["precision"]
    )
    qcs_kanana_cpu = next(
        float(r["decode_tok_s"]) for r in qc if "kanana-2-o-1.3b" in r["model"].lower() and "Kryo" in r["target"]
    )
    qcs_q35_2b_cpu = next(
        float(r["decode_tok_s"]) for r in qc if r["model"] == "Qwen3.5-2B" and "Kryo" in r["target"]
    )
    bh_q3_06b = get_tt_best(tt, "Qwen3-0.6B", 1, True)
    dx_q3_06b = get_dx_llm(dx, "Qwen/Qwen3-0.6B", vendor=False)
    dx_q3_4b = get_dx_llm(dx, "Qwen/Qwen3-4B", vendor=False)
    dx_gemma4_e2b = get_dx_llm(dx, "google/gemma-4-E2B-it", vendor=False)
    dx_q35_2b = get_dx_llm(dx, "Qwen/Qwen3.5-2B", vendor=False)
    dx_lfm3 = get_dx_llm(dx, "LiquidAI/LFM3-1.7B", vendor=False)
    dx_lfm3_vendor = get_dx_llm(dx, "LiquidAI/LFM3-1.7B", vendor=True)
    dx_kanana = get_dx_llm(dx, "kakaocorp/kanana-2-o-1.3b", vendor=False)

    panel_b_groups = [
        (
            "Qwen3-4B",
            [
                ("NVIDIA H200 (GGUF Q4)", "h200", get_best_ch(ch, "Qwen3-4B", "NVIDIA H200 (1 GPU)")),
                ("Apple M5 Max (MLX 4-bit)", "m5", get_best_ch(ch, "Qwen3-4B", "Apple M5 Max", "MLX 4-bit")),
                ("Blackhole 1c", "bh1", get_best_ch(ch, "Qwen3-4B", "Blackhole p300c (1 chip)")),
                ("Apple M4 (GGUF Q4)", "m4", get_best_ch(ch, "Qwen3-4B", "Apple M4")),
                ("Mobilint MLA100 (mxcc)", "mla", get_best_ch(ch, "Qwen3-4B", "Mobilint MLA100 (ARIES, aries-open)")),
                ("Snapdragon 8 Elite Gen 5", "snap", get_best_ch(ch, "Qwen3-4B", "Snapdragon 8 Elite Gen 5 (SM8850)")),
                ("DEEPX DX-M1 (open runtime)", "dx", dx_q3_4b),
            ],
        ),
        (
            "Gemma-4-E2B",
            [
                ("NVIDIA H200 (GGUF Q4)", "h200", get_best_ch(ch, "Gemma-4-E2B", "NVIDIA H200 (1 GPU)")),
                ("Apple M5 Max (MLX 4-bit)", "m5", get_best_ch(ch, "Gemma-4-E2B", "Apple M5 Max", "MLX 4-bit")),
                ("Blackhole 1c (--kernels)", "bh1", get_best_ch(ch, "Gemma-4-E2B", "Blackhole p300c (1 chip, --kernels)")),
                ("Apple iPad M5 (GGUF Q4)", "ipad_m5", get_best_ch(ch, "Gemma-4-E2B", "Apple iPad M5")),
                ("Mobilint MLA100 (mxcc)", "mla", get_best_ch(ch, "Gemma-4-E2B", "Mobilint MLA100 (ARIES, aries-open)")),
                ("DEEPX DX-M1 (open runtime)", "dx", dx_gemma4_e2b),
            ],
        ),
        (
            "Qwen3.5-2B",
            [
                ("NVIDIA H200 (GGUF Q4)", "h200", get_best_ch(ch, "Qwen3.5-2B", "NVIDIA H200 (1 GPU)")),
                ("Apple M5 Max (MLX 4-bit)", "m5", get_best_ch(ch, "Qwen3.5-2B", "Apple M5 Max", "MLX 4-bit")),
                ("Apple M4 (GGUF Q4)", "m4", get_best_ch(ch, "Qwen3.5-2B", "Apple M4")),
                ("Blackhole 1c", "bh1", get_best_ch(ch, "Qwen3.5-2B", "Blackhole p300c (1 chip)")),
                ("DEEPX DX-M1 (open runtime)", "dx", dx_q35_2b),
                ("QCS6490 DragonWing (Kryo CPU)", "qc_cpu", qcs_q35_2b_cpu),
            ],
        ),
        (
            "Qwen3-0.6B",
            [
                ("Blackhole 1c (--kernels)", "bh1", bh_q3_06b),
                ("DEEPX DX-M1 (open runtime)", "dx", dx_q3_06b),
            ],
        ),
        (
            "LFM3-1.7B",
            [
                ("DEEPX DX-M1 (open runtime)", "dx", dx_lfm3),
                ("DEEPX DX-M1 (Vendor DX-RT 3.5.1)", "dx_vendor", dx_lfm3_vendor),
            ],
        ),
        (
            "Kanana-2-o-1.3B",
            [
                ("QCS6490 DragonWing (Kryo CPU)", "qc_cpu", qcs_kanana_cpu),
                ("DEEPX DX-M1 (open runtime)", "dx", dx_kanana),
                ("QCS6490 DragonWing (HTP v68 NPU)", "qc", qcs_kanana_htp),
            ],
        ),
    ]

    groups_b = []
    for m, pts in panel_b_groups:
        pts = by_vendor([(l, k, v) for l, k, v in pts if v is not None], lambda p: p[1])
        groups_b.append((m, [(v, hw(th, k), f"{v:.1f}") for _, k, v in pts]))
    hbars(th, ax2, groups_b, group_gap=1.0, base=4)
    log_axis(ax2, 4, 1150, [5, 10, 20, 50, 100, 200, 500], lambda v: f"{v:g}")
    axis_titles(th, ax2, x="Decode throughput, tokens/s, log scale (higher is better)")

    legend_b_items = [
        ("NVIDIA H200", "h200"),
        ("Apple M5 Max (MLX)", "m5"),
        ("Blackhole 1c", "bh1"),
        ("Apple M4", "m4"),
        ("Apple iPad M5", "ipad_m5"),
        ("Mobilint MLA100 (mxcc)", "mla"),
        ("Snapdragon 8 Elite Gen 5", "snap"),
        ("DEEPX DX-M1 (open runtime)", "dx"),
        ("DEEPX DX-M1 (Vendor DX-RT)", "dx_vendor"),
        ("QCS6490 DragonWing (Kryo CPU)", "qc_cpu"),
        ("QCS6490 DragonWing (HTP v68)", "qc"),
    ]
    compose(
        th, fig, [ax1, ax2], fig_no=1, ratios=[1.22, 1.0],
        title="Same-model LLM decode throughput across hardware",
        panel_titles=["7B–35B models", "0.6B–4B and edge models"],
        panel_keys=[
            [swatch(hw(th, k), lbl) for lbl, k, _ in series_a],
            [swatch(hw(th, k), lbl) for lbl, k in by_vendor(legend_b_items, lambda it: it[1])],
        ],
        source=[
            "Batch 1, plain decode, MTP off. Left panel: 128 generated tokens from an empty context.",
            "Source: Xylolabs npu-benchmarks (data/cross-hardware-llm.csv, tenstorrent-blackhole-llm.csv, deepx-dx-m1-open-runtime.csv, qualcomm-qcs6490.csv).",
        ],
    )
    save(fig, "cross-hardware-same-model", dark)


def render_chart_2_bandwidth_efficiency(
    ch: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (15.8, 8.6), 2)

    # Panel A: Peak achieved % of theoretical memory bandwidth per hardware platform
    # Formula: effective_bw (GB/s) = active_decoder_weight_GB * decode_tok_s
    qcs_kanana_cpu = next(
        float(r["decode_tok_s"]) for r in qc if "kanana-2-o-1.3b" in r["model"].lower() and "Kryo" in r["target"]
    )
    qcs_kanana_htp = next(
        float(r["decode_tok_s"]) for r in qc if "kanana-2-o-1.3b" in r["model"].lower() and "HTP" in r["target"] and "UINT8" in r["precision"]
    )
    dx_lfm3 = get_dx_llm(dx, "LiquidAI/LFM3-1.7B", vendor=False)

    peak_entries = [
        ("Apple M5 Max", "Nanbeige4.3-33B (MLX 4-bit)", get_best_ch(ch, "Nanbeige4.3-33B", "Apple M5 Max", "MLX 4-bit"), ACTIVE_GB[("Nanbeige4.3-33B", "MLX 4-bit")], "m5"),
        ("Apple M4", "Llama-3.1-8B (GGUF Q4)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Apple M4", "GGUF Q4_K_M"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "GGUF Q4_K_M")], "m4"),
        ("DGX Spark GB10", "Qwen3.8-27B (FP8 / GGUF)", get_best_ch(ch, "Qwen3.8-27B", "NVIDIA GB10", "FP8"), ACTIVE_GB[("Qwen3.8-27B", "FP8")], "gb10"),
        ("Apple iPad M5", "Llama-3.1-8B (GGUF Q4)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Apple iPad M5", "GGUF Q4_K_M"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "GGUF Q4_K_M")], "ipad_m5"),
        ("Apple iPad M4", "Llama-3.1-8B (GGUF Q4)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Apple iPad M4", "GGUF Q4_K_M"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "GGUF Q4_K_M")], "m4"),
        ("Blackhole 1c", "Qwen3-8B (bfp4-packed, --kernels)", get_best_ch(ch, "Qwen3-8B", "Blackhole p300c (1 chip, --kernels)"), ACTIVE_GB[("Qwen3-8B", "bfp4-packed")], "bh1"),
        ("DGX Spark GB10 x2", "Qwen3.8-27B (FP8 TP2)", get_best_ch(ch, "Qwen3.8-27B", "NVIDIA GB10 x2 (TP2)", "FP8"), ACTIVE_GB[("Qwen3.8-27B", "FP8")], "gb10x2"),
        ("DEEPX DX-M1", "LFM3-1.7B (dxcc + 3.2.2)", dx_lfm3, ACTIVE_GB[("LiquidAI/LFM3-1.7B", "INT8 DXNN")], "dx"),
        ("QCS6490 DragonWing (Kryo)", "Kanana-2-o-1.3B (GGUF Q4)", qcs_kanana_cpu, ACTIVE_GB[("Kanana-2-o-1.3b", "GGUF Q4_K_M")], "qc_cpu"),
        ("Snapdragon 8 Elite Gen 5", "Qwen3-4B (GGUF Q4)", get_best_ch(ch, "Qwen3-4B", "Snapdragon 8 Elite Gen 5 (SM8850)"), ACTIVE_GB[("Qwen3-4B", "GGUF Q4_0 / Q4_1 / Q6_K")], "snap"),
        ("Blackhole 2c TP2", "Gemma-4-12B (bfp4-packed, --kernels)", get_best_ch(ch, "Gemma-4-12B", "Blackhole p300c (2 chips TP2, --kernels)"), ACTIVE_GB[("Gemma-4-12B", "bfp4-packed")], "bh2"),
        ("Blackhole 4c TP4", "Llama-3.1-8B (bfp8-packed, --kernels)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Blackhole p300c (4 chips TP4, --kernels)"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "bfp8-packed")], "bh4"),
        ("NVIDIA H200 (1 GPU)", "Gemma-4-31B (GGUF Q4, batch 1)", get_best_ch(ch, "Gemma-4-31B", "NVIDIA H200 (1 GPU)"), ACTIVE_GB[("Gemma-4-31B", "GGUF Q4_K_M")], "h200"),
        ("QCS6490 DragonWing (HTP v68)", "Kanana-2-o-1.3B (W4A16 NPU)", qcs_kanana_htp, ACTIVE_GB[("kakaocorp/kanana-2-o-1.3b", "W4A16+W8")], "qc"),
    ]

    computed_a = []
    for hwname, mlabel, tg, agb, key in peak_entries:
        assert tg is not None, f"Missing tg for {hwname} {mlabel}"
        peak = PEAK_BW_GBS[hwname]
        eff = tg * agb
        pct = 100.0 * eff / peak
        computed_a.append((hwname, mlabel, eff, peak, pct, key))
    computed_a.sort(key=lambda x: -x[4])

    groups_a = []
    for hwname, mlabel, eff, peak, pct, key in computed_a:
        bw_str = f"{eff:.0f}/{peak:.0f}" if peak >= 100 else f"{eff:.1f}/{peak:.1f}"
        groups_a.append((hwname, [(pct, hw(th, key), f"{pct:.1f}%  ({bw_str} GB/s · {mlabel})")]))
    hbars(th, ax1, groups_a, group_gap=0.5)
    ref_line(th, ax1, 100.0)
    ax1.set_xlim(0, 178)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    axis_titles(th, ax1, x="Effective weight bandwidth, % of DRAM peak (higher is better)")

    # Panel B: Same-model bandwidth efficiency (%) across dense flagship models
    dense_models = [
        ("Qwen3.8-27B", "Qwen3.8-27B"),
        ("Qwen3.5-27B", "Qwen3.5-27B"),
        ("Gemma-4-31B", "Gemma-4-31B"),
        ("Qwen3.5-9B", "Qwen3.5-9B"),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
        ("Qwen3-8B", "Qwen3-8B"),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B-v0.3"),
    ]
    bw_series = [
        (
            "Apple M5 Max (614 GB/s)",
            "m5",
            lambda m: (
                get_best_ch(ch, m, "Apple M5 Max", "MLX 4-bit"),
                ACTIVE_GB.get((m, "MLX 4-bit")),
                614.0,
            ),
        ),
        (
            "Apple M4 (120 GB/s)",
            "m4",
            lambda m: (
                get_best_ch(ch, m, "Apple M4", "GGUF Q4_K_M"),
                ACTIVE_GB.get((m, "GGUF Q4_K_M")),
                120.0,
            ),
        ),
        (
            "DGX Spark GB10 (273 GB/s)",
            "gb10",
            lambda m: (
                get_best_ch(ch, m, "NVIDIA GB10", "GGUF UD-Q4_K_M"),
                ACTIVE_GB.get((m, "GGUF UD-Q4_K_M")),
                273.0,
            ),
        ),
        (
            "Blackhole 1c --kernels (512 GB/s)",
            "bh1",
            lambda m: (
                get_best_ch(ch, m, "Blackhole p300c (1 chip, --kernels)"),
                ACTIVE_GB.get((m, "bfp4-packed")),
                512.0,
            ),
        ),
        (
            "Blackhole 4c TP4 (2,048 GB/s)",
            "bh4",
            lambda m: (
                get_best_ch(ch, m, "Blackhole p300c (4 chips TP4, --kernels)"),
                ACTIVE_GB.get(
                    (m, "bfp8-packed" if m == "Llama-3.1-8B-Instruct" else "bfp4-packed")
                ),
                2048.0,
            ),
        ),
        (
            "NVIDIA H200 batch 1 (4,800 GB/s)",
            "h200",
            lambda m: (
                get_best_ch(ch, m, "NVIDIA H200 (1 GPU)", "GGUF Q4_K_M"),
                ACTIVE_GB.get((m, "GGUF Q4_K_M")),
                4800.0,
            ),
        ),
    ]
    bw_series = by_vendor(bw_series, lambda s: s[1])

    groups_b = []
    for m, label in dense_models:
        pts = []
        for lbl, key, fn in bw_series:
            tg, agb, peak = fn(m)
            if tg is not None and agb is not None:
                pts.append((lbl, key, 100.0 * tg * agb / peak))
        groups_b.append((label, [(pct, hw(th, key), f"{pct:.1f}%") for _, key, pct in pts]))
    hbars(th, ax2, groups_b, group_gap=1.0)
    ax2.set_xlim(0, 96)
    ax2.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax2, x="Effective weight bandwidth, % of DRAM peak (higher is better)")

    compose(
        th, fig, [ax1, ax2], fig_no=2, ratios=[1.18, 1.0],
        title="Batch-1 decode memory bandwidth efficiency as a share of theoretical peak",
        panel_titles=["Peak decode bandwidth utilization by platform", "Same-model efficiency, dense LLMs"],
        panel_keys=[None, [swatch(hw(th, key), lbl) for lbl, key, _ in bw_series]],
        source=[
            "Effective BW = Active decoder weight bytes/token (excluding vision/MTP & untied input embeddings) × decode tokens/s. Official peak specs: H200 4,800 · BH 512/chip · M5 Max 614 · GB10 273 · iPad M5 153 · M4 120 · SD8EG5 84.8 · DX-M1 44.8 · QCS6490 DragonWing 25.6 GB/s.",
        ],
    )
    save(fig, "memory-bandwidth-efficiency", dark)


def render_chart_3_blackhole_scaling_energy(
    tt: list[dict[str, str]],
    dark: bool,
) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (15.5, 7.8), 2)

    # Panel A: Blackhole 1c base -> 1c --kernels -> 2c TP2 -> 4c TP4 scaling
    models = [
        ("gpt-oss-20b", "gpt-oss-20b"),
        ("Nemotron-3-Nano-30B-A3B", "Nemotron-3-Nano-30B"),
        ("Qwen3.5-9B", "Qwen3.5-9B"),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B-v0.3"),
        ("Llama-3.1-8B", "Llama-3.1-8B"),
        ("Qwen3-8B", "Qwen3-8B"),
        ("Qwen4-35B-A3B", "Qwen4-35B-A3B"),
        ("Qwen3.8-27B", "Qwen3.8-27B"),
        ("gemma-4-31B", "Gemma-4-31B"),
    ]
    cfgs = [
        ("1c base", "bh_base", lambda m: get_tt_best(tt, m, 1, False)),
        ("1c --kernels", "bh1", lambda m: get_tt_best(tt, m, 1, True)),
        ("2c TP2 --kernels", "bh2", lambda m: get_tt_best(tt, m, 2, True)),
        ("4c TP4 --kernels", "bh4", lambda m: get_tt_best(tt, m, 4, True)),
    ]

    groups_a = []
    for m, label in models:
        pts = [(lbl, key, fn(m)) for lbl, key, fn in cfgs if fn(m) is not None]
        groups_a.append((label, [(val, hw(th, key), f"{val:.1f}") for _, key, val in pts]))
    hbars(th, ax1, groups_a, group_gap=1.0)
    ax1.set_xlim(0, 215)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Decode throughput, tokens/s (higher is better)")

    # Panel B: Speed (tok/s) vs Chip Energy (J/token) Pareto scatter across 1c/2c/4c
    cs.style_axes(th, ax2)
    chip_color = {1: hw(th, "bh1"), 2: hw(th, "bh2"), 4: hw(th, "bh4")}
    chip_marker = {1: "o", 2: "s", 4: "^"}
    chip_label = {1: "1 chip (512 GB/s)", 2: "2 chips TP2 (1,024 GB/s)", 4: "4 chips TP4 (2,048 GB/s)"}

    # Deduplicate to best point per (model, chips) where both tg and energy are present
    best_pt: dict[tuple[str, int], tuple[float, float, str]] = {}
    for r in tt:
        if not r["tg128_d0_tok_s"] or not r["energy_j_per_tok"]:
            continue
        chips = int(r["chips"])
        if chips not in chip_color:
            continue
        tg = float(r["tg128_d0_tok_s"])
        ej = float(r["energy_j_per_tok"])
        key = (r["model"], chips)
        if key not in best_pt or tg > best_pt[key][0]:
            best_pt[key] = (tg, ej, r["variant"])

    for chips in (1, 2, 4):
        xs = [v[1] for (m, c), v in best_pt.items() if c == chips]
        ys = [v[0] for (m, c), v in best_pt.items() if c == chips]
        ax2.plot(xs, ys, linestyle="None", marker=chip_marker[chips], markersize=7, color=chip_color[chips],
                 markeredgecolor=th.surface, markeredgewidth=0.8, zorder=4)

    # Labelled points: (caption, the best_pt keys it describes, show "tok/s"). The numbers come from best_pt at
    # the CSV's precision (tok/s to 0.1, J/token to 0.001); a caption over two points shows their range.
    callouts = [
        ("Qwen3-0.6B (1c)", [("Qwen3-0.6B", 1)], True),
        ("Nemotron-30B-A3B (2c)", [("Nemotron-3-Nano-30B-A3B", 2)], True),
        ("gpt-oss-20b (2c)", [("gpt-oss-20b", 2)], True),
        ("Nemotron-30B (1c)", [("Nemotron-3-Nano-30B-A3B", 1)], False),
        ("Qwen3.5-9B / Mistral-7B (4c)", [("Qwen3.5-9B", 4), ("Mistral-7B-Instruct-v0.3", 4)], True),
        ("Qwen3-8B (1c)", [("Qwen3-8B", 1)], False),
        ("Qwen3.8-27B (4c)", [("Qwen3.8-27B", 4)], False),
        ("Gemma-4-31B (4c)", [("gemma-4-31B", 4)], False),
    ]

    def span(vals: list[float], fmt: str) -> str:
        lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
        return lo if lo == hi else f"{lo}–{hi}"

    labels_b = []
    for caption, keys, units in callouts:
        keys = [k for k in keys if k in best_pt]
        if not keys:
            continue
        tok = span([best_pt[k][0] for k in keys], "{:.1f}")
        joule = span([best_pt[k][1] for k in keys], "{:.3f}")
        text = f"{caption}\n{tok}{' tok/s' if units else ''} · {joule} J"
        labels_b.append((text, (best_pt[keys[0]][1], best_pt[keys[0]][0])))

    # Limits follow the data so every point is drawn whole.
    all_ej = [v[1] for v in best_pt.values()]
    all_tg = [v[0] for v in best_pt.values()]
    x_lo, x_hi = min(all_ej) / 1.35, max(all_ej) * 1.35
    y_lo, y_hi = min(all_tg) / 1.35, max(all_tg) * 1.35
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xticks([t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if x_lo <= t <= x_hi])
    ax2.set_yticks([t for t in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if y_lo <= t <= y_hi])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    axis_titles(th, ax2, x="Chip Vcore energy per token, J/token, log scale (lower is better)",
                y="Decode tokens/s, log scale (higher is better)")

    compose(
        th, fig, [ax1, ax2], fig_no=3, ratios=[1.15, 1.0],
        title="Tenstorrent Blackhole p300c multi-chip scaling and energy efficiency",
        panel_titles=["Custom kernel and multi-chip scaling", "Decode speed against chip energy (Vcore hwmon)"],
        panel_keys=[
            [swatch(hw(th, key), lbl) for lbl, key, _ in cfgs],
            [mark(th, chip_color[c], chip_marker[c], chip_label[c]) for c in (1, 2, 4)],
        ],
        source=[
            "128 generated tokens from an empty context.",
            "Source: Xylolabs data/tenstorrent-blackhole-llm.csv (4× Blackhole p300c, batch 1, plain decode, MTP off; chip Vcore hwmon power).",
        ],
    )
    place_callouts(th, fig, ax2, labels_b)
    save(fig, "blackhole-scaling-and-energy", dark)


def render_chart_4_edge_npus(
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (15.5, 7.0), 2)
    c_llm, c_vision = th.hw_color("deepx", 0), th.hw_color("deepx", 1)

    # Panel A: DEEPX DX-M1 dxm1-open 3.0.0 speedup over vendor DX-RT across LLMs & Vision/openpilot
    # Speedup factors verified in data/deepx-dx-m1-open-runtime.csv conditions & rows
    dx_items = [
        ("SmolLM2-135M (LLM)", get_dx_llm(dx, "SmolLM2-135M-Instruct", driver_substr="3.0.0"), 1.77, "tok/s"),
        ("Qwen3-0.6B (LLM)", get_dx_llm(dx, "Qwen3-0.6B", driver_substr="3.0.0"), 1.55, "tok/s"),
        ("LFM3-1.7B (LLM)", get_dx_llm(dx, "LiquidAI/LFM3-1.7B", driver_substr="3.0.0"), 1.43, "tok/s"),
        ("MobileNetV2 (Cls)", *get_dx_vision(dx, "MobileNetV2"), "FPS"),
        ("openpilot Super Leicht 2", *get_dx_vision(dx, "commaai/openpilot Super Leicht 2"), "FPS"),
        ("openpilot Springbock", *get_dx_vision(dx, "commaai/openpilot Springbock"), "FPS"),
        ("ResNet-50 (Cls)", *get_dx_vision(dx, "ResNet-50"), "FPS"),
    ]

    groups_a = []
    for label, val, spd, unit in dx_items:
        text = f"{spd:.2f}×  ({val:,.1f} {unit})" if val >= 100 else f"{spd:.2f}×  ({val:.2f} {unit})"
        groups_a.append((label, [(spd, c_llm if unit == "tok/s" else c_vision, text)]))
    hbars(th, ax1, groups_a, group_gap=0.5)
    ref_line(th, ax1, 1.0)
    ax1.set_xlim(0, 2.55)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Speedup over vendor DX-RT (higher is better)")

    # Panel B: Qualcomm QCS6490 Hexagon HTP v68 NPU vs 4x Kryo A78 CPU (Prefill & Decode)
    def qc_metric(model_sub: str, target_sub: str, col_name: str, prec_sub: str = "") -> float:
        for r in qc:
            if (
                model_sub.lower() in r["model"].lower()
                and target_sub.lower() in r["target"].lower()
                and (not prec_sub or prec_sub.lower() in r["precision"].lower())
                and r[col_name]
            ):
                return float(r[col_name])
        raise KeyError(f"Missing QCS6490 row: {model_sub} {target_sub} {col_name}")

    q_groups = [
        (
            "Kanana-2-o-1.3B\nPrefill, 128-token prompt",
            qc_metric("kanana-2-o-1.3b", "HTP", "prefill_tok_s", "UINT8"),
            qc_metric("kanana-2-o-1.3b", "Kryo", "prefill_tok_s"),
            "1.51× NPU",
        ),
        (
            "Nanbeige4.3-3B\nPrefill, 128-token prompt",
            qc_metric("Nanbeige4.3-3B", "HTP", "prefill_tok_s"),
            qc_metric("Nanbeige4.3-3B", "Kryo", "prefill_tok_s"),
            "3.14× NPU",
        ),
        (
            "Kanana-2-o-1.3B\nDecode, 32 tokens",
            qc_metric("kanana-2-o-1.3b", "HTP", "decode_tok_s", "UINT8"),
            qc_metric("kanana-2-o-1.3b", "Kryo", "decode_tok_s"),
            "0.35× NPU",
        ),
        (
            "Nanbeige4.3-3B\nDecode, 32 tokens",
            qc_metric("Nanbeige4.3-3B", "HTP", "decode_tok_s"),
            qc_metric("Nanbeige4.3-3B", "Kryo", "decode_tok_s"),
            "0.67× NPU",
        ),
    ]

    c_npu, c_cpu = hw(th, "qc"), hw(th, "qc_cpu")
    groups_b = [
        (lbl, [(npu_v, c_npu, f"{npu_v:.2f}  ({note})"), (cpu_v, c_cpu, f"{cpu_v:.2f}")])
        for lbl, npu_v, cpu_v, note in q_groups
    ]
    hbars(th, ax2, groups_b, group_gap=1.0)
    ax2.set_xlim(0, 178)
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax2, x="Throughput, tokens/s (higher is better)")

    compose(
        th, fig, [ax1, ax2], fig_no=4, ratios=[1.18, 1.0],
        title="Edge NPU benchmarks on DEEPX DX-M1 and QCS6490 DragonWing",
        panel_titles=["DEEPX DX-M1: dxm1-open 3.0.0 vs vendor DX-RT",
                      "QCS6490 DragonWing: 100% Hexagon HTP v68 vs 4× Kryo CPU"],
        panel_keys=[
            [swatch(c_llm, "Resident LLM decode (tokens/s)"), swatch(c_vision, "Vision / openpilot 1-stream (FPS)"),
             ref_key(th, "Vendor DX-RT baseline (1.00×)")],
            [swatch(c_npu, "Hexagon HTP v68 NPU (W4A16, 0% CPU fallback)"),
             swatch(c_cpu, "4× Kryo A78 CPU (llama.cpp GGUF Q4_K_M)")],
        ],
        source=[
            "Left panel: bit-exact, 0.000000 diff. Right panel: ctx_len = 1024.",
            "Source: Xylolabs data/deepx-dx-m1-open-runtime.csv (DX-M1 PCIe Gen3 x4, fw 2.7.6) and data/qualcomm-qcs6490.csv (QCS6490 DragonWing, QNN 2.53.0).",
        ],
    )
    save(fig, "edge-npu-summary", dark)


def render_chart_5_dx_m1_runtime_comparison(
    dx: list[dict[str, str]],
    dark: bool,
) -> None:
    import re

    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (15.8, 8.0), 2)
    c_llm, c_vision = th.hw_color("deepx", 0), th.hw_color("deepx", 1)
    c_dxcc, c_ttft = th.hw_color("deepx", 2), th.hw_color("deepx", -2)

    # Panel A: Same-DXNN bit-exact runtime speedup vs vendor DX-RT (+ LFM3-1.7B dxcc & Gemma-4-E2B TTFT)
    lfm3_open = get_dx_llm(dx, "LiquidAI/LFM3-1.7B", driver_substr="3.0.0")
    lfm3_vendor = get_dx_llm(dx, "LiquidAI/LFM3-1.7B", vendor=True)
    lfm3_dxcc = get_dx_llm(dx, "LiquidAI/LFM3-1.7B", driver_substr="3.2.2")
    smol_open = get_dx_llm(dx, "SmolLM2-135M-Instruct", driver_substr="3.0.0")
    q3_06b_open = get_dx_llm(dx, "Qwen3-0.6B", driver_substr="3.0.0")
    g4_row = next(
        r for r in dx
        if r["model"] == "google/gemma-4-E2B-it" and "3.1.0" in r["driver_stack"]
    )
    m_g4 = re.search(r"TTFT ([\d.]+) ms \(([\d.]+)x DEEPX v0\.4\.3 ([\d.]+) ms\)", g4_row["conditions"])
    assert m_g4 is not None
    g4_ttft_open, g4_ttft_spd, g4_ttft_ref = float(m_g4.group(1)), float(m_g4.group(2)), float(m_g4.group(3))

    mob_fps, mob_spd = get_dx_vision(dx, "MobileNetV2")
    sl2_fps, sl2_spd = get_dx_vision(dx, "commaai/openpilot Super Leicht 2")
    spr_fps, spr_spd = get_dx_vision(dx, "commaai/openpilot Springbock")
    rn50_fps, rn50_spd = get_dx_vision(dx, "ResNet-50")

    panel_a = [
        ("LFM3-1.7B (dxcc + open RT)", lfm3_dxcc / lfm3_vendor, f"{lfm3_dxcc / lfm3_vendor:.2f}x  ({lfm3_dxcc:.2f} vs {lfm3_vendor:.2f} tok/s)", c_dxcc),
        ("SmolLM2-135M (same DXNN)", 1.77, f"1.77x  ({smol_open:.2f} tok/s)", c_llm),
        ("Qwen3-0.6B (same DXNN)", 1.55, f"1.55x  ({q3_06b_open:.2f} tok/s)", c_llm),
        ("Gemma-4-E2B (TTFT vs v0.4.3)", g4_ttft_spd, f"{g4_ttft_spd:.2f}x  ({g4_ttft_open:.0f} vs {g4_ttft_ref:.0f} ms)", c_ttft),
        ("LFM3-1.7B (same DXNN)", lfm3_open / lfm3_vendor, f"{lfm3_open / lfm3_vendor:.2f}x  ({lfm3_open:.2f} vs {lfm3_vendor:.2f} tok/s)", c_llm),
        ("MobileNetV2 (same DXNN)", mob_spd, f"{mob_spd:.2f}x  ({mob_fps:,.1f} FPS)", c_vision),
        ("openpilot Super Leicht 2", sl2_spd, f"{sl2_spd:.2f}x  ({sl2_fps:.1f} FPS)", c_vision),
        ("openpilot Springbock", spr_spd, f"{spr_spd:.2f}x  ({spr_fps:.1f} FPS)", c_vision),
        ("ResNet-50 (same DXNN)", rn50_spd, f"{rn50_spd:.2f}x  ({rn50_fps:.1f} FPS)", c_vision),
    ]

    hbars(th, ax1, [(lbl, [(spd, col, note)]) for lbl, spd, note, col in panel_a], group_gap=0.5)
    ref_line(th, ax1, 1.0)
    ax1.set_xlim(0, 2.88)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Speedup over vendor DX-RT / DEEPX v0.4.3 (higher is better)")

    # Panel B: 11 Speech Recognition models (dxm1-open 3.2.2 vs DEEPX v0.4.3 on 11.065 s clip)
    asr_rows = []
    for r in dx:
        if r["category"] == "asr-end-to-end" and "3.2.2" in r["driver_stack"]:
            m = re.search(r"([\d.]+)x DEEPX v0\.4\.3 \(([\d.]+) s\)", r["conditions"])
            if m:
                spd = float(m.group(1))
                ref_s = float(m.group(2))
                open_s = float(r["wall_ms"]) / 1000.0
                short = r["model"].split("/")[-1]
                asr_rows.append((short, spd, open_s, ref_s))
    asr_rows.sort(key=lambda x: -x[1])
    assert len(asr_rows) == 11, f"Expected 11 speech rows, got {len(asr_rows)}"

    c_whisper, c_sense = th.hw_color("deepx", 0), th.hw_color("deepx", 1)
    groups_b = [
        (short, [(spd, c_sense if "SenseVoice" in short else c_whisper, f"{spd:.2f}x  ({open_s:.2f} vs {ref_s:.2f} s)")])
        for short, spd, open_s, ref_s in asr_rows
    ]
    hbars(th, ax2, groups_b, group_gap=0.5)
    ref_line(th, ax2, 1.0)
    ax2.set_xlim(0, 1.72)
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax2, x="Speedup over official DEEPX v0.4.3 (higher is better)")

    compose(
        th, fig, [ax1, ax2], fig_no=5, ratios=[1.08, 1.0],
        title="DEEPX DX-M1 open runtime vs vendor DX-RT",
        panel_titles=["LLM, vision and openpilot speedup over the vendor stack",
                      "Speech, 11 models: dx-open-runtime vs DEEPX v0.4.3"],
        panel_keys=[
            [swatch(c_llm, "Same-DXNN LLM (bit-exact)"), swatch(c_vision, "Same-DXNN Vision / openpilot (bit-exact)"),
             swatch(c_dxcc, "dxcc + open runtime (compiler + RT)"), swatch(c_ttft, "Same-compiler TTFT vs v0.4.3")],
            [swatch(c_whisper, "OpenAI Whisper (10 models, exact FP32 tokens)"),
             swatch(c_sense, "SenseVoiceSmall (exact FP32 tokens)"), ref_key(th, "DEEPX v0.4.3 baseline (1.00x)")],
        ],
        source=[
            "Right panel: 11.065 s clip.",
            "Source: Xylolabs data/deepx-dx-m1-open-runtime.csv (DEEPX DX-M1 PCIe 3.0 x4, fw 2.7.6, zero libdxrt.so; Ryzen 5 9600X / 64 GB DDR5-5200 / Ubuntu 26.04.1 LTS). Same-DXNN pairs: max_abs_diff = 0.",
        ],
    )
    save(fig, "dx-m1-runtime-comparison", dark)


def _mla_split(model: str) -> tuple[str, str]:
    """'org/Name (W8A16, Global8 M=64)' -> ('Name', 'W8A16, Global8 M=64')."""
    name, _, build = model.partition(" (")
    return name.split("/")[-1], build.rstrip(")")


def render_chart_6_mla100_summary(mla: list[dict[str, str]], dark: bool) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (15.8, 10.4), 2)
    c_w8, c_mix = th.hw_color("mobilint", 0), th.hw_color("mobilint", 1)

    # Global8 text decoders: (tokens/s, J/token), the energy None where the row has no power figure
    w8: dict[str, tuple[float, float | None]] = {}
    mix: dict[str, tuple[float, float | None]] = {}
    for r in mla:
        name, build = _mla_split(r["model"])
        if r["category"] != "llm-mxcc" or r["mode"] != "global8":
            continue
        tg = float(r["decode_tok_s"])
        side = w8 if build.startswith("W8A16") else mix
        if name not in side or tg > side[name][0]:
            side[name] = (tg, float(r["power_w"]) / tg if r["power_w"] else None)

    order = sorted(w8, key=lambda m: -w8[m][0])
    groups = [(m, [(w8[m][0], c_w8, f"{w8[m][0]:.1f}")]
               + ([(mix[m][0], c_mix, f"{mix[m][0]:.1f}")] if m in mix else [])) for m in order]
    hbars(th, ax1, groups, bar_gap=0.2, group_gap=0.7)
    ax1.set_xlim(0, 60)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Decode throughput, tokens/s (higher is better)")

    cs.style_axes(th, ax2)
    for side, color, marker in ((w8, c_w8, "o"), (mix, c_mix, "^")):
        pts = [(e, v) for v, e in side.values() if e is not None]
        ax2.plot([e for e, _ in pts], [v for _, v in pts], linestyle="None", marker=marker,
                 markersize=8, color=color, markeredgecolor=th.surface, markeredgewidth=0.8, zorder=4)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.25, 6.5)
    ax2.set_ylim(3.5, 70)
    ax2.set_xticks([0.3, 0.5, 1, 2, 3, 5])
    ax2.set_yticks([5, 10, 20, 50])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    axis_titles(th, ax2, x="Total card energy per token, J/token, log scale (lower is better)",
                y="Decode tokens/s, log scale (higher is better)")

    watts = [e * v for side in (w8, mix) for v, e in side.values() if e is not None]
    compose(
        th, fig, [ax1, ax2], fig_no=6, ratios=[1.1, 1.0],
        title="Mobilint MLA100 (ARIES) LLM decode and card energy, our compiler, runtime and driver",
        panel_titles=["Decode by model", "Throughput against total card energy"],
        key=[swatch(c_w8, "W8A16"), swatch(c_mix, "W4A16 (some layers W8) or W6A16")],
        source=[
            f"Batch 1, greedy, MTP off, all 8 cores (Global8). Card power {min(watts):.0f}-{max(watts):.0f} W, total card, from the driver's hwmon over decode without its first second. Right panel: builds with a power figure.",
            "128 generated tokens; 32 on gemma-4-E2B, 12B, and the W8A16 E2B-it and 12B-it builds; 9 to 13 on Llama-3.2-3B-Instruct and the W8A16 Qwen3.5-4B and 9B, which reached their end token. Source: data/mobilint-mla100.csv (MLA100 PCIe 4.0 x8, fw 1.2.8).",
        ],
    )
    save(fig, "mobilint-mla100-summary", dark)


def _get_bh_1c_decode(tt: list[dict[str, str]], model: str) -> float | None:
    traced = [
        float(r["tg128_d0_tok_s"])
        for r in tt
        if r["model"].lower() == model.lower()
        and int(r["chips"]) == 1
        and r["tg128_d0_tok_s"]
        and "traced" in r["mode"]
    ]
    if traced:
        return max(traced)
    eager = [
        float(r["tg128_d0_tok_s"])
        for r in tt
        if r["model"].lower() == model.lower() and int(r["chips"]) == 1 and r["tg128_d0_tok_s"]
    ]
    return max(eager) if eager else None


def _get_mla_decode(mla: list[dict[str, str]], names: tuple[str, ...]) -> float | None:
    """MLA100 batch-1 decode of our fastest mxcc build of the model."""
    vals = [
        float(r["decode_tok_s"])
        for r in mla
        if r["category"] == "llm-mxcc" and r["model"].partition(" (")[0] in names and r["decode_tok_s"]
    ]
    return max(vals) if vals else None


def _get_dx_npu_decode(dx: list[dict[str, str]], names: tuple[str, ...]) -> float | None:
    vals = [
        float(r["decode_tok_s"])
        for r in dx
        if r["model"] in names
        and r["decode_tok_s"]
        and "Vendor" not in r["runtime_stack"]
        and r["category"] in ("llm-decode", "vlm-decoder", "vlm-decode", "asr-end-to-end")
    ]
    return max(vals) if vals else None


def _get_qc_htp_decode(qc: list[dict[str, str]], prefixes: tuple[str, ...]) -> float | None:
    vals = [
        float(r["decode_tok_s"])
        for r in qc
        if ("HTP" in r["target"] or "NPU" in r["target"])
        and r["decode_tok_s"]
        and any(r["model"].startswith(p) for p in prefixes)
    ]
    return max(vals) if vals else None


NO_LABEL: Callable[[float], str] = lambda _v: ""


def _npu_groups(th: cs.Theme, rows: list[tuple[str, list[tuple[str, float]]]],
                fmt: Callable[[float], str] = lambda v: f"{v:.1f}"):
    """(label, [(hw key, value)]) rows -> hbars groups in vendor order."""
    return [(label, [(v, hw(th, k), fmt(v)) for k, v in by_vendor(entries, lambda e: e[0])])
            for label, entries in rows]


def render_chart_7_npu_only_llm_by_model(
    tt: list[dict[str, str]],
    mla: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (16.2, 13.2), 2)

    def build_rows(
        specs: list[tuple[str, str | None, tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    ) -> list[tuple[str, list[tuple[str, float]]]]:
        out: list[tuple[str, list[tuple[str, float]]]] = []
        for label, bh_m, mla_m, dx_m, qc_m in specs:
            entries: list[tuple[str, float]] = []
            if bh_m:
                v = _get_bh_1c_decode(tt, bh_m)
                if v is not None:
                    entries.append(("bh", v))
            if mla_m:
                v = _get_mla_decode(mla, mla_m)
                if v is not None:
                    entries.append(("mla", v))
            if dx_m:
                v = _get_dx_npu_decode(dx, dx_m)
                if v is not None:
                    entries.append(("dx", v))
            if qc_m:
                v = _get_qc_htp_decode(qc, qc_m)
                if v is not None:
                    entries.append(("qc", v))
            assert len(entries) >= 2, f"Expected >=2 NPU entries for {label}, got {entries}"
            out.append((label, entries))
        return out

    # Panel A: 0.135B-4B class
    specs_a = [
        ("SmolLM2-135M-Instruct", "SmolLM2-135M-Instruct", (), ("SmolLM2-135M-Instruct",), ("HuggingFaceTB/SmolLM2-135M-Instruct",)),
        ("MiniCPM5-1B", "MiniCPM5-1B", ("openbmb/MiniCPM5-1B",), ("openbmb/MiniCPM5-1B",), ("openbmb/MiniCPM5-1B",)),
        ("Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct", ("meta-llama/Llama-3.2-1B-Instruct",), ("meta-llama/Llama-3.2-1B-Instruct",), ("meta-llama/Llama-3.2-1B-Instruct",)),
        ("Qwen3-0.6B", "Qwen3-0.6B", (), ("Qwen/Qwen3-0.6B",), ()),
        ("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct", (), ("Qwen/Qwen2.5-0.5B-Instruct",), ("Qwen/Qwen2.5-0.5B-Instruct",)),
        ("Qwen3-1.7B", "Qwen3-1.7B", ("Qwen/Qwen3-1.7B",), ("Qwen/Qwen3-1.7B",), ("Qwen/Qwen3-1.7B",)),
        ("Qwen3-VL-2B-Instruct", "Qwen3-VL-2B-Instruct", (), ("Qwen/Qwen3-VL-2B-Instruct",), ("Qwen/Qwen3-VL-2B-Instruct",)),
        ("Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct", ("meta-llama/Llama-3.2-3B-Instruct",), ("meta-llama/Llama-3.2-3B-Instruct",), ("meta-llama/Llama-3.2-3B-Instruct",)),
        ("MiniCPM5-2B", "MiniCPM5-2B", ("openbmb/MiniCPM5-2B",), ("openbmb/MiniCPM5-2B",), ("openbmb/MiniCPM5-2B",)),
        ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", (), ("Qwen/Qwen2.5-1.5B-Instruct",), ()),
        ("Qwen3-4B", "Qwen3-4B", ("Qwen/Qwen3-4B",), ("Qwen/Qwen3-4B",), ("Qwen/Qwen3-4B (",)),
        ("Gemma-4-E2B-it", "gemma-4-E2B-it", ("google/gemma-4-E2B-it",), ("google/gemma-4-E2B-it",), ("google/gemma-4-E2B-it",)),
        ("Gemma-4-E4B-it", "gemma-4-E4B-it", ("google/gemma-4-E4B-it",), ("google/gemma-4-E4B-it (W6 GPTQ compact FFN single-bank, FP32 spin-pool KV)", "google/gemma-4-E4B-it (W6 GPTQ compact FFN single-bank, PLE + GeGLU)", "google/gemma-4-E4B-it (W6 GPTQ single-bank, PLE + GeGLU)"), ("google/gemma-4-E4B-it",)),
        ("LFM3-1.7B", "LFM3-1.7B", ("LiquidAI/LFM3-1.7B",), ("LiquidAI/LFM3-1.7B",), ("LiquidAI/LFM3-1.7B",)),
        ("Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", (), ("Qwen/Qwen2.5-3B-Instruct (full-W8, dxcc mega)",), ("Qwen/Qwen2.5-3B-Instruct",)),
        ("Nanbeige4.3-3B (44L)", "Nanbeige4.3-3B", (), ("Nanbeige/Nanbeige4.3-3B (22Lx2 Looped)",), ("Nanbeige/Nanbeige4.3-3B",)),
    ]

    # Panel B: Qwen3.5, Qwen3-VL and the 7B-12B class
    specs_b = [
        ("Qwen3.5-0.8B", "Qwen3.5-0.8B", ("Qwen/Qwen3.5-0.8B",), ("Qwen/Qwen3.5-0.8B",), ("Qwen/Qwen3.5-0.8B (",)),
        ("Qwen3.5-2B", "Qwen3.5-2B", ("Qwen/Qwen3.5-2B",), ("Qwen/Qwen3.5-2B",), ("Qwen/Qwen3.5-2B (",)),
        ("Qwen3-VL-4B-Instruct", "Qwen3-VL-4B-Instruct", (), ("Qwen/Qwen3-VL-4B-Instruct (3-core sharded W6/W4 single-bank, v5b)",), ("Qwen/Qwen3-VL-4B-Instruct",)),
        ("Qwen3-8B", "Qwen3-8B", ("Qwen/Qwen3-8B",), (), ("Qwen/Qwen3-8B (",)),
        ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct", (), (), ("Qwen/Qwen3-VL-8B-Instruct",)),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct", ("meta-llama/Llama-3.1-8B-Instruct",), (), ("meta-llama/Llama-3.1-8B-Instruct",)),
        ("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct", (), (), ("Qwen/Qwen2.5-7B-Instruct (",)),
        ("Gemma-4-12B-it", "gemma-4-12B-it", ("google/gemma-4-12B-it",), (), ("google/gemma-4-12B-it",)),
    ]

    rows_a = build_rows(specs_a)
    rows_b = build_rows(specs_b)

    hbars(th, ax1, _npu_groups(th, rows_a, NO_LABEL), bar_gap=0.22, group_gap=1.6)
    ax1.set_xlim(0, 355)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Decode throughput, tokens/s (higher is better)")

    hbars(th, ax2, _npu_groups(th, rows_b, NO_LABEL), bar_gap=0.3, group_gap=3.0)
    ax2.set_xlim(0, 265)
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax2, x="Decode throughput, tokens/s (higher is better)")

    labels = {
        "bh": "Tenstorrent Blackhole p300c (1 chip, traced --kernels)",
        "mla": "Mobilint MLA100 (ARIES, mxcc + aries-open-runtime)",
        "dx": "DEEPX DX-M1 (dxm1-open / dxcc, INT8 or W6)",
        "qc": "QCS6490 DragonWing (Hexagon HTP v68 NPU)",
    }
    compose(
        th, fig, [ax1, ax2], fig_no=7, ratios=[1.18, 1.0],
        title="NPU-only LLM and VLM decode by model across all four dedicated NPUs",
        panel_titles=["0.135B–4B models", "Qwen3.5, Qwen3-VL and 7B–12B models"],
        key=[swatch(hw(th, k), labels[k]) for k in by_vendor(list(labels), lambda k: k)],
        source=[
            "Batch 1, MTP off.",
            "Source: Xylolabs data/*.csv (100% dedicated NPU rows; GPUs & CPU-only rows excluded). Blackhole: 1 chip, 128 generated tokens from an empty context (TP2 reaches 109.8 on Qwen3-8B, TP4 reaches 106.0 on Llama-3.1-8B). QCS6490: HTP v68, 32 generated tokens.",
            "MLA100: our fastest mxcc build of each model on aries-open-runtime and aries-open-driver (fw 1.2.8), 128 generated tokens (Llama-3.2-3B-Instruct stopped after 9).",
        ],
    )
    save(fig, "npu-only-llm-by-model", dark)


def render_chart_8_npu_only_edge_llm_by_model(
    mla: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (16.2, 13.0), 2)

    def build_edge(
        specs: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    ) -> list[tuple[str, list[tuple[str, float]]]]:
        out: list[tuple[str, list[tuple[str, float]]]] = []
        for label, mla_m, dx_m, qc_m in specs:
            entries: list[tuple[str, float]] = []
            if mla_m:
                v = _get_mla_decode(mla, mla_m)
                if v is not None:
                    entries.append(("mla", v))
            if dx_m:
                v = _get_dx_npu_decode(dx, dx_m)
                if v is not None:
                    entries.append(("dx", v))
            if qc_m:
                v = _get_qc_htp_decode(qc, qc_m)
                if v is not None:
                    entries.append(("qc", v))
            assert len(entries) >= 2, f"Expected >=2 edge NPU entries for {label}, got {entries}"
            out.append((label, entries))
        return out

    # Panel A: Fast sub-2B edge models (0-60 linear)
    specs_a = [
        ("Qwen3.5-0.8B", ("Qwen/Qwen3.5-0.8B",), ("Qwen/Qwen3.5-0.8B",), ("Qwen/Qwen3.5-0.8B (",)),
        ("Llama-3.2-1B-Instruct", ("meta-llama/Llama-3.2-1B-Instruct",), ("meta-llama/Llama-3.2-1B-Instruct",), ("meta-llama/Llama-3.2-1B-Instruct",)),
        ("Qwen3-1.7B", ("Qwen/Qwen3-1.7B",), ("Qwen/Qwen3-1.7B",), ("Qwen/Qwen3-1.7B",)),
        ("MiniCPM5-1B", ("openbmb/MiniCPM5-1B",), ("openbmb/MiniCPM5-1B",), ("openbmb/MiniCPM5-1B",)),
        ("LFM2.5-1.2B-Instruct", ("LiquidAI/LFM2.5-1.2B-Instruct",), ("LiquidAI/LFM2.5-1.2B-Instruct",), ("LiquidAI/LFM2.5-1.2B-Instruct",)),
        ("LFM2.5-1.2B-Thinking", ("LiquidAI/LFM2.5-1.2B-Thinking",), ("LiquidAI/LFM2.5-1.2B-Thinking",), ("LiquidAI/LFM2.5-1.2B-Thinking",)),
    ]

    # Panel B: 1.3B-12B models (0-36 linear)
    specs_b = [
        ("Qwen3.5-2B", ("Qwen/Qwen3.5-2B",), ("Qwen/Qwen3.5-2B",), ("Qwen/Qwen3.5-2B (",)),
        ("Qwen2.5-3B-Instruct", (), ("Qwen/Qwen2.5-3B-Instruct (full-W8, dxcc mega)",), ("Qwen/Qwen2.5-3B-Instruct",)),
        ("Llama-3.2-3B-Instruct", ("meta-llama/Llama-3.2-3B-Instruct",), ("meta-llama/Llama-3.2-3B-Instruct",), ("meta-llama/Llama-3.2-3B-Instruct",)),
        ("Qwen3-4B", ("Qwen/Qwen3-4B",), ("Qwen/Qwen3-4B",), ("Qwen/Qwen3-4B (",)),
        ("LFM3-1.7B", ("LiquidAI/LFM3-1.7B",), ("LiquidAI/LFM3-1.7B",), ("LiquidAI/LFM3-1.7B",)),
        ("Qwen3-VL-2B-Instruct", (), ("Qwen/Qwen3-VL-2B-Instruct",), ("Qwen/Qwen3-VL-2B-Instruct",)),
        ("Kanana-2-o-1.3B", (), ("kakaocorp/kanana-2-o-1.3b",), ("kakaocorp/kanana-2-o-1.3b",)),
        ("MiniCPM5-2B", ("openbmb/MiniCPM5-2B",), ("openbmb/MiniCPM5-2B",), ("openbmb/MiniCPM5-2B",)),
        ("Gemma-4-E2B-it", ("google/gemma-4-E2B-it",), ("google/gemma-4-E2B-it",), ("google/gemma-4-E2B-it",)),
        ("Gemma-4-E4B-it", ("google/gemma-4-E4B-it",), ("google/gemma-4-E4B-it (W6 GPTQ compact FFN single-bank, FP32 spin-pool KV)", "google/gemma-4-E4B-it (W6 GPTQ compact FFN single-bank, PLE + GeGLU)", "google/gemma-4-E4B-it (W6 GPTQ single-bank, PLE + GeGLU)"), ("google/gemma-4-E4B-it",)),
        ("LFM2.5-2.6B", ("LiquidAI/LFM2.5-2.6B",), ("LiquidAI/LFM2.5-2.6B",), ("LiquidAI/LFM2.5-2.6B",)),
        ("Nanbeige4.3-3B (44L)", (), ("Nanbeige/Nanbeige4.3-3B (22Lx2 Looped)",), ("Nanbeige/Nanbeige4.3-3B",)),
        ("Qwen3-VL-4B-Instruct", (), ("Qwen/Qwen3-VL-4B-Instruct (3-core sharded W6/W4 single-bank, v5b)",), ("Qwen/Qwen3-VL-4B-Instruct",)),
        ("Llama-3.1-8B-Instruct", ("meta-llama/Llama-3.1-8B-Instruct",), (), ("meta-llama/Llama-3.1-8B-Instruct",)),
        ("Qwen3-8B", ("Qwen/Qwen3-8B",), (), ("Qwen/Qwen3-8B (",)),
        ("Gemma-4-12B-it", ("google/gemma-4-12B-it",), (), ("google/gemma-4-12B-it",)),
    ]

    rows_a = build_edge(specs_a)
    rows_b = build_edge(specs_b)

    hbars(th, ax1, _npu_groups(th, rows_a, NO_LABEL), bar_gap=0.35, group_gap=1.4)
    ax1.set_xlim(0, 60)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax1, x="Decode throughput, tokens/s (higher is better)")

    hbars(th, ax2, _npu_groups(th, rows_b, NO_LABEL), group_gap=1.0)
    ax2.set_xlim(0, 35.5)
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis_titles(th, ax2, x="Decode throughput, tokens/s (higher is better)")

    labels = {
        "mla": "Mobilint MLA100 (16 GiB LPDDR4X, mxcc + aries-open-runtime)",
        "dx": "DEEPX DX-M1 (4 GiB LPDDR5, dxm1-open / dxcc, INT8 or W6)",
        "qc": "QCS6490 DragonWing (Hexagon HTP v68 NPU, W4A16/W8A16)",
    }
    compose(
        th, fig, [ax1, ax2], fig_no=8, ratios=[1.05, 1.0],
        title="Edge NPU-only decode by model: Mobilint MLA100, DEEPX DX-M1 and QCS6490 DragonWing",
        panel_titles=["Fast sub-2B models", "1.3B–12B models (zoomed scale)"],
        key=[swatch(hw(th, k), labels[k]) for k in by_vendor(list(labels), lambda k: k)],
        source=[
            "Source: Xylolabs data/mobilint-mla100.csv, deepx-dx-m1-open-runtime.csv, qualcomm-qcs6490.csv (models that run on at least two of the three; batch 1, MTP off, Kryo CPU rows excluded). Split linear scales keep both fast sub-2B and larger rows legible.",
            "MLA100: our fastest mxcc build of each model on aries-open-runtime and aries-open-driver (fw 1.2.8), 128 generated tokens (Llama-3.2-3B-Instruct stopped after 9).",
        ],
    )
    save(fig, "npu-only-edge-llm-by-model", dark)


def render_chart_9_npu_only_vision_speech_by_model(
    tt_tasks: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    import re

    th = cs.setup(dark)
    fig, (ax1, ax2) = new_figure(th, (16.0, 8.8), 2)

    def bh_vision_fps(model: str) -> float:
        vals = [
            float(r["primary_value"])
            for r in tt_tasks
            if r["task"] == "vision" and r["model"].lower() == model.lower() and r["primary_metric"] == "fps"
        ]
        assert vals, f"Missing Blackhole vision row for {model}"
        return max(vals)

    def dx_fps(model: str) -> float:
        r = next(x for x in dx if x["model"] == model and x["single_fps"] and "Vendor" not in x["runtime_stack"])
        return float(r["single_fps"])

    def qc_vision_fps(model: str, prec_substr: str = "W8A8") -> float:
        r = next(
            x
            for x in qc
            if x["model"] == model
            and ("HTP" in x["target"] or "NPU" in x["target"])
            and prec_substr in x["precision"]
            and x["latency_ms"]
        )
        m = re.search(r"(\d+(?:\.\d+)?)\s+FPS", r["conditions"])
        return float(m.group(1)) if m else 1000.0 / float(r["latency_ms"])

    # Panel A: Strictly comparable single-stream (1-in-flight, batch 1) Vision & openpilot FPS
    vis_rows: list[tuple[str, list[tuple[str, float]]]] = [
        (
            "MobileNetV2\n(224x224)",
            [
                ("dx", dx_fps("MobileNetV2")),
                ("bh", bh_vision_fps("MobileNetV2")),
            ],
        ),
        (
            "ResNet-50\n(224x224)",
            [
                ("dx", dx_fps("ResNet-50")),
                ("bh", bh_vision_fps("ResNet-50")),
            ],
        ),
        (
            "openpilot\nSuper Leicht 2*",
            [
                ("qc", qc_vision_fps("commaai/openpilot Super Leicht 2 (Driver monitoring)", "W8A8")),
                ("dx", dx_fps("commaai/openpilot Super Leicht 2")),
                ("bh", bh_vision_fps("openpilot-driver-monitoring")),
            ],
        ),
        (
            "openpilot\nSpringbock*",
            [
                ("qc", qc_vision_fps("commaai/openpilot Springbock (Driving)", "W8A8")),
                ("dx", dx_fps("commaai/openpilot Springbock")),
                ("bh", bh_vision_fps("openpilot-driving")),
            ],
        ),
    ]

    hbars(th, ax1, _npu_groups(th, vis_rows, lambda v: f"{v:,.1f} FPS"), group_gap=1.3, base=10)
    log_axis(ax1, 10, 2500, [10, 25, 50, 100, 250, 500, 1000, 2500], lambda x: f"{int(x):,}")
    axis_titles(th, ax1, x="Single-stream synchronous FPS, log scale (higher is better)")

    # Panel B: Speech Recognition (ASR) E2E Real-Time Factor (RTF, lower is better)
    def bh_asr_rtf(model: str) -> float:
        vals = [
            float(r["primary_value"])
            for r in tt_tasks
            if r["task"] == "asr" and r["model"].lower() == model.lower() and r["primary_metric"] == "rtf"
        ]
        return min(vals)

    def dx_asr_rtf(model: str) -> float:
        vals = []
        for r in dx:
            if r["category"] == "asr-end-to-end" and r["model"] == model and "Vendor" not in r["runtime_stack"]:
                m_e2e = re.search(r"E2E real-time factor (\d+\.\d+)", r["conditions"])
                if m_e2e:
                    vals.append(float(m_e2e.group(1)))
                    continue
                matches = re.findall(r"real-time factor (\d+\.\d+)", r["conditions"])
                if matches:
                    vals.append(float(matches[-1]))
                elif r["wall_ms"]:
                    vals.append(float(r["wall_ms"]) / 11065.0)
        return min(vals)

    def qc_asr_rtf(exact_prefix: str) -> float:
        vals = [
            float(r["rtf"])
            for r in qc
            if r["category"] in ("npu-custom-asr", "npu-custom")
            and ("HTP" in r["target"] or "NPU" in r["target"])
            and r["model"].startswith(exact_prefix)
            and r["rtf"]
        ]
        assert vals, f"Missing QCS6490 ASR row for {exact_prefix}"
        return min(vals)

    asr_rows: list[tuple[str, list[tuple[str, float]]]] = [
        (
            "Whisper-tiny",
            [
                ("bh", bh_asr_rtf("whisper-tiny")),
                ("dx", dx_asr_rtf("openai/whisper-tiny")),
            ],
        ),
        (
            "Whisper-base",
            [
                ("bh", bh_asr_rtf("whisper-base")),
                ("dx", dx_asr_rtf("openai/whisper-base")),
            ],
        ),
        (
            "Whisper-small",
            [
                ("bh", bh_asr_rtf("whisper-small")),
                ("dx", dx_asr_rtf("openai/whisper-small")),
            ],
        ),
        (
            "Whisper-medium",
            [
                ("bh", bh_asr_rtf("whisper-medium")),
                ("dx", dx_asr_rtf("openai/whisper-medium")),
            ],
        ),
        (
            "Whisper-\nlarge-v3-turbo",
            [
                ("bh", bh_asr_rtf("whisper-large-v3-turbo")),
                ("qc", qc_asr_rtf("openai/whisper-large-v3-turbo (")),
                ("dx", dx_asr_rtf("openai/whisper-large-v3-turbo")),
            ],
        ),
        (
            "Whisper-large-v3",
            [
                ("bh", bh_asr_rtf("whisper-large-v3")),
                ("dx", dx_asr_rtf("openai/whisper-large-v3")),
                ("qc", qc_asr_rtf("openai/whisper-large-v3 (")),
            ],
        ),
    ]

    hbars(th, ax2, _npu_groups(th, asr_rows, lambda v: f"{v:.4f}" if v < 0.1 else f"{v:.3f}"),
          group_gap=1.1, base=0.0045)
    ref_line(th, ax2, 1.0)
    ax2.annotate("1.0x real-time", (1.0, 1.0), xycoords=("data", "axes fraction"), xytext=(-5, -6),
                 textcoords="offset points", ha="right", va="top", fontsize=VALUE_SIZE, color=th.ink2, zorder=5)
    log_axis(ax2, 0.0045, 1.35, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], lambda x: f"{x:g}")
    axis_titles(th, ax2, x="End-to-end real-time factor (RTF), log scale (lower is better)")

    labels = {
        "bh": "Tenstorrent Blackhole p300c (1c traced --kernels)",
        "dx": "DEEPX DX-M1 (dxm1-open 3.0.0 / 3.2.2 INT8)",
        "qc": "QCS6490 DragonWing (HTP v68 W8A8 Vision / W8A16 ASR)",
    }
    compose(
        th, fig, [ax1, ax2], fig_no=9, ratios=[1.0, 1.08],
        title="NPU-only vision, driving and speech benchmarks by model",
        panel_titles=["Vision and openpilot single-stream FPS (1-in-flight, batch 1)",
                      "Speech recognition (ASR) end-to-end RTF"],
        key=[swatch(hw(th, k), labels[k]) for k in by_vendor(list(labels), lambda k: k)],
        source=[
            "Vision: synchronous 1-in-flight batch-1 FPS (Blackhole MobileNetV2/ResNet-50 traced E2E H2D+exec+D2H; on-device sync 614/519 FPS; *openpilot on Blackhole: Python eager bf16x2 interpreter, no trace, 1000/median). ASR: Blackhole 30 s warm traced; DX-M1 11.065 s; QCS6490 30 s / 10.4 s / 10 s.",
        ],
    )
    save(fig, "npu-only-vision-speech-by-model", dark)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default assets/charts)")
    OUT = ap.parse_args().out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    ch = load_csv("cross-hardware-llm.csv")
    tt = load_csv("tenstorrent-blackhole-llm.csv")
    tt_tasks = load_csv("tenstorrent-blackhole-tasks.csv")
    dx = load_csv("deepx-dx-m1-open-runtime.csv")
    qc = load_csv("qualcomm-qcs6490.csv")
    mla = load_csv("mobilint-mla100.csv")

    for dark in (False, True):
        render_chart_1_cross_hardware(ch, tt, dx, qc, dark)
        render_chart_2_bandwidth_efficiency(ch, dx, qc, dark)
        render_chart_3_blackhole_scaling_energy(tt, dark)
        render_chart_4_edge_npus(dx, qc, dark)
        render_chart_5_dx_m1_runtime_comparison(dx, dark)
        render_chart_6_mla100_summary(mla, dark)
        render_chart_7_npu_only_llm_by_model(tt, mla, dx, qc, dark)
        render_chart_8_npu_only_edge_llm_by_model(mla, dx, qc, dark)
        render_chart_9_npu_only_vision_speech_by_model(tt_tasks, dx, qc, dark)

    # Charts 10-14 (vendor stack vs our stack) share this module's helpers and OUT.
    sys.modules.setdefault("render_charts", sys.modules[__name__])
    import render_stock_compare
    render_stock_compare.render_all()

    written = sorted(OUT.glob("*.png"))
    print(f"Rendered {len(written)} charts into {OUT}:")
    for p in written:
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
