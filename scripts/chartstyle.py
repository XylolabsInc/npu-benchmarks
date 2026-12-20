# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Shared chart style for every public Xylolabs chart (owner pick 2026-12-20: "datasheet").

One look everywhere: Barlow with condensed caps for axis titles, a closed frame with inward
ticks, a faint graph-paper sub-grid, one plain title with a "FIG. n" tag, and a quiet footer
for the source and test conditions. Identity comes from a fixed colour and marker per role
plus direct labels, never from a boxed legend.

Helpers:

* ``ladder_chart`` / ``render_ladder_png`` - accuracy against size (KL, top-1, chrF++)
* ``bar_chart``    - grouped horizontal bars (cross-hardware tokens/s)
* ``trend_chart``  - one series over time
* ``setup``, ``figure``, ``style_axes``, ``finish`` - building blocks for bespoke charts

Switches:

* ``OURS`` is the "ours" accent token. It mirrors the Model Zoo ``--accent``; change both together
  and re-run the palette validator.
* ``PARETO_LINES`` (env ``CHARTSTYLE_PARETO=0`` turns it off): ladder lines join each provider's
  Pareto-best files and the other files stay as open marks. Off joins every file by size.
* ``POINT_LABELS`` (off by default; env ``CHARTSTYLE_POINT_LABELS=1`` turns it on): quant and size
  labels on a few house rungs.

Palettes were checked with the dataviz ``validate_palette.js`` in both modes: rival slots and
hardware targets pass every check (adjacent CVD >= 8, normal-vision >= 15, chroma, band; one light
rival slot, lmstudio teal, is 2.5:1 and relies on its direct label), and ours clears CVD >= 8 and
normal-vision >= 15 against every slot. Ours is the site's muted slate blue, below the 0.10 chroma
floor on purpose; its thicker line, filled markers and bold label carry identity. Text inks are
>= 6.6:1 on their surfaces.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import date as _date
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import (AutoMinorLocator, FixedLocator, FuncFormatter, LogLocator, MaxNLocator,
                               NullFormatter)
from matplotlib.transforms import Bbox

FONT_DIR = Path(__file__).resolve().parent / "chartstyle_fonts"
FONT_FILES = ("Barlow-Regular.ttf", "Barlow-Medium.ttf", "Barlow-SemiBold.ttf",
              "BarlowSemiCondensed-Medium.ttf", "BarlowSemiCondensed-SemiBold.ttf")
FONT = "Barlow"
LABEL_FONT = "Barlow Semi Condensed"

# "Ours" accent token: the Model Zoo --accent (xylolabs-web 43a81ab0). Change both together.
OURS = {"light": "#3e5e86", "dark": "#99b7de"}

# One flag to switch ladder lines back to "join every file by size".
PARETO_LINES = os.environ.get("CHARTSTYLE_PARETO", "1").strip().lower() not in ("0", "false", "no", "off")
# House rung labels (IQ1_S / Q4_K_M / Q8_0) are off (owner, 2026-12-21); CHARTSTYLE_POINT_LABELS=1 brings them back.
POINT_LABELS = os.environ.get("CHARTSTYLE_POINT_LABELS", "0").strip().lower() in ("1", "true", "yes", "on")

QUANT_ROLES = ("ours", "unsloth", "bartowski", "mradermacher", "lmstudio", "ggml", "mlx")
# Hardware targets in the validated bar order (adjacent pairs pass); pass series in this order.
HW_ROLES = ("apple", "nvidia", "qualcomm", "tenstorrent", "deepx", "mobilint", "gguf")

_QUANT_ALIASES = {
    "xylolabs": "ours", "hletrd": "ours", "uncensored": "ours",
    "unsloth": "unsloth",
    "bartowski": "bartowski",
    "mradermacher": "mradermacher", "mradermacher i1": "mradermacher", "mradermacher-i1": "mradermacher",
    "lmstudio-community": "lmstudio", "lmstudio": "lmstudio",
    "ggml-org": "ggml", "llama.cpp": "ggml",
    "mlx-community": "mlx", "mlx-lm rtn": "mlx",
}
_QUANT_MARKERS = {"ours": "o", "unsloth": "s", "bartowski": "D", "mradermacher": "^",
                  "lmstudio": "v", "ggml": "P", "mlx": "X", "other": "h"}
_HW_KEYS = (("h200", "nvidia"), ("gb10", "nvidia"), ("dgx", "nvidia"), ("nvidia", "nvidia"), ("rtx", "nvidia"),
            ("apple", "apple"), ("ipad", "apple"), ("m5", "apple"), ("m4", "apple"),
            ("blackhole", "tenstorrent"), ("tenstorrent", "tenstorrent"), ("quietbox", "tenstorrent"),
            ("mla100", "mobilint"), ("mobilint", "mobilint"), ("aries", "mobilint"),
            ("dx-m1", "deepx"), ("deepx", "deepx"),
            ("qcs6490", "qualcomm"), ("snapdragon", "qualcomm"), ("qualcomm", "qualcomm"), ("hexagon", "qualcomm"),
            ("kryo", "qualcomm"), ("llama.cpp", "gguf"), ("gguf", "gguf"), ("cpu", "gguf"))

# Rival quantizer slots in QUANT_ROLES order (unsloth .. mlx): brick, ochre, rose, teal, green, violet.
_SLOTS = {
    "light": ("#8d362d", "#9a6d00", "#bb668f", "#41b7a1", "#4a7425", "#9d71b5"),
    "dark": ("#a24f39", "#c99241", "#ad518c", "#30a994", "#52752f", "#9066ac"),
}
# Hardware targets: the Model Zoo target hues (--t-mlx, --t-nvfp4, --t-qc, --t-tensix, --t-dxm1, --t-aries,
# --t-gguf), kept on their hue angle and stepped in lightness/chroma until chart marks pass the validator.
_TARGETS = {
    "light": {"apple": "#a1484c", "nvidia": "#00909c", "qualcomm": "#925126", "tenstorrent": "#7260a9",
              "deepx": "#3c672a", "mobilint": "#8c5182", "gguf": "#83610b"},
    "dark": {"apple": "#d68486", "nvidia": "#3db1b8", "qualcomm": "#d08c61", "tenstorrent": "#a491d7",
             "deepx": "#85ac6a", "mobilint": "#c486bb", "gguf": "#bc994f"},
}


@dataclass(frozen=True)
class Theme:
    dark: bool
    surface: str
    ink: str        # primary text
    ink2: str       # ticks, axis titles, labels, footer
    grid: str       # major hairlines
    grid_minor: str
    axis: str       # frame
    ours: str
    other: str

    @property
    def mode(self) -> str:
        return "dark" if self.dark else "light"

    def quant_color(self, provider: str) -> str:
        role = quant_role(provider)
        if role == "ours":
            return self.ours
        if role in QUANT_ROLES:
            return _SLOTS[self.mode][QUANT_ROLES.index(role) - 1]
        return self.other

    def hw_color(self, target: str, variant: int = 0) -> str:
        """Target hue for a hardware vendor, stepped for up to four configurations of one vendor.

        variant 0 is the base step, -1 a deeper step (toward ink), 1 and 2 lighter tints (toward the
        surface). Tints stop where they would drop below 2:1 against the surface.
        """
        base = _TARGETS[self.mode].get(hw_role(target), self.other)
        if variant == 0:
            return base
        if variant < 0:
            return mix(base, self.ink, min(0.6, 0.3 * -variant))
        t = min(0.7, 0.38 * variant)
        while t > 0.1 and contrast(mix(base, self.surface, t), self.surface) < 2.0:
            t -= 0.03
        return mix(base, self.surface, t)


# Surfaces and inks are the Model Zoo cool neutral --paper / --ink / --ink-2 / --rule tokens
# (xylolabs-web 4469c442; owner 2026-12-20: no warm or brown tint).
LIGHT = Theme(False, surface="#ffffff", ink="#16181d", ink2="#565b64", grid="#d9dde3", grid_minor="#eef0f2",
              axis="#9ea3aa", ours=OURS["light"], other="#9aa0a8")
DARK = Theme(True, surface="#16181b", ink="#e8eaed", ink2="#aeb3ba", grid="#33373d", grid_minor="#23262a",
             axis="#6a6f75", ours=OURS["dark"], other="#737881")

# Type scale (points).
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, SMALL_SIZE = 14.5, 10.0, 10.0, 8.8
OURS_LW, RIVAL_LW, OURS_MS, RIVAL_MS = 2.0, 1.1, 5.2, 4.2
MAX_LABELLED = 12  # rival labels per ladder chart


def quant_role(provider: str) -> str:
    return _QUANT_ALIASES.get(provider.strip().lower(), "other")


def hw_role(target: str) -> str:
    low = target.lower()
    for key, role in _HW_KEYS:
        if key in low:
            return role
    return "other"


def contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio."""
    def lum(c: str) -> float:
        ch = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c)]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def mix(a: str, b: str, t: float) -> str:
    ra, rb = to_rgb(a), to_rgb(b)
    return to_hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))


_FONTS_LOADED = False


def setup(dark: bool) -> Theme:
    """Register the vendored fonts and reset rcParams for one chart."""
    global _FONTS_LOADED
    if not _FONTS_LOADED:
        for f in FONT_FILES:
            font_manager.fontManager.addfont(str(FONT_DIR / f))
        _FONTS_LOADED = True
    th = DARK if dark else LIGHT
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": FONT, "font.size": TICK_SIZE, "text.color": th.ink,
        "axes.edgecolor": th.axis, "axes.labelcolor": th.ink2, "axes.facecolor": th.surface,
        "figure.facecolor": th.surface, "savefig.facecolor": th.surface,
        "xtick.color": th.axis, "ytick.color": th.axis, "xtick.labelcolor": th.ink2, "ytick.labelcolor": th.ink2,
        "axes.unicode_minus": True, "svg.fonttype": "none", "legend.frameon": False,
    })
    return th


# --------------------------------------------------------------------------- layout

_PT = 1.0 / 72.0


def figure(th: Theme, size=(11.0, 6.2), dpi: int = 150, right: float = 0.83, left: float = 0.085,
           key_row: bool = False, footer_lines: int = 1):
    """Figure and axes with margins derived from the type scale."""
    fig, ax = plt.subplots(figsize=size, dpi=dpi)
    top_pt = 18 + TITLE_SIZE * 1.2 + 14
    if key_row:
        top_pt += (SMALL_SIZE + 0.6) * 1.5 * 2 + 6
    bottom_pt = 12 + SMALL_SIZE * 1.3 * footer_lines + 14 + LABEL_SIZE * 1.3 + 7 + TICK_SIZE * 1.3 + 10
    fig.subplots_adjust(left=left, right=right, top=1 - top_pt * _PT / size[1], bottom=bottom_pt * _PT / size[1])
    style_axes(th, ax)
    return fig, ax


def style_axes(th: Theme, ax, grid_axes: str = "both") -> None:
    """Closed frame, inward ticks on all sides, hairline grid plus a faint minor grid."""
    ax.set_facecolor(th.surface)
    ax.set_axisbelow(True)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(th.axis)
        sp.set_linewidth(0.9)
    ax.tick_params(which="both", direction="in", top=True, right=True, colors=th.axis,
                   labelcolor=th.ink2, labelsize=TICK_SIZE)
    ax.tick_params(which="major", length=5, width=0.8, pad=6)
    ax.tick_params(which="minor", length=2.5, width=0.6)
    for axis in ("x", "y"):
        if axis in grid_axes or grid_axes == "both":
            ax.grid(True, axis=axis, which="major", color=th.grid, linewidth=0.7)
            ax.grid(True, axis=axis, which="minor", color=th.grid_minor, linewidth=0.5)


def finish(th: Theme, fig, ax, *, title_text: str, tag: str | None = None, x_title: str | None = None,
           y_title: str | None = None, source: str | Sequence[str] | None = None, key: Sequence | None = None) -> None:
    """FIG tag + one plain title, CAPS axis titles and a footer, all flush with the tick labels.

    No subtitle: units and the better direction live in the axis titles, provenance and test
    conditions in the footer.
    """
    kw = dict(color=th.ink2, fontsize=LABEL_SIZE, fontfamily=LABEL_FONT, fontweight=500)
    if x_title:
        ax.set_xlabel(x_title.upper(), labelpad=7, **kw)
    if y_title:
        ax.set_ylabel(y_title.upper(), labelpad=9, **kw)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    left_px = min(ax.yaxis.get_tightbbox(r).x0, ax.get_window_extent(r).x0)
    x0 = inv.transform((left_px, 0))[0]
    pt = fig.dpi / 72.0
    h_px = fig.get_figheight() * fig.dpi
    by = inv.transform((0, h_px - (18 + TITLE_SIZE * 0.95) * pt))[1]
    tx = x0
    if tag:
        t = fig.text(x0, by, tag.upper(), ha="left", va="baseline", color=th.ink2, fontsize=TITLE_SIZE * 0.8,
                     fontfamily=LABEL_FONT, fontweight=600)
        fig.canvas.draw()
        tx = inv.transform((t.get_window_extent(r).x1 + 12 * pt, 0))[0]
    fig.text(tx, by, title_text, ha="left", va="baseline", color=th.ink, fontsize=TITLE_SIZE, fontweight=600)
    if source:
        lines = [source] if isinstance(source, str) else list(source)
        for i, line in enumerate(reversed(lines)):
            fig.text(x0, inv.transform((0, (12 + i * SMALL_SIZE * 1.35) * pt))[1], line, ha="left", va="bottom",
                     color=th.ink2, fontsize=SMALL_SIZE)
    if key:
        ky = inv.transform((0, ax.get_window_extent(r).y1 + 8 * pt))[1]
        fig.legend(handles=key, loc="lower left", bbox_to_anchor=(x0, ky), ncol=4, frameon=False,
                   fontsize=SMALL_SIZE + 0.6, labelcolor=th.ink2, handletextpad=0.35, columnspacing=2.0,
                   borderaxespad=0.0, borderpad=0.0, handlelength=1.0)


def save(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- labels


def _repel(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    if out and out[-1] > hi:
        out[-1] = hi
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - gap)
    if out and out[0] < lo:
        out[0] = lo
        for i in range(1, len(out)):
            out[i] = max(out[i], out[i - 1] + gap)
    return out


class _Placer:
    """Greedy in-plot text placement that avoids other labels, drawn lines and markers, and the frame."""

    def __init__(self, fig, ax, surface: str):
        fig.canvas.draw()
        self.fig, self.ax = fig, ax
        self.r = fig.canvas.get_renderer()
        self.box = ax.get_window_extent(self.r)
        self.taken: list[Bbox] = []
        self.obstacles: list[Bbox] = []
        self.halo = [patheffects.withStroke(linewidth=3.2, foreground=surface)]
        for line in ax.get_lines():
            xy = line.get_xydata()
            if len(xy) == 0:
                continue
            pts = ax.transData.transform(xy)
            if line.get_linestyle() not in ("None", "", " ") and len(pts) > 1:
                for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 4))
                    for k in range(n + 1):
                        self._ob(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, 2.0)
            else:
                rad = line.get_markersize() * fig.dpi / 72.0 / 2 + 1
                for x, y in pts:
                    self._ob(x, y, rad)

    def _ob(self, x: float, y: float, r: float) -> None:
        self.obstacles.append(Bbox.from_extents(x - r, y - r, x + r, y + r))

    def place(self, x, y, text, candidates, force: bool = False, **kw) -> bool:
        tries = []
        for dx, dy, ha, va in candidates:
            t = self.ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                                 annotation_clip=False, path_effects=self.halo, **kw)
            bb = t.get_window_extent(self.r)
            inside = (bb.x0 >= self.box.x0 + 2 and bb.x1 <= self.box.x1 - 2
                      and bb.y0 >= self.box.y0 + 2 and bb.y1 <= self.box.y1 - 2)
            hits = sum(bb.overlaps(o) for o in self.obstacles)
            clash = any(bb.overlaps(o) for o in self.taken)
            if inside and not clash and hits == 0:
                self.taken.append(bb.padded(3))
                return True
            tries.append((not inside, clash, hits, dx, dy, ha, va))
            t.remove()
        ok = [c for c in tries if not c[0] and not c[1]]
        if force and ok:
            _, _, _, dx, dy, ha, va = min(ok, key=lambda c: c[2])
            t = self.ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                                 annotation_clip=False, path_effects=self.halo, **kw)
            self.taken.append(t.get_window_extent(self.r).padded(3))
            return True
        return False


def _right_labels(th: Theme, fig, ax, items: Sequence[tuple]) -> None:
    """Margin labels (marker swatch + name) for series ending near the right edge, with short leaders."""
    if not items:
        return
    fig.canvas.draw()
    bb = ax.get_window_extent()
    pt = fig.dpi / 72.0
    fs = SMALL_SIZE + 1.0
    gap = fs * 1.5 * pt
    rows = sorted(((ax.transData.transform((x, y))[1], x, y, t, c, mk, o) for x, y, t, c, mk, o in items),
                  key=lambda r: r[0])
    placed = _repel([r[0] for r in rows], gap, bb.y0 + gap * 0.4, bb.y1 - gap * 0.4)
    inv = ax.transAxes.inverted()
    sw_x = 1.0 + 16 * pt / bb.width
    for (ydata_px, x, y, text, color, mk, ours), ypx in zip(rows, placed):
        yfrac = inv.transform((bb.x1, ypx))[1]
        xpx = ax.transData.transform((x, y))[0]
        if abs(ypx - ydata_px) > 1.5 or (bb.x1 - xpx) > 4 * pt:
            ax.annotate("", xy=(x, y), xycoords="data", xytext=(sw_x - 7 * pt / bb.width, yfrac),
                        textcoords="axes fraction", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=mix(th.grid, th.ink2, 0.3), lw=0.6, shrinkA=0, shrinkB=4))
        ax.plot([sw_x], [yfrac], transform=ax.transAxes, marker=mk, color=color, markersize=6.6 if ours else 5.4,
                markeredgecolor=th.surface, markeredgewidth=0.8, clip_on=False, linestyle="None", zorder=9)
        ax.text(sw_x + 9 * pt / bb.width, yfrac, text, transform=ax.transAxes, ha="left", va="center",
                color=th.ink if ours else th.ink2, fontsize=fs, fontweight=600 if ours else 400, clip_on=False)


# --------------------------------------------------------------------------- charts


def pareto(points: Iterable[tuple[float, float]], lower_is_better: bool) -> list[tuple[float, float]]:
    """A provider's efficient files: no smaller file of theirs scores better."""
    best = math.inf if lower_is_better else -math.inf
    out = []
    # Best file first at equal sizes, so a same-size worse file stays an open mark, not a vertical step.
    for x, y in sorted(points, key=lambda p: (p[0], p[1] if lower_is_better else -p[1])):
        if (y < best) if lower_is_better else (y > best):
            out.append((x, y))
            best = y
    return out


def decimal_tick(v: float, _pos=None) -> str:
    if v <= 0:
        return "0"
    if v >= 1:
        return f"{v:g}"
    return f"{v:.{max(0, -int(math.floor(math.log10(v))))}f}"


def ladder_chart(th: Theme, rows: Sequence[tuple[str, str, float, float]], *, house: str, metric: str,
                 title_text: str, y_title: str, x_title: str, source: str | Sequence[str], tag: str | None = None,
                 log_y: bool | None = None, ref_line: tuple[float, str] | None = None,
                 label_quants: Sequence[str] = ("Q4_K_M", "Q8_0"), pareto_lines: bool | None = None,
                 house_label: str | None = None, size=(11.0, 6.2)):
    """Accuracy against size with rival quantizers.

    rows: (provider, quant, size, value). metric: 'kl' (lower is better) or anything else (higher is better).
    With ``pareto_lines`` (default ``PARETO_LINES``) each line joins the provider's Pareto-best files and
    the rest stay as open marks; otherwise each line joins every file by size. Every file is plotted.
    """
    lower = metric == "kl"
    join_pareto = PARETO_LINES if pareto_lines is None else pareto_lines
    rows = [r for r in rows if r[2] is not None and r[3] is not None and math.isfinite(r[2]) and math.isfinite(r[3])]
    if lower:
        rows = [r for r in rows if r[3] > 0]
    if not rows:
        raise ValueError("ladder_chart: no plottable rows")
    n_foot = 1 if isinstance(source, str) else len(source)
    fig, ax = figure(th, size=size, footer_lines=n_foot)
    provs: dict[str, list] = {}
    for p, q, s, v in rows:
        provs.setdefault(p, []).append((float(s), float(v), q))
    # House rows may carry a suffix ("Xylolabs GSQ-RCO"); exact name first, then the prefixed one.
    # Uncensored repos under Xylolabs/ name their own rows "hletrd": fall back to any provider in the "ours" role.
    house_key = (next((p for p in provs if p.lower() == house.lower()), None)
                 or next((p for p in provs if p.lower().startswith(house.lower() + " ")), None)
                 or next((p for p in provs if quant_role(p) == "ours"), None))
    rank = {r: i for i, r in enumerate(QUANT_ROLES)}
    rivals = sorted((p for p in provs if p != house_key), key=lambda p: (rank.get(quant_role(p), 99), p.lower()))
    order = ([house_key] if house_key else []) + rivals
    ends = []
    for p in reversed(order):  # rivals first, ours on top
        pts = provs[p]
        ours = p == house_key
        col = th.ours if ours else th.quant_color(p)
        role = "ours" if ours else quant_role(p)
        mk = "<" if "i1" in p.lower() else _QUANT_MARKERS.get(role, "h")
        xy = sorted({(s, v) for s, v, _ in pts})
        line = pareto(xy, lower) if join_pareto else xy
        lset = set(line)
        rest = [pt for pt in xy if pt not in lset]
        lw, ms, z = (OURS_LW, OURS_MS, 6) if ours else (RIVAL_LW, RIVAL_MS, 3)
        if len(line) > 1:
            ax.plot(*zip(*line), color=col, lw=lw, solid_joinstyle="round", solid_capstyle="round", zorder=z)
        ax.plot(*zip(*line), linestyle="None", marker=mk, markersize=ms, color=col,
                markeredgecolor=th.surface, markeredgewidth=1.6 if ours else 0.9, zorder=z + 0.5)
        if rest:
            ax.plot(*zip(*rest), linestyle="None", marker=mk, markersize=ms * 0.75, markerfacecolor=th.surface,
                    markeredgecolor=col, markeredgewidth=0.9, zorder=z - 0.5)
        name = (house_label or p) if ours else p
        ends.append((line[-1][0], line[-1][1], name, col, mk, ours, pts))

    # Past MAX_LABELLED rivals the labels stop being readable: keep the named roles and the best-ending
    # others, draw the rest unlabelled (they are all "other" grey) and say so in the footer.
    rival_ends = [e for e in ends if not e[5]]
    unlabelled: set[str] = set()
    if len(rival_ends) > MAX_LABELLED:
        named = [e for e in rival_ends if quant_role(e[2]) != "other"]
        others = sorted((e for e in rival_ends if quant_role(e[2]) == "other"), key=lambda e: e[1] if lower else -e[1])
        keep = {e[2] for e in named} | {e[2] for e in others[:max(0, MAX_LABELLED - len(named))]}
        unlabelled = {e[2] for e in rival_ends if e[2] not in keep}
        lines = [source] if isinstance(source, str) else list(source)
        source = lines[:-1] + [f"{lines[-1]} {len(unlabelled)} more quantizers are drawn in grey without labels."]
    ends = [e for e in ends if e[2] not in unlabelled]

    xs = [s for p in provs.values() for s, _, _ in p]
    ys = [v for p in provs.values() for _, v, _ in p]
    if ref_line is not None:
        ys.append(ref_line[0])
    x0, x1 = min(xs), max(xs)
    pad = (x1 - x0) * 0.04 if x1 > x0 else max(0.25, x0 * 0.1)
    ax.set_xlim(max(0.0, x0 - pad * 2.5), x1 + pad)
    lo, hi = min(ys), max(ys)
    if log_y is None:
        log_y = lower and lo > 0 and hi / lo >= 3.5
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(lo / 1.45, hi * 1.45)
        ticks = [b * 10 ** e for e in range(-7, 4) for b in (1, 2, 5) if lo / 1.45 <= b * 10 ** e <= hi * 1.45]
        if len(ticks) < 2:
            ticks = [lo, hi]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
        ax.yaxis.set_minor_locator(LogLocator(subs=(2, 3, 4, 5, 6, 7, 8, 9)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        span = (hi - lo) if hi > lo else max(abs(hi) * 0.05, 0.5)
        ax.set_ylim(lo - span * 0.07 if not lower else max(0.0, lo - span * 0.07), hi + span * 0.07)
        ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        if lower:
            ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
        elif metric == "top1":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.xaxis.set_major_locator(MaxNLocator(8, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if ref_line is not None:
        ax.axhline(ref_line[0], color=th.ink2, lw=1.0, linestyle=(0, (5, 3)), zorder=2)
        ax.annotate(ref_line[1], (1.0, ref_line[0]), xycoords=("axes fraction", "data"), xytext=(-6, 4),
                    textcoords="offset points", ha="right", va="bottom", color=th.ink2, fontsize=SMALL_SIZE + 0.4)

    finish(th, fig, ax, title_text=title_text, tag=tag, x_title=x_title, y_title=y_title, source=source)

    placer = _Placer(fig, ax, th.surface)
    fs = SMALL_SIZE + 0.5
    if lower:
        cands = [(-6, -7, "right", "top"), (7, -7, "left", "top"), (-4, -14, "right", "top"), (10, -14, "left", "top"),
                 (9, 0, "left", "center"), (0, -12, "center", "top"), (-9, 0, "right", "center"),
                 (0, 9, "center", "bottom"), (-12, -20, "right", "top"), (14, -20, "left", "top"),
                 (-16, -28, "right", "top")]
    else:
        cands = [(-6, 7, "right", "bottom"), (7, 7, "left", "bottom"), (-4, 14, "right", "bottom"),
                 (10, 14, "left", "bottom"), (-9, 0, "right", "center"), (0, 12, "center", "bottom"),
                 (9, 0, "left", "center"), (0, -9, "center", "top"), (-12, 20, "right", "bottom"),
                 (-6, -12, "right", "top"), (-16, 28, "right", "bottom"), (-10, -22, "right", "top")]
    want = {q.upper() for q in label_quants}
    unit = "GiB" if "GIB" in x_title.upper() else "GB"
    for _ex, _ey, _p, _col, _mk, ours, pts in ends:
        if not ours or not POINT_LABELS:
            continue
        sel = pts if len(pts) <= 4 else [(s, v, q) for s, v, q in pts if q.upper().removeprefix("UD-") in want]
        for s, v, q in sorted({min(pts), *sel}):
            placer.place(s, v, f"{q}  {s:.1f} {unit}", cands, force=True, color=th.ink, fontsize=fs, fontweight=500,
                         zorder=10)

    xlo, xhi = ax.get_xlim()
    margin, inline = [], []
    for ex, ey, p, col, mk, ours, _pts in ends:
        (margin if ours or (ex - xlo) / (xhi - xlo) >= 0.86 else inline).append((ex, ey, p, col, mk, ours))
    icands = [(7, 0, "left", "center"), (0, 8, "center", "bottom"), (0, -8, "center", "top"),
              (-7, 0, "right", "center"), (7, 7, "left", "bottom"), (7, -7, "left", "top"),
              (-7, 7, "right", "bottom"), (-7, -7, "right", "top"), (12, 12, "left", "bottom"),
              (12, -12, "left", "top"), (-12, 12, "right", "bottom"), (-12, -12, "right", "top")]
    for ex, ey, p, col, mk, ours in inline:
        if not placer.place(ex, ey, p, icands, force=True, color=th.ink2, fontsize=fs):
            margin.append((ex, ey, p, col, mk, ours))
    _right_labels(th, fig, ax, margin)
    return fig, ax


def render_ladder_png(out_path: Path | str, rows: Sequence[tuple[str, str, float, float]], *, metric: str,
                      dark: bool, house: str, title_text: str, y_title: str, x_title: str,
                      source: str | Sequence[str], tag: str | None = None, **kw) -> Path:
    """One-call ladder chart PNG for the card pipelines (see ``ladder_chart`` for keywords)."""
    th = setup(dark)
    fig, _ = ladder_chart(th, rows, house=house, metric=metric, title_text=title_text, y_title=y_title,
                          x_title=x_title, source=source, tag=tag, **kw)
    return save(fig, out_path)


def bar_chart(th: Theme, groups: Sequence[str], series: Sequence[tuple[str, str, int]],
              values: dict[tuple[str, str], float], *, title_text: str, x_title: str, source: str | Sequence[str],
              tag: str | None = None, log_x: bool = False, value_fmt: Callable[[float], str] | None = None,
              size=(11.0, 8.6)):
    """Grouped horizontal bars, one hue per hardware vendor and a tint for its second configuration.

    series: (label, hardware target, variant). values[(group, label)] = value.
    """
    n_foot = 1 if isinstance(source, str) else len(source)
    fig, ax = figure(th, size=size, right=0.955, left=0.16, key_row=True, footer_lines=n_foot)
    style_axes(th, ax, grid_axes="x")
    ax.tick_params(axis="y", which="both", left=False, right=False)
    fmt = value_fmt or (lambda v: f"{v:.0f}" if v >= 100 else f"{v:.1f}")
    bar_h, gap_bar, gap_group = 1.0, 0.32, 1.6
    yticks, ylabels = [], []
    vmax = max(values.values())
    vmin = min(v for v in values.values() if v > 0)
    y = 0.0
    for g in groups:
        present = [(lbl, tgt, var) for lbl, tgt, var in series if (g, lbl) in values]
        if not present:
            continue
        start = y
        for lbl, tgt, var in present:
            v = values[(g, lbl)]
            left0 = vmin / 2 if log_x else 0.0
            ax.barh(-(y + bar_h / 2), v - left0, height=bar_h, left=left0, color=th.hw_color(tgt, var),
                    edgecolor="none", zorder=3)
            ax.text(v * (1.04 if log_x else 1) + (0 if log_x else vmax * 0.008), -(y + bar_h / 2), fmt(v),
                    va="center", ha="left", fontsize=SMALL_SIZE - 0.6, color=th.ink2, zorder=4)
            y += bar_h + gap_bar
        y -= gap_bar
        yticks.append(-(start + y) / 2)
        ylabels.append(g)
        y += gap_group
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, color=th.ink, fontsize=TICK_SIZE + 0.3, fontweight=500)
    ax.set_ylim(-(y - gap_group + 0.4), 0.4)
    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(vmin / 2, vmax * 1.6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    else:
        ax.set_xlim(0, vmax * 1.08)
        ax.xaxis.set_major_locator(MaxNLocator(7, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    key = [Line2D([], [], marker="s", linestyle="None", markersize=9, markerfacecolor=th.hw_color(t, v),
                  markeredgecolor="none", label=lbl) for lbl, t, v in series]
    finish(th, fig, ax, title_text=title_text, tag=tag, x_title=x_title, source=source, key=key)
    return fig, ax


def trend_chart(th: Theme, dates: Sequence[str], values: Sequence[float], hollow: Sequence[bool], *,
                title_text: str, source: str | Sequence[str], value_fmt: Callable[[float], str],
                tick_fmt: Callable[[float], str], date_fmt: Callable[[str], str], tag: str | None = None,
                size=(11.0, 4.6)):
    """One series over time. y starts at zero, last point labelled, open marks = repeated day."""
    base = _date.fromisoformat(dates[0])
    days = [(_date.fromisoformat(s) - base).days for s in dates]
    fig, ax = figure(th, size=size, right=0.955, left=0.075)
    col = th.ours
    ax.plot(days, values, color=col, lw=OURS_LW * 0.75, solid_joinstyle="round", solid_capstyle="round", zorder=4)
    for i, (x, v, h) in enumerate(zip(days, values, hollow)):
        last = i == len(values) - 1
        if h or last:
            ax.plot([x], [v], marker="o", markersize=OURS_MS * (1.1 if last else 0.9),
                    markerfacecolor=th.surface if h else col, markeredgecolor=col, markeredgewidth=1.5, zorder=5,
                    linestyle="None")
    vmax = max(values)
    mag = 10 ** math.floor(math.log10(vmax / 4))
    stepv = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= vmax / 4)
    ticks = [i * stepv for i in range(int(math.ceil(vmax / stepv)) + 1)]
    ax.set_ylim(0, ticks[-1])
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: tick_fmt(v)))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    span = max(1, days[-1])
    step = max(1, math.ceil(span / 4))
    xt = list(range(0, span + 1, step))
    if span - xt[-1] < step * 0.6:
        xt[-1] = span
    elif xt[-1] != span:
        xt.append(span)
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _p: date_fmt(_date.fromordinal(base.toordinal() + int(round(v))).isoformat())))
    ax.xaxis.set_minor_locator(FixedLocator(range(0, span + 1)))
    ax.set_xlim(-0.25, span + 0.25)
    if POINT_LABELS:
        ax.annotate(f"{value_fmt(values[-1])} on {date_fmt(dates[-1])}", (days[-1], values[-1]), xytext=(-10, 11),
                    textcoords="offset points", ha="right", va="bottom", color=th.ink, fontsize=SMALL_SIZE + 1.4,
                    fontweight=500, zorder=6)
    finish(th, fig, ax, title_text=title_text, tag=tag, source=source)
    return fig, ax
