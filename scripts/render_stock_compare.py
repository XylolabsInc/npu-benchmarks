#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Render the vendor-stack vs open-stack charts from data/stock-vs-ours.csv.

One chart per accelerator (grouped bars: the vendor stack in grey, ours in the vendor hue, ours /
vendor at the right of each pair) and one summary of every charted ratio. Rows with ``chart=yes``
are drawn from ``chart_stock`` and ``chart_ours``; where a cell holds a range of rounds, those
columns pair our lowest round with the vendor's highest. render_charts.py calls ``render_all``
after its own charts.

    python3 scripts/render_stock_compare.py [--out DIR]
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import chartstyle as cs
import render_charts as rc
from matplotlib import patheffects
from matplotlib.ticker import AutoMinorLocator

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "stock-vs-ours.csv"

# npu column -> (file slug, chartstyle hardware role, vendor-side key, our-side key, footer note)
NPUS = {
    "DEEPX DX-M1": ("dx-m1", "deepx", "DEEPX stack: DX-COM 2.5.1 graphs on DX-RT 3.5",
                    "Open stack: dxcc graphs and/or dx-open-runtime + dx-open-driver",
                    "DX-M1 PCIe 3.0 x4, FW 2.7.6, Ryzen 5 9600X host. 1-stream rows: vendor side is the DX-RT Python binding on "
                    "driver 2.7.0, outputs bit-exact. 3-core rows: DX-RT 3.5.1 dxrun (vision: DEEPX's Q-Lite DXNNs; openpilot: the same DXNN), both sides on dxm1-open 3.2.2, cool-gated."),
    "QCS6490 DragonWing": ("qcs6490", "qualcomm", "Qualcomm AI Hub prebuilt w8a16 (QAIRT 2.50.0 context)",
                           "Xylolabs whisper-large-v3-turbo-QC W8A16",
                           "One QCS6490 DragonWing board, ONNX Runtime 1.32.0 + onnxruntime-qnn 2.9.0 (QNN 2.53.0), burst, both sides; "
                           "one fixed 30 s log-mel window, encoder only, 3 alternating rounds. Cross-attention K/V cosine vs FP32: "
                           "AI Hub 0.908, ours 0.964."),
    "Tenstorrent Blackhole": ("blackhole", "tenstorrent", "tensix-runner with TT-NN ops only (no --kernels)",
                              "tensix-runner with tensix-kernels (--kernels)",
                              "TT-QuietBox 2 (Blackhole p300c), TT-NN 0.83.0, traced decode, tg128 at depth 0, batch 1, MTP off. "
                              "Both sides are our runner: this isolates our kernels, not a vendor-stack comparison."),
}
PANELS = {"fps": ("Vision and openpilot", "Frames per second (higher is better)"),
          "tok": ("LLM decode", "Decode tokens per second (higher is better)"),
          "lat": ("Latency", "Latency, ms (lower is better)")}


def load() -> list[dict[str, str]]:
    with CSV.open(newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["chart"] == "yes"]


def ratio(r: dict[str, str]) -> float:
    s, o = float(r["chart_stock"]), float(r["chart_ours"])
    return o / s if r["higher_is_better"] == "yes" else s / o


def fmt(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else f"{v:,.1f}" if v >= 10 else f"{v:.2f}"


def panel(th: cs.Theme, ax, rows: list[dict[str, str]], hue: str, x_title: str) -> None:
    vals = [float(r[k]) for r in rows for k in ("chart_stock", "chart_ours")]
    lo, hi = min(vals), max(vals)
    log = hi / lo > 25
    base = 10 ** math.floor(math.log10(lo)) if log else 0.0
    halo = [patheffects.withStroke(linewidth=2.6, foreground=th.surface)]
    groups = [(r["label"], [(float(r["chart_stock"]), th.other, fmt(float(r["chart_stock"]))),
                            (float(r["chart_ours"]), hue, fmt(float(r["chart_ours"])))]) for r in rows]
    rc.hbars(th, ax, groups, group_gap=0.9, base=base)
    y = 0.0
    for r in rows:
        k = ratio(r)
        ax.annotate(f"{k:.2f}x", (1.0, -(y + 1.14)), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=rc.GROUP_SIZE, fontweight=600,
                    color=th.ink if k >= 1.0 else th.ink2, annotation_clip=False, path_effects=halo)
        y += 2.0 + 0.28 + 0.9
    if log:
        top = 10 ** math.ceil(math.log10(hi * 1.9))
        rc.log_axis(ax, base, top, [10 ** e for e in range(round(math.log10(base)), round(math.log10(top)) + 1)],
                    lambda v: f"{v:,.0f}")
    else:
        ax.set_xlim(0, hi * 1.22)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    rc.axis_titles(th, ax, x=x_title + (", log scale" if log else ""))


def render_npu(rows: list[dict[str, str]], npu: str, dark: bool, fig_no: int) -> None:
    slug, target, stock_key, ours_key, note = NPUS[npu]
    mine = [r for r in rows if r["npu"] == npu]
    if not mine:
        return
    th = cs.setup(dark)
    hue = th.hw_color(target, 0)
    keys = [k for k in PANELS if any(r["panel"] == k for r in mine)]
    by = [[r for r in mine if r["panel"] == k] for k in keys]
    height = max(4.8, 2.6 + 0.62 * max(len(b) for b in by))
    fig, axes = rc.new_figure(th, (8.4 * len(keys) + 1.6, height), len(keys))
    for ax, b, k in zip(axes, by, keys):
        panel(th, ax, b, hue, PANELS[k][1])
    rc.compose(th, fig, axes, fig_no=fig_no, title=f"{npu}: vendor stack vs our stack on the same card",
               panel_titles=[PANELS[k][0] for k in keys] if len(keys) > 1 else None,
               key=[rc.swatch(th.other, stock_key), rc.swatch(hue, ours_key)],
               source=[note, "Source: data/stock-vs-ours.csv. Right column: our speed over the vendor's (below 1.00x, ours is slower)."]
               + (["DX-M1 LLM and vision-language rows include host CPU work (embeddings, attention, KV cache, sampling). openpilot rows time the model graph alone."] if npu == "DEEPX DX-M1" else []), gap_pt=70.0)
    rc.save(fig, f"stock-vs-ours-{slug}", dark)


def render_openpilot(rows: list[dict[str, str]], dark: bool, fig_no: int) -> None:
    """openpilot rows only (DX-M1 today), for the dx-openpilot README."""
    mine = [r for r in rows if r["label"].startswith("openpilot") and r["npu"] == "DEEPX DX-M1"]
    if not mine:
        return
    th = cs.setup(dark)
    hue = th.hw_color("deepx", 0)
    fig, axes = rc.new_figure(th, (10.0, max(4.2, 2.8 + 0.62 * len(mine))), 1)
    panel(th, axes[0], mine, hue, PANELS["fps"][1])
    rc.compose(th, fig, axes, fig_no=fig_no, title="openpilot on DEEPX DX-M1: DX-RT vs xylo-npu-runtime, same DXNN",
               key=[rc.swatch(th.other, "DEEPX DX-RT"),
                    rc.swatch(hue, "xylo-npu-runtime")],
               source=["1 stream: DX-RT 3.5.0 Python on DEEPX driver 2.7.0, ours C++ on dxm1-open 3.0.0, one request in flight, bit-exact.",
                       "3 cores: DX-RT 3.5.1 dxrun and our async runner, both on dxm1-open 3.2.2, inputs already in NPU layout.",
                       "FPS is the model graph alone; camera warp and output decoding run on the host and are not included.",
                       "DX-M1 PCIe 3.0 x4, FW 2.7.6, Ryzen 5 9600X host. Source: data/stock-vs-ours.csv."])
    rc.save(fig, "stock-vs-ours-openpilot", dark)


def render_summary(rows: list[dict[str, str]], dark: bool, fig_no: int) -> None:
    th = cs.setup(dark)
    order = list(NPUS)
    picked = sorted(rows, key=lambda r: (order.index(r["npu"]), -ratio(r)))
    groups = [(r["label"], [(ratio(r), th.hw_color(NPUS[r["npu"]][1], 0), f"{ratio(r):.2f}x")]) for r in picked]
    fig, (ax,) = rc.new_figure(th, (11.0, 2.2 + 0.3 * len(groups)), 1)
    rc.hbars(th, ax, groups, group_gap=0.3)
    rc.ref_line(th, ax, 1.0)
    ax.set_xlim(0, max(1.5, max(ratio(r) for r in picked) * 1.12))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    rc.axis_titles(th, ax, x="Ours / vendor stack on the same card (higher is better; 1.00 = parity)")
    key = [rc.swatch(th.hw_color(NPUS[n][1], 0), n + (" (TT-NN ops vs our kernels)" if n.startswith("Tenstorrent") else ""))
           for n in order if any(r["npu"] == n for r in picked)]
    key.append(rc.ref_key(th, "Vendor stack (1.00x)"))
    rc.compose(th, fig, [ax], fig_no=fig_no, title="Our stacks vs the vendor stacks, same model on the same card",
               key=key, source=["Blackhole rows compare TT-NN ops with our kernels inside our own runner. Conditions, "
                                "versions and the rows left out of the charts are in data/stock-vs-ours.csv.",
                                "DX-M1 LLM and vision-language rows include host CPU work (embeddings, attention, KV cache, sampling)."])
    rc.save(fig, "stock-vs-ours-summary", dark)


def render_all() -> None:
    rows = load()
    for dark in (False, True):
        for i, npu in enumerate(NPUS):
            render_npu(rows, npu, dark, 9 + i)
        render_summary(rows, dark, 9 + len(NPUS))
        render_openpilot(rows, dark, 10 + len(NPUS))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=rc.OUT, help="output directory (default assets/charts)")
    rc.OUT = ap.parse_args().out.resolve()
    rc.OUT.mkdir(parents=True, exist_ok=True)
    render_all()
    for p in sorted(rc.OUT.glob("stock-vs-ours-*.png")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
