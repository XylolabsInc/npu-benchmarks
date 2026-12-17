#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Render reproducible light and dark benchmark charts directly from data/*.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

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


def theme(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg": "#0D1117",
            "panel": "#161B22",
            "fg": "#E6EDF3",
            "muted": "#8B949E",
            "grid": "#262C36",
            "spine": "#30363D",
            "h200": "#76B900",
            "bh4": "#0D9573",
            "bh2": "#31B180",
            "bh1": "#41B9B9",
            "bh_base": "#6E7681",
            "m5": "#58A6FF",
            "m4": "#A371F7",
            "gb10": "#D29922",
            "b390": "#F778BA",
            "dxm1": "#FF7B72",
            "qcs": "#FFA657",
            "snap": "#79C0FF",
            "mla100": "#818CF8",
            "vendor": "#6E7681",
        }
    return {
        "bg": "#FFFFFF",
        "panel": "#F6F8FA",
        "fg": "#1F2328",
        "muted": "#59636E",
        "grid": "#D8DEE4",
        "spine": "#D0D7DE",
        "h200": "#5A9200",
        "bh4": "#0D9573",
        "bh2": "#259D6E",
        "bh1": "#2C9AA0",
        "bh_base": "#8C959F",
        "m5": "#0969DA",
        "m4": "#8250DF",
        "gb10": "#BF8700",
        "b390": "#BF3989",
        "dxm1": "#CF222E",
        "qcs": "#BC4C00",
        "snap": "#218BFF",
        "mla100": "#4338CA",
        "vendor": "#8C959F",
    }


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def style_axes(ax: plt.Axes, t: dict[str, str], grid_axis: str = "x") -> None:
    ax.set_facecolor(t["panel"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["spine"])
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=t["fg"], labelsize=8.8)
    ax.xaxis.label.set_color(t["fg"])
    ax.yaxis.label.set_color(t["fg"])
    ax.title.set_color(t["fg"])
    ax.grid(axis=grid_axis, color=t["grid"], linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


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


def render_chart_1_cross_hardware(
    ch: list[dict[str, str]],
    tt: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 8.2), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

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
        ("NVIDIA H200 (GGUF Q4)", t["h200"], lambda m: get_best_ch(ch, m, "NVIDIA H200 (1 GPU)")),
        ("Apple M5 Max (MLX 4-bit)", t["m5"], lambda m: get_best_ch(ch, m, "Apple M5 Max", "MLX 4-bit")),
        (
            "Blackhole 4c TP4 (--kernels)",
            t["bh4"],
            lambda m: get_best_ch(ch, m, "Blackhole p300c (4 chips TP4, --kernels)"),
        ),
        (
            "Blackhole 1c (--kernels / base)",
            t["bh1"],
            lambda m: get_best_ch(ch, m, "Blackhole p300c (1 chip, --kernels)")
            or get_best_ch(ch, m, "Blackhole p300c (1 chip)"),
        ),
        ("DGX Spark GB10", t["gb10"], lambda m: get_best_ch(ch, m, "NVIDIA GB10")),
        ("Apple M4 (GGUF Q4)", t["m4"], lambda m: get_best_ch(ch, m, "Apple M4")),
        ("Mobilint MLA100 (fw 1.2.8)", t["mla100"], lambda m: get_best_ch(ch, m, "Mobilint MLA100 (ARIES, fw 1.2.8)")),
    ]

    style_axes(ax1, t, "x")
    y_pos = np.arange(len(models_a))
    for i, m in enumerate(models_a):
        pts = [(lbl, col, fn(m)) for lbl, col, fn in series_a if fn(m) is not None]
        n = len(pts)
        h = 0.80 / max(n, 1)
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (lbl, col, val), off in zip(pts, offsets):
            ax1.barh(i + off, val, height=h * 0.88, color=col, edgecolor="none", zorder=3)
            ax1.text(
                val + 3.5,
                i + off,
                f"{val:.1f}",
                va="center",
                ha="left",
                fontsize=7.3,
                color=t["fg"],
                fontweight="normal",
            )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 380)
    ax1.set_xlabel("Decode throughput (tokens/s, batch 1, tg128 @ d0)")
    ax1.set_title("A. 7B–35B Models: Same-Model Hardware Comparison", fontsize=11, fontweight="bold", pad=10)
    handles_a = [plt.Rectangle((0, 0), 1, 1, color=col, label=lbl) for lbl, col, _ in series_a]
    ax1.legend(
        handles=handles_a,
        loc="upper right",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.9,
        labelcolor=t["fg"],
    )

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
                ("NVIDIA H200 (GGUF Q4)", t["h200"], get_best_ch(ch, "Qwen3-4B", "NVIDIA H200 (1 GPU)")),
                ("Apple M5 Max (MLX 4-bit)", t["m5"], get_best_ch(ch, "Qwen3-4B", "Apple M5 Max", "MLX 4-bit")),
                ("Blackhole 1c", t["bh1"], get_best_ch(ch, "Qwen3-4B", "Blackhole p300c (1 chip)")),
                ("Apple M4 (GGUF Q4)", t["m4"], get_best_ch(ch, "Qwen3-4B", "Apple M4")),
                ("Mobilint MLA100 (fw 1.2.8)", t["mla100"], get_best_ch(ch, "Qwen3-4B", "Mobilint MLA100 (ARIES, fw 1.2.8)")),
                ("Snapdragon 8 Elite Gen 5", t["snap"], get_best_ch(ch, "Qwen3-4B", "Snapdragon 8 Elite Gen 5 (SM8850)")),
                ("DEEPX DX-M1 (open runtime)", t["dxm1"], dx_q3_4b),
            ],
        ),
        (
            "Gemma-4-E2B",
            [
                ("NVIDIA H200 (GGUF Q4)", t["h200"], get_best_ch(ch, "Gemma-4-E2B", "NVIDIA H200 (1 GPU)")),
                ("Apple M5 Max (MLX 4-bit)", t["m5"], get_best_ch(ch, "Gemma-4-E2B", "Apple M5 Max", "MLX 4-bit")),
                ("Blackhole 1c (--kernels)", t["bh1"], get_best_ch(ch, "Gemma-4-E2B", "Blackhole p300c (1 chip, --kernels)")),
                ("Apple iPad M5 (GGUF Q4)", t["b390"], get_best_ch(ch, "Gemma-4-E2B", "Apple iPad M5")),
                ("Mobilint MLA100 (fw 1.2.8)", t["mla100"], get_best_ch(ch, "Gemma-4-E2B", "Mobilint MLA100 (ARIES, aries-open)")),
                ("DEEPX DX-M1 (open runtime)", t["dxm1"], dx_gemma4_e2b),
            ],
        ),
        (
            "Qwen3.5-2B",
            [
                ("NVIDIA H200 (GGUF Q4)", t["h200"], get_best_ch(ch, "Qwen3.5-2B", "NVIDIA H200 (1 GPU)")),
                ("Apple M5 Max (MLX 4-bit)", t["m5"], get_best_ch(ch, "Qwen3.5-2B", "Apple M5 Max", "MLX 4-bit")),
                ("Apple M4 (GGUF Q4)", t["m4"], get_best_ch(ch, "Qwen3.5-2B", "Apple M4")),
                ("Blackhole 1c", t["bh1"], get_best_ch(ch, "Qwen3.5-2B", "Blackhole p300c (1 chip)")),
                ("DEEPX DX-M1 (open runtime)", t["dxm1"], dx_q35_2b),
                ("QCS6490 DragonWing (Kryo CPU)", t["qcs"], qcs_q35_2b_cpu),
            ],
        ),
        (
            "Qwen3-0.6B",
            [
                ("Blackhole 1c (--kernels)", t["bh1"], bh_q3_06b),
                ("Mobilint MLA100 (fw 1.2.8)", t["mla100"], get_best_ch(ch, "Qwen3-0.6B", "Mobilint MLA100 (ARIES, fw 1.2.8)")),
                ("DEEPX DX-M1 (open runtime)", t["dxm1"], dx_q3_06b),
            ],
        ),
        (
            "LFM3-1.7B",
            [
                ("DEEPX DX-M1 (open runtime)", t["dxm1"], dx_lfm3),
                ("DEEPX DX-M1 (Vendor DX-RT 3.5.1)", t["vendor"], dx_lfm3_vendor),
            ],
        ),
        (
            "Kanana-2-o-1.3B",
            [
                ("QCS6490 DragonWing (Kryo CPU)", t["qcs"], qcs_kanana_cpu),
                ("DEEPX DX-M1 (open runtime)", t["dxm1"], dx_kanana),
                ("QCS6490 DragonWing (HTP v68 NPU)", t["gb10"], qcs_kanana_htp),
            ],
        ),
    ]

    style_axes(ax2, t, "x")
    y_pos_b = np.arange(len(panel_b_groups))
    for i, (m, pts) in enumerate(panel_b_groups):
        pts = [(l, c, v) for l, c, v in pts if v is not None]
        n = len(pts)
        h = 0.74 / max(n, 1)
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (lbl, col, val), off in zip(pts, offsets):
            ax2.barh(i + off, val, height=h * 0.86, color=col, edgecolor="none", zorder=3)
            ax2.text(
                val * 1.07,
                i + off,
                f"{val:.1f}",
                va="center",
                ha="left",
                fontsize=7.6,
                color=t["fg"],
                fontweight="normal",
            )
    ax2.set_xscale("log")
    ax2.set_xlim(4, 1150)
    ax2.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax2.set_xticks([5, 10, 20, 50, 100, 200, 500])
    ax2.set_yticks(y_pos_b)
    ax2.set_yticklabels([g[0] for g in panel_b_groups], fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Decode throughput (tokens/s, log scale, batch 1)")
    ax2.set_title("B. 0.6B–4B & Edge Models (Datacenter to Edge NPU)", fontsize=11, fontweight="bold", pad=10)

    legend_b_items = [
        ("NVIDIA H200", t["h200"]),
        ("Apple M5 Max (MLX)", t["m5"]),
        ("Blackhole 1c", t["bh1"]),
        ("Apple M4", t["m4"]),
        ("Apple iPad M5", t["b390"]),
        ("Mobilint MLA100 (fw 1.2.8)", t["mla100"]),
        ("Snapdragon 8 Elite Gen 5", t["snap"]),
        ("DEEPX DX-M1 (open runtime)", t["dxm1"]),
        ("DEEPX DX-M1 (Vendor DX-RT)", t["vendor"]),
        ("QCS6490 DragonWing (Kryo CPU)", t["qcs"]),
        ("QCS6490 DragonWing (HTP v68)", t["gb10"]),
    ]
    handles_b = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in legend_b_items]
    ax2.legend(
        handles=handles_b,
        loc="lower right",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.3,
        labelcolor=t["fg"],
        ncol=1,
    )

    fig.suptitle(
        "Same-Model LLM Decode Throughput Across Hardware (Batch 1, Plain Decode, MTP Off)",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        "Source: Xylolabs npu-benchmarks (data/cross-hardware-llm.csv, tenstorrent-blackhole-llm.csv, mobilint-mla100-official.csv, deepx-dx-m1-open-runtime.csv, qualcomm-qcs6490.csv).",
        ha="center",
        fontsize=8.2,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.032, 1, 0.945])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"cross-hardware-same-model-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_2_bandwidth_efficiency(
    ch: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 7.9), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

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
        ("Apple M5 Max", "Nanbeige4.3-33B (MLX 4-bit)", get_best_ch(ch, "Nanbeige4.3-33B", "Apple M5 Max", "MLX 4-bit"), ACTIVE_GB[("Nanbeige4.3-33B", "MLX 4-bit")], t["m5"]),
        ("Apple M4", "Llama-3.1-8B (GGUF Q4)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Apple M4", "GGUF Q4_K_M"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "GGUF Q4_K_M")], t["m4"]),
        ("DGX Spark GB10", "Qwen3.8-27B (FP8 / GGUF)", get_best_ch(ch, "Qwen3.8-27B", "NVIDIA GB10", "FP8"), ACTIVE_GB[("Qwen3.8-27B", "FP8")], t["gb10"]),
        ("Apple iPad M5", "Llama-3.1-8B (GGUF Q4)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Apple iPad M5", "GGUF Q4_K_M"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "GGUF Q4_K_M")], t["b390"]),
        ("Apple iPad M4", "Llama-3.1-8B (GGUF Q4)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Apple iPad M4", "GGUF Q4_K_M"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "GGUF Q4_K_M")], t["m4"]),
        ("Blackhole 1c", "Qwen3-8B (bfp4-packed, --kernels)", get_best_ch(ch, "Qwen3-8B", "Blackhole p300c (1 chip, --kernels)"), ACTIVE_GB[("Qwen3-8B", "bfp4-packed")], t["bh1"]),
        ("DGX Spark GB10 x2", "Qwen3.8-27B (FP8 TP2)", get_best_ch(ch, "Qwen3.8-27B", "NVIDIA GB10 x2 (TP2)", "FP8"), ACTIVE_GB[("Qwen3.8-27B", "FP8")], t["gb10"]),
        ("DEEPX DX-M1", "LFM3-1.7B (dxcc + 3.2.2)", dx_lfm3, ACTIVE_GB[("LiquidAI/LFM3-1.7B", "INT8 DXNN")], t["dxm1"]),
        ("QCS6490 DragonWing (Kryo)", "Kanana-2-o-1.3B (GGUF Q4)", qcs_kanana_cpu, ACTIVE_GB[("Kanana-2-o-1.3b", "GGUF Q4_K_M")], t["qcs"]),
        ("Snapdragon 8 Elite Gen 5", "Qwen3-4B (GGUF Q4)", get_best_ch(ch, "Qwen3-4B", "Snapdragon 8 Elite Gen 5 (SM8850)"), ACTIVE_GB[("Qwen3-4B", "GGUF Q4_0 / Q4_1 / Q6_K")], t["snap"]),
        ("Blackhole 2c TP2", "Gemma-4-12B (bfp4-packed, --kernels)", get_best_ch(ch, "Gemma-4-12B", "Blackhole p300c (2 chips TP2, --kernels)"), ACTIVE_GB[("Gemma-4-12B", "bfp4-packed")], t["bh2"]),
        ("Blackhole 4c TP4", "Llama-3.1-8B (bfp8-packed, --kernels)", get_best_ch(ch, "Llama-3.1-8B-Instruct", "Blackhole p300c (4 chips TP4, --kernels)"), ACTIVE_GB[("Llama-3.1-8B-Instruct", "bfp8-packed")], t["bh4"]),
        ("NVIDIA H200 (1 GPU)", "Gemma-4-31B (GGUF Q4, batch 1)", get_best_ch(ch, "Gemma-4-31B", "NVIDIA H200 (1 GPU)"), ACTIVE_GB[("Gemma-4-31B", "GGUF Q4_K_M")], t["h200"]),
        ("QCS6490 DragonWing (HTP v68)", "Kanana-2-o-1.3B (W4A16 NPU)", qcs_kanana_htp, ACTIVE_GB[("kakaocorp/kanana-2-o-1.3b", "W4A16+W8")], t["vendor"]),
    ]

    computed_a = []
    for hw, mlabel, tg, agb, col in peak_entries:
        assert tg is not None, f"Missing tg for {hw} {mlabel}"
        peak = PEAK_BW_GBS[hw]
        eff = tg * agb
        pct = 100.0 * eff / peak
        computed_a.append((hw, mlabel, eff, peak, pct, col))
    computed_a.sort(key=lambda x: -x[4])

    style_axes(ax1, t, "x")
    y_a = np.arange(len(computed_a))
    for i, (hw, mlabel, eff, peak, pct, col) in enumerate(computed_a):
        ax1.barh(i, pct, height=0.68, color=col, edgecolor="none", zorder=3)
        bw_str = f"{eff:.0f}/{peak:.0f}" if peak >= 100 else f"{eff:.1f}/{peak:.1f}"
        ax1.text(
            pct + 1.2,
            i,
            f"{pct:.1f}%  ({bw_str} GB/s · {mlabel})",
            va="center",
            ha="left",
            fontsize=7.4,
            color=t["fg"],
        )
    ax1.axvline(100.0, color=t["muted"], linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([x[0] for x in computed_a], fontweight="bold", fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 178)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.xaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
    ax1.set_xlabel("Effective weight bandwidth (% of theoretical DRAM peak)")
    ax1.set_title("A. Peak Decode Bandwidth Utilization by Platform", fontsize=11, fontweight="bold", pad=10)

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
            t["m5"],
            lambda m: (
                get_best_ch(ch, m, "Apple M5 Max", "MLX 4-bit"),
                ACTIVE_GB.get((m, "MLX 4-bit")),
                614.0,
            ),
        ),
        (
            "Apple M4 (120 GB/s)",
            t["m4"],
            lambda m: (
                get_best_ch(ch, m, "Apple M4", "GGUF Q4_K_M"),
                ACTIVE_GB.get((m, "GGUF Q4_K_M")),
                120.0,
            ),
        ),
        (
            "DGX Spark GB10 (273 GB/s)",
            t["gb10"],
            lambda m: (
                get_best_ch(ch, m, "NVIDIA GB10", "GGUF UD-Q4_K_M"),
                ACTIVE_GB.get((m, "GGUF UD-Q4_K_M")),
                273.0,
            ),
        ),
        (
            "Blackhole 1c --kernels (512 GB/s)",
            t["bh1"],
            lambda m: (
                get_best_ch(ch, m, "Blackhole p300c (1 chip, --kernels)"),
                ACTIVE_GB.get((m, "bfp4-packed")),
                512.0,
            ),
        ),
        (
            "Blackhole 4c TP4 (2,048 GB/s)",
            t["bh4"],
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
            t["h200"],
            lambda m: (
                get_best_ch(ch, m, "NVIDIA H200 (1 GPU)", "GGUF Q4_K_M"),
                ACTIVE_GB.get((m, "GGUF Q4_K_M")),
                4800.0,
            ),
        ),
    ]

    style_axes(ax2, t, "x")
    y_b = np.arange(len(dense_models))
    for i, (m, _) in enumerate(dense_models):
        pts = []
        for lbl, col, fn in bw_series:
            tg, agb, peak = fn(m)
            if tg is not None and agb is not None:
                pts.append((lbl, col, 100.0 * tg * agb / peak))
        n = len(pts)
        h = 0.76 / max(n, 1)
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (lbl, col, pct), off in zip(pts, offsets):
            ax2.barh(i + off, pct, height=h * 0.86, color=col, edgecolor="none", zorder=3)
            ax2.text(
                pct + 1.1,
                i + off,
                f"{pct:.1f}%",
                va="center",
                ha="left",
                fontsize=7.3,
                color=t["fg"],
            )
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([x[1] for x in dense_models], fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 96)
    ax2.xaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
    ax2.set_xlabel("Effective weight bandwidth (% of theoretical DRAM peak)")
    ax2.set_title("B. Same-Model Bandwidth Efficiency (Dense LLMs)", fontsize=11, fontweight="bold", pad=10)
    handles_b = [plt.Rectangle((0, 0), 1, 1, color=col, label=lbl) for lbl, col, _ in bw_series]
    ax2.legend(
        handles=handles_b,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.125),
        ncol=2,
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.6,
        labelcolor=t["fg"],
    )

    fig.suptitle(
        "Batch-1 Decode Memory Bandwidth Efficiency (% of Theoretical Hardware Peak)",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        "Effective BW = Active decoder weight bytes/token (excluding vision/MTP & untied input embeddings) × decode tokens/s. Official peak specs: H200 4,800 · BH 512/chip · M5 Max 614 · GB10 273 · iPad M5 153 · M4 120 · SD8EG5 84.8 · DX-M1 44.8 · QCS6490 DragonWing 25.6 GB/s.",
        ha="center",
        fontsize=7.8,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.945])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"memory-bandwidth-efficiency-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_3_blackhole_scaling_energy(
    tt: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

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
        ("1c base", t["bh_base"], lambda m: get_tt_best(tt, m, 1, False)),
        ("1c --kernels", t["bh1"], lambda m: get_tt_best(tt, m, 1, True)),
        ("2c TP2 --kernels", t["bh2"], lambda m: get_tt_best(tt, m, 2, True)),
        ("4c TP4 --kernels", t["bh4"], lambda m: get_tt_best(tt, m, 4, True)),
    ]

    style_axes(ax1, t, "x")
    y = np.arange(len(models))
    for i, (m, _) in enumerate(models):
        pts = [(lbl, col, fn(m)) for lbl, col, fn in cfgs if fn(m) is not None]
        n = len(pts)
        h = 0.76 / max(n, 1)
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (lbl, col, val), off in zip(pts, offsets):
            ax1.barh(i + off, val, height=h * 0.86, color=col, edgecolor="none", zorder=3)
            ax1.text(val + 2.5, i + off, f"{val:.1f}", va="center", ha="left", fontsize=7.5, color=t["fg"])
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[1] for x in models], fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 215)
    ax1.set_xlabel("Decode throughput (tokens/s, tg128 @ d0)")
    ax1.set_title("A. Blackhole p300c Custom Kernel & Multi-Chip Scaling", fontsize=11, fontweight="bold", pad=10)
    handles_1 = [plt.Rectangle((0, 0), 1, 1, color=col, label=lbl) for lbl, col, _ in cfgs]
    ax1.legend(
        handles=handles_1,
        loc="lower right",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=8.0,
        labelcolor=t["fg"],
    )

    # Panel B: Speed (tok/s) vs Chip Energy (J/token) Pareto scatter across 1c/2c/4c
    style_axes(ax2, t, "both")
    chip_color = {1: t["bh1"], 2: t["bh2"], 4: t["bh4"]}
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
        ax2.scatter(
            xs,
            ys,
            s=48,
            color=chip_color[chips],
            marker=chip_marker[chips],
            alpha=0.88,
            edgecolors=t["bg"],
            linewidths=0.6,
            label=chip_label[chips],
            zorder=4,
        )

    callouts = [
        ("Qwen3-0.6B", 1, "Qwen3-0.6B (1c)\n248 tok/s · 0.16 J", (12, -10)),
        ("Nemotron-3-Nano-30B-A3B", 2, "Nemotron-30B-A3B (2c)\n186 tok/s · 0.60 J", (14, 14)),
        ("gpt-oss-20b", 2, "gpt-oss-20b (2c)\n184 tok/s · 0.63 J", (16, -24)),
        ("Nemotron-3-Nano-30B-A3B", 1, "Nemotron-30B (1c)\n133 · 0.46 J", (-78, -22)),
        ("Qwen3.5-9B", 4, "Qwen3.5-9B / Mistral-7B (4c)\n124 tok/s · 1.6–1.7 J", (12, 18)),
        ("Qwen3-8B", 1, "Qwen3-8B (1c)\n63 · 1.22 J", (-95, -10)),
        ("Qwen3.8-27B", 4, "Qwen3.8-27B (4c)\n52 · 4.78 J", (14, 14)),
        ("gemma-4-31B", 4, "Gemma-4-31B (4c)\n36 · 7.01 J", (12, -26)),
    ]
    for model, chips, text, offset in callouts:
        if (model, chips) in best_pt:
            tg, ej, _ = best_pt[(model, chips)]
            ax2.annotate(
                text,
                xy=(ej, tg),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.3,
                color=t["fg"],
                arrowprops={"arrowstyle": "-", "color": t["muted"], "lw": 0.7},
                zorder=5,
            )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.12, 22)
    ax2.set_ylim(6, 360)
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax2.set_xlabel("Chip Vcore energy per token (J/token, lower is better, log scale)")
    ax2.set_ylabel("Decode throughput (tokens/s, higher is better, log scale)")
    ax2.set_title("B. Decode Speed vs Chip Energy Frontier (Vcore hwmon)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(
        loc="lower left",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=8.0,
        labelcolor=t["fg"],
    )

    fig.suptitle(
        "Tenstorrent Blackhole p300c: Multi-Chip Scaling & Energy Efficiency",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        "Source: Xylolabs data/tenstorrent-blackhole-llm.csv (4× Blackhole p300c, batch 1, plain decode, MTP off; chip Vcore hwmon power).",
        ha="center",
        fontsize=8.2,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.032, 1, 0.945])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"blackhole-scaling-and-energy-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_4_edge_npus(
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

    # Panel A: DEEPX DX-M1 dxm1-open 3.0.0 speedup over vendor DX-RT across LLMs & Vision/openpilot
    # Speedup factors verified in data/deepx-dx-m1-open-runtime.csv conditions & rows
    dx_items = [
        ("SmolLM2-135M (LLM)", get_dx_llm(dx, "SmolLM2-135M-Instruct", driver_substr="3.0.0"), 1.77, "tok/s"),
        ("Qwen3-0.6B (LLM)", get_dx_llm(dx, "Qwen3-0.6B", driver_substr="3.0.0"), 1.55, "tok/s"),
        ("LFM3-1.7B (LLM)", get_dx_llm(dx, "LiquidAI/LFM3-1.7B", driver_substr="3.0.0"), 1.43, "tok/s"),
        ("YOLO11n (Detect)", *get_dx_vision(dx, "YOLO11n"), "FPS"),
        ("MobileNetV2 (Cls)", *get_dx_vision(dx, "MobileNetV2"), "FPS"),
        ("openpilot Super Leicht 2", *get_dx_vision(dx, "commaai/openpilot Super Leicht 2"), "FPS"),
        ("openpilot Springbock", *get_dx_vision(dx, "commaai/openpilot Springbock"), "FPS"),
        ("ResNet-50 (Cls)", *get_dx_vision(dx, "ResNet-50"), "FPS"),
    ]

    style_axes(ax1, t, "x")
    y1 = np.arange(len(dx_items))
    for i, (label, val, spd, unit) in enumerate(dx_items):
        col = t["dxm1"] if unit == "tok/s" else t["bh4"]
        ax1.barh(i, spd, height=0.62, color=col, edgecolor="none", zorder=3)
        ax1.text(
            spd + 0.03,
            i,
            f"{spd:.2f}×  ({val:,.1f} {unit})" if val >= 100 else f"{spd:.2f}×  ({val:.2f} {unit})",
            va="center",
            ha="left",
            fontsize=8.2,
            color=t["fg"],
            fontweight="normal",
        )
    ax1.axvline(1.0, color=t["muted"], linestyle="--", linewidth=1.1)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in dx_items], fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2.55)
    ax1.set_ylim(7.6, -0.6)
    ax1.set_xlabel("Speedup over vendor DX-RT (higher is better, bit-exact 0.000000 diff)")
    ax1.set_title("A. DEEPX DX-M1: dxm1-open 3.0.0 vs Vendor DX-RT", fontsize=11, fontweight="bold", pad=10)
    h_dx = [
        plt.Rectangle((0, 0), 1, 1, color=t["dxm1"], label="Resident LLM decode (tokens/s)"),
        plt.Rectangle((0, 0), 1, 1, color=t["bh4"], label="Vision / openpilot 1-stream (FPS)"),
        plt.Line2D([0], [0], color=t["muted"], linestyle="--", linewidth=1.1, label="Vendor DX-RT baseline (1.00×)"),
    ]
    ax1.legend(
        handles=h_dx,
        loc="lower right",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=8.0,
        labelcolor=t["fg"],
    )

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
            "Kanana-2-o-1.3B\nPrefill (pp128)",
            qc_metric("kanana-2-o-1.3b", "HTP", "prefill_tok_s", "UINT8"),
            qc_metric("kanana-2-o-1.3b", "Kryo", "prefill_tok_s"),
            "1.51× NPU",
        ),
        (
            "Nanbeige4.3-3B\nPrefill (pp128)",
            qc_metric("Nanbeige4.3-3B", "HTP", "prefill_tok_s"),
            qc_metric("Nanbeige4.3-3B", "Kryo", "prefill_tok_s"),
            "3.14× NPU",
        ),
        (
            "Kanana-2-o-1.3B\nDecode (tg32)",
            qc_metric("kanana-2-o-1.3b", "HTP", "decode_tok_s", "UINT8"),
            qc_metric("kanana-2-o-1.3b", "Kryo", "decode_tok_s"),
            "0.35× NPU",
        ),
        (
            "Nanbeige4.3-3B\nDecode (tg32)",
            qc_metric("Nanbeige4.3-3B", "HTP", "decode_tok_s"),
            qc_metric("Nanbeige4.3-3B", "Kryo", "decode_tok_s"),
            "0.67× NPU",
        ),
    ]

    style_axes(ax2, t, "x")
    y2 = np.arange(len(q_groups))
    bh = 0.34
    for i, (lbl, npu_v, cpu_v, note) in enumerate(q_groups):
        ax2.barh(i - bh / 2, npu_v, height=bh * 0.9, color=t["gb10"], zorder=3)
        ax2.barh(i + bh / 2, cpu_v, height=bh * 0.9, color=t["qcs"], zorder=3)
        ax2.text(npu_v + 2.2, i - bh / 2, f"{npu_v:.2f}  ({note})", va="center", ha="left", fontsize=8.0, color=t["fg"], fontweight="normal")
        ax2.text(cpu_v + 2.2, i + bh / 2, f"{cpu_v:.2f}", va="center", ha="left", fontsize=8.0, color=t["fg"])
    ax2.set_yticks(y2)
    ax2.set_yticklabels([g[0] for g in q_groups], fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 178)
    ax2.set_xlabel("Throughput (tokens/s, ctx_len = 1024)")
    ax2.set_title("B. QCS6490 DragonWing: 100% Hexagon HTP v68 vs 4× Kryo CPU", fontsize=11, fontweight="bold", pad=10)
    h_q = [
        plt.Rectangle((0, 0), 1, 1, color=t["gb10"], label="Hexagon HTP v68 NPU (W4A16, 0% CPU fallback)"),
        plt.Rectangle((0, 0), 1, 1, color=t["qcs"], label="4× Kryo A78 CPU (llama.cpp GGUF Q4_K_M)"),
    ]
    ax2.legend(
        handles=h_q,
        loc="lower right",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.8,
        labelcolor=t["fg"],
    )

    fig.suptitle(
        "Edge NPU Benchmarks: DEEPX DX-M1 & QCS6490 DragonWing",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.014,
        "Source: Xylolabs data/deepx-dx-m1-open-runtime.csv (DX-M1 PCIe Gen3 x4, fw 2.7.6) and data/qualcomm-qcs6490.csv (QCS6490 DragonWing, QNN 2.53.0).",
        ha="center",
        fontsize=8.2,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.036, 1, 0.94])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"edge-npu-summary-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_5_dx_m1_runtime_comparison(
    dx: list[dict[str, str]],
    dark: bool,
) -> None:
    import re

    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 7.2), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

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

    yolo_fps, yolo_spd = get_dx_vision(dx, "YOLO11n")
    mob_fps, mob_spd = get_dx_vision(dx, "MobileNetV2")
    sl2_fps, sl2_spd = get_dx_vision(dx, "commaai/openpilot Super Leicht 2")
    spr_fps, spr_spd = get_dx_vision(dx, "commaai/openpilot Springbock")
    rn50_fps, rn50_spd = get_dx_vision(dx, "ResNet-50")

    panel_a = [
        ("LFM3-1.7B (dxcc + open RT)", lfm3_dxcc / lfm3_vendor, f"{lfm3_dxcc / lfm3_vendor:.2f}x  ({lfm3_dxcc:.2f} vs {lfm3_vendor:.2f} tok/s)", t["qcs"]),
        ("SmolLM2-135M (same DXNN)", 1.77, f"1.77x  ({smol_open:.2f} tok/s)", t["dxm1"]),
        ("Qwen3-0.6B (same DXNN)", 1.55, f"1.55x  ({q3_06b_open:.2f} tok/s)", t["dxm1"]),
        ("Gemma-4-E2B (TTFT vs v0.4.3)", g4_ttft_spd, f"{g4_ttft_spd:.2f}x  ({g4_ttft_open:.0f} vs {g4_ttft_ref:.0f} ms)", t["gb10"]),
        ("LFM3-1.7B (same DXNN)", lfm3_open / lfm3_vendor, f"{lfm3_open / lfm3_vendor:.2f}x  ({lfm3_open:.2f} vs {lfm3_vendor:.2f} tok/s)", t["dxm1"]),
        ("YOLO11n (same DXNN)", yolo_spd, f"{yolo_spd:.2f}x  ({yolo_fps:.1f} FPS)", t["bh4"]),
        ("MobileNetV2 (same DXNN)", mob_spd, f"{mob_spd:.2f}x  ({mob_fps:,.1f} FPS)", t["bh4"]),
        ("openpilot Super Leicht 2", sl2_spd, f"{sl2_spd:.2f}x  ({sl2_fps:.1f} FPS)", t["bh4"]),
        ("openpilot Springbock", spr_spd, f"{spr_spd:.2f}x  ({spr_fps:.1f} FPS)", t["bh4"]),
        ("ResNet-50 (same DXNN)", rn50_spd, f"{rn50_spd:.2f}x  ({rn50_fps:.1f} FPS)", t["bh4"]),
    ]

    style_axes(ax1, t, "x")
    y1 = np.arange(len(panel_a))
    for i, (lbl, spd, note, col) in enumerate(panel_a):
        ax1.barh(i, spd, height=0.64, color=col, edgecolor="none", zorder=3)
        ax1.text(spd + 0.035, i, note, va="center", ha="left", fontsize=7.9, color=t["fg"])
    ax1.axvline(1.0, color=t["muted"], linestyle="--", linewidth=1.1, zorder=2)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in panel_a], fontweight="bold", fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2.88)
    ax1.set_xlabel("Speedup over Vendor DX-RT / DEEPX v0.4.3 (higher is better)")
    ax1.set_title("A. LLM, Vision & openpilot: Speedup vs Vendor Stack", fontsize=10.8, fontweight="bold", pad=10)
    h1 = [
        plt.Rectangle((0, 0), 1, 1, color=t["dxm1"], label="Same-DXNN LLM (bit-exact)"),
        plt.Rectangle((0, 0), 1, 1, color=t["bh4"], label="Same-DXNN Vision / openpilot (bit-exact)"),
        plt.Rectangle((0, 0), 1, 1, color=t["qcs"], label="dxcc + open runtime (compiler + RT)"),
        plt.Rectangle((0, 0), 1, 1, color=t["gb10"], label="Same-compiler TTFT vs v0.4.3"),
    ]
    ax1.legend(
        handles=h1,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.125),
        ncol=2,
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.6,
        labelcolor=t["fg"],
    )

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

    style_axes(ax2, t, "x")
    y2 = np.arange(len(asr_rows))
    for i, (short, spd, open_s, ref_s) in enumerate(asr_rows):
        col = t["bh1"] if "SenseVoice" in short else t["m5"]
        ax2.barh(i, spd, height=0.64, color=col, edgecolor="none", zorder=3)
        ax2.text(
            spd + 0.022,
            i,
            f"{spd:.2f}x  ({open_s:.2f} vs {ref_s:.2f} s)",
            va="center",
            ha="left",
            fontsize=7.9,
            color=t["fg"],
        )
    ax2.axvline(1.0, color=t["muted"], linestyle="--", linewidth=1.1, zorder=2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in asr_rows], fontweight="bold", fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.72)
    ax2.set_xlabel("Speedup over Official DEEPX v0.4.3 (11.065 s clip, higher is better)")
    ax2.set_title("B. Speech (11 Models): dx-open-runtime vs DEEPX v0.4.3", fontsize=10.5, fontweight="bold", pad=10)
    h2 = [
        plt.Rectangle((0, 0), 1, 1, color=t["m5"], label="OpenAI Whisper (10 models, exact FP32 tokens)"),
        plt.Rectangle((0, 0), 1, 1, color=t["bh1"], label="SenseVoiceSmall (exact FP32 tokens)"),
        plt.Line2D([0], [0], color=t["muted"], linestyle="--", linewidth=1.1, label="DEEPX v0.4.3 baseline (1.00x)"),
    ]
    ax2.legend(
        handles=h2,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.125),
        ncol=1,
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.6,
        labelcolor=t["fg"],
    )

    fig.suptitle(
        "DEEPX DX-M1: Open Runtime vs Vendor DX-RT",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.010,
        "Source: Xylolabs data/deepx-dx-m1-open-runtime.csv (DEEPX DX-M1 PCIe 3.0 x4, fw 2.7.6, zero libdxrt.so; Ryzen 5 9600X / 64 GB DDR5-5200 / Ubuntu 26.04.1 LTS). Same-DXNN pairs: max_abs_diff = 0.",
        ha="center",
        fontsize=7.9,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.942])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"dx-m1-runtime-comparison-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_6_mla100_runtime_comparison(
    mla_open: list[dict[str, str]],
    mla_off: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 7.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

    # Panel A: 16/16 bit-exact ImageNet vision throughput (% of official qbruntime 1.6.0)
    vis_models = [
        ("mobilint/AlexNet", "AlexNet"),
        ("mobilint/ResNet50.tv1_in1k", "ResNet-50"),
        ("mobilint/EfficientNet_B0", "EfficientNet-B0"),
        ("mobilint/MobileNet_V2.tv2_in1k", "MobileNetV2"),
    ]
    modes = [
        ("single", "single", t["bh4"]),
        ("multi", "multi", t["m5"]),
        ("global4", "global4", t["bh1"]),
        ("global8", "global8", t["mla100"]),
    ]

    style_axes(ax1, t, "x")
    y_a = np.arange(len(vis_models))
    h = 0.19
    offsets = np.linspace(-1.5 * h, 1.5 * h, 4)
    for i, (src_m, _) in enumerate(vis_models):
        for (mode_key, _, col), off in zip(modes, offsets):
            row = next(r for r in mla_open if r["model"] == src_m and r["mode"] == mode_key)
            op_fps = float(row["open_fps"])
            of_fps = float(row["official_fps"])
            pct = 100.0 * op_fps / of_fps
            ax1.barh(i + off, pct, height=h * 0.86, color=col, edgecolor="none", zorder=3)
            ax1.text(
                max(pct, 100.0) + 1.8,
                i + off,
                f"{pct:.1f}%  ({op_fps:,.0f} / {of_fps:,.0f} FPS)",
                va="center",
                ha="left",
                fontsize=7.5,
                color=t["fg"],
            )
    ax1.axvline(100.0, color=t["muted"], linestyle="--", linewidth=1.1, zorder=2)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([lbl for _, lbl in vis_models], fontweight="bold", fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 162)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.xaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
    ax1.set_xlabel("aries-open-runtime throughput (% of official qbruntime 1.6.0, 200/200 bit-exact)")
    ax1.set_title("A. Vision Parity & Throughput (16/16 Bit-Exact, fw 1.2.8)", fontsize=10.8, fontweight="bold", pad=10)
    h1 = [plt.Rectangle((0, 0), 1, 1, color=col, label=lbl) for _, lbl, col in modes]
    h1.append(plt.Line2D([0], [0], color=t["muted"], linestyle="--", linewidth=1.1, label="qbruntime 1.6.0 (100%)"))
    ax1.legend(
        handles=h1,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.115),
        ncol=3,
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.6,
        labelcolor=t["fg"],
    )

    # Panel B: 7 paired LLM & VLM models (aries-open-runtime vs official qbruntime 1.6.0, batch 1 global8)
    llm_pairs_spec = [
        ("mobilint/Qwen2.5-0.5B-Instruct-aries-rb", "Qwen2.5-0.5B-Instruct-aries-rb", "Qwen2.5-0.5B"),
        ("mobilint/Llama-3.2-1B-Instruct-aries-rb", "Llama-3.2-1B-Instruct-aries-rb", "Llama-3.2-1B"),
        ("mobilint/Qwen3-0.6B-aries-rb", "Qwen3-0.6B-aries-rb", "Qwen3-0.6B"),
        ("mobilint/Qwen3-1.7B-aries-rb", "Qwen3-1.7B-aries-rb", "Qwen3-1.7B"),
        ("mobilint/Qwen3-VL-2B-Instruct", "Qwen3-VL-2B-Instruct", "Qwen3-VL-2B (VLM)"),
        ("mobilint/Qwen2-VL-2B-Instruct", "Qwen2-VL-2B-Instruct", "Qwen2-VL-2B (VLM)"),
        ("mobilint/Llama-3.1-8B-Instruct-aries-rb", "Llama-3.1-8B-Instruct-aries-rb", "Llama-3.1-8B"),
    ]
    pairs = []
    for open_m, off_m, lbl in llm_pairs_spec:
        r_op = next(r for r in mla_open if r["model"] == open_m and r["mode"] == "global8")
        r_of = next(
            r for r in mla_off
            if r["model"] == off_m and r["batch"] == "1" and "prefill 128 / decode 128" in r["input_spec"]
        )
        pairs.append((lbl, float(r_op["decode_tok_s"]), float(r_of["decode_tok_s"])))

    style_axes(ax2, t, "x")
    y_b = np.arange(len(pairs))
    bh = 0.35
    for i, (lbl, op_v, of_v) in enumerate(pairs):
        ratio = op_v / of_v
        ax2.barh(i - bh / 2, op_v, height=bh * 0.88, color=t["bh1"], edgecolor="none", zorder=3)
        ax2.barh(i + bh / 2, of_v, height=bh * 0.88, color=t["vendor"], edgecolor="none", zorder=3)
        ax2.text(op_v + 2.2, i - bh / 2, f"{op_v:.2f}  ({ratio:.2f}x)", va="center", ha="left", fontsize=7.8, color=t["fg"])
        ax2.text(of_v + 2.2, i + bh / 2, f"{of_v:.2f}", va="center", ha="left", fontsize=7.8, color=t["muted"])
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([p[0] for p in pairs], fontweight="bold", fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 178)
    ax2.set_xlabel("Decode throughput (tokens/s, batch 1, global8, MTP off)")
    ax2.set_title("B. LLM & VLM Decode: aries-open-runtime vs qbruntime 1.6.0", fontsize=10.8, fontweight="bold", pad=10)
    h2 = [
        plt.Rectangle((0, 0), 1, 1, color=t["bh1"], label="aries-open-runtime (pure Rust, short greedy prompt)"),
        plt.Rectangle((0, 0), 1, 1, color=t["vendor"], label="Official qbruntime 1.6.0 (prefill 128 / decode 128)"),
    ]
    ax2.legend(
        handles=h2,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.115),
        ncol=1,
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.6,
        labelcolor=t["fg"],
    )

    fig.suptitle(
        "Mobilint MLA100 (ARIES): aries-open-runtime vs Official qbruntime 1.6.0",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.010,
        "Source: data/mobilint-mla100.csv & mobilint-mla100-official.csv (Mobilint MLA100 PCIe 4.0 x8, fw 1.2.8, identical public mobilint/* MXQs). Open LLM/VLM: 5-6 -> 24 tok greedy; Official: pp128 / tg128.",
        ha="center",
        fontsize=7.8,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.048, 1, 0.942])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"mla100-runtime-comparison-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_7_mla100_catalog_energy(
    mla_open: list[dict[str, str]],
    mla_off: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 7.0), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

    # Panel A: MLA100 fw 1.2.8 LLM & VLM throughput across 0.5B-10.7B (batch 1 vs batch 8/16 + mxcc A.X-3.1-Light)
    def off_tg(model: str, batch: str) -> float | None:
        for r in mla_off:
            if r["model"] == model and r["batch"] == batch and "prefill 128 / decode 128" in r["input_spec"]:
                return float(r["decode_tok_s"])
        return None

    ax31_w4 = float(next(r["decode_tok_s"] for r in mla_open if "A.X-3.1-Light (W4A8 + W8 head, 4-core" in r["model"] and "KO)" in r["model"]))
    ax31_w8 = float(next(r["decode_tok_s"] for r in mla_open if "A.X-3.1-Light (W8A8, 8-core" in r["model"] and "EN)" in r["model"]))

    cat_models = [
        ("Qwen2.5-0.5B", off_tg("Qwen2.5-0.5B-Instruct-aries-rb", "1"), off_tg("Qwen2.5-0.5B-Instruct-Batch16-aries-rb", "16"), "b16"),
        ("Llama-3.2-1B", off_tg("Llama-3.2-1B-Instruct-aries-rb", "1"), off_tg("Llama-3.2-1B-Instruct-Batch16-aries-rb", "16"), "b16"),
        ("Qwen3-1.7B", off_tg("Qwen3-1.7B-aries-rb", "1"), off_tg("Qwen3-1.7B-Batch16-aries-rb", "16"), "b16"),
        ("kanana-1.5-2.1b", off_tg("kanana-1.5-2.1b-instruct-2505-aries-rb", "1"), off_tg("kanana-1.5-2.1b-instruct-2505-Batch16-aries-rb", "16"), "b16"),
        ("Qwen3-VL-2B", off_tg("Qwen3-VL-2B-Instruct", "1"), off_tg("Qwen3-VL-2B-Instruct-Batch16-aries-rb", "16"), "b16"),
        ("Qwen3-4B", off_tg("Qwen3-4B-aries-rb", "1"), off_tg("Qwen3-4B-Batch16-aries-rb", "16"), "b16"),
        ("A.X-4.0-Light", off_tg("A.X-4.0-Light-aries-rb", "1"), off_tg("A.X-4.0-Light-Batch16-aries-rb", "16"), "b16"),
        ("A.X-3.1-Light (mxcc W4)", ax31_w4, None, "mxcc"),
        ("Llama-3.1-8B", off_tg("Llama-3.1-8B-Instruct-aries-rb", "1"), off_tg("Llama-3.1-8B-Instruct-Batch16-aries-rb", "16"), "b16"),
        ("Qwen3-8B", off_tg("Qwen3-8B-aries-rb", "1"), off_tg("Qwen3-8B-Batch16-aries-rb", "16"), "b16"),
        ("SOLAR-10.7B", off_tg("SOLAR-10.7B-Instruct-v1.0-aries-rb", "1"), off_tg("SOLAR-10.7B-Instruct-v1.0-Batch8-aries-rb", "8"), "b8"),
        ("A.X-3.1-Light (mxcc W8)", ax31_w8, None, "mxcc"),
    ]

    style_axes(ax1, t, "x")
    y1 = np.arange(len(cat_models))
    bh = 0.36
    for i, (lbl, b1, bmb, tag) in enumerate(cat_models):
        if tag == "mxcc":
            assert b1 is not None
            ax1.barh(i, b1, height=0.52, color=t["bh4"], edgecolor="none", zorder=3)
            ax1.text(b1 * 1.07, i, f"{b1:.2f} (open mxcc b1)", va="center", ha="left", fontsize=7.6, color=t["fg"])
        else:
            assert b1 is not None and bmb is not None
            ax1.barh(i - bh / 2, b1, height=bh * 0.88, color=t["mla100"], edgecolor="none", zorder=3)
            ax1.barh(i + bh / 2, bmb, height=bh * 0.88, color=t["m5"], edgecolor="none", zorder=3)
            ax1.text(b1 * 1.07, i - bh / 2, f"{b1:.1f}", va="center", ha="left", fontsize=7.4, color=t["fg"])
            ax1.text(bmb * 1.07, i + bh / 2, f"{bmb:.1f} ({tag})", va="center", ha="left", fontsize=7.4, color=t["fg"])
    ax1.set_xscale("log")
    ax1.set_xlim(5, 2200)
    ax1.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax1.set_xticks([10, 20, 50, 100, 200, 500, 1000])
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in cat_models], fontweight="bold", fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("Aggregate decode throughput (tokens/s, log scale, pp128 / tg128)")
    ax1.set_title("A. LLM & VLM Decode Scaling: Batch 1 vs Batch 8/16 (fw 1.2.8)", fontsize=10.8, fontweight="bold", pad=10)
    h1 = [
        plt.Rectangle((0, 0), 1, 1, color=t["mla100"], label="Official qbruntime 1.6.0 (batch 1)"),
        plt.Rectangle((0, 0), 1, 1, color=t["m5"], label="Official qbruntime 1.6.0 (batch 8 / 16)"),
        plt.Rectangle((0, 0), 1, 1, color=t["bh4"], label="Open mxcc compiler + driver (batch 1)"),
    ]
    ax1.legend(
        handles=h1,
        loc="lower right",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.5,
        labelcolor=t["fg"],
    )

    # Panel B: Speed vs Total Card Energy (J/tok, hwmon) across official fw 1.2.8 LLMs/VLMs
    style_axes(ax2, t, "both")
    pts_b1: list[tuple[str, float, float]] = []
    pts_mb: list[tuple[str, float, float]] = []
    pt_map: dict[tuple[str, str], tuple[float, float]] = {}
    for r in mla_off:
        if r["category"] not in ("llm-decode", "vlm-decode"):
            continue
        if "prefill 128 / decode 128" not in r["input_spec"] or "EAGLE3" in r["model"]:
            continue
        if not r["decode_tok_s"] or not r["energy_j_per_tok"]:
            continue
        tg = float(r["decode_tok_s"])
        ej = float(r["energy_j_per_tok"])
        pt_map[(r["model"], r["batch"])] = (tg, ej)
        if r["batch"] == "1":
            pts_b1.append((r["model"], ej, tg))
        else:
            pts_mb.append((r["model"], ej, tg))

    ax2.scatter(
        [p[1] for p in pts_b1],
        [p[2] for p in pts_b1],
        s=52,
        color=t["mla100"],
        marker="o",
        alpha=0.9,
        edgecolors=t["bg"],
        linewidths=0.6,
        label="Batch 1 (pp128 / tg128, 20-25 W)",
        zorder=4,
    )
    ax2.scatter(
        [p[1] for p in pts_mb],
        [p[2] for p in pts_mb],
        s=56,
        color=t["m5"],
        marker="^",
        alpha=0.9,
        edgecolors=t["bg"],
        linewidths=0.6,
        label="Batch 8 / 16 (pp128 / tg128, 21-25 W)",
        zorder=4,
    )

    callouts = [
        ("Qwen2.5-0.5B-Instruct-Batch16-aries-rb", "16", "Qwen2.5-0.5B (b16)\n774 tok/s · 0.027 J", (16, 2)),
        ("Llama-3.2-1B-Instruct-Batch16-aries-rb", "16", "Llama-3.2-1B (b16)\n462 · 0.050 J", (20, -4)),
        ("Qwen3-1.7B-Batch16-aries-rb", "16", "Qwen3-1.7B (b16)\n252 · 0.089 J", (16, 12)),
        ("A.X-4.0-Light-Batch16-aries-rb", "16", "A.X-4.0-Light (b16)\n107 · 0.226 J", (16, 14)),
        ("Qwen2.5-0.5B-Instruct-aries-rb", "1", "Qwen2.5-0.5B (b1)\n130 · 0.169 J", (-102, -16)),
        ("Qwen3-1.7B-aries-rb", "1", "Qwen3-1.7B (b1)\n47.1 · 0.50 J", (-98, -14)),
        ("Llama-3.1-8B-Instruct-aries-rb", "1", "Llama-3.1-8B (b1)\n13.9 · 1.79 J", (-98, -16)),
        ("SOLAR-10.7B-Instruct-v1.0-aries-rb", "1", "SOLAR-10.7B (b1)\n9.6 · 2.56 J", (-98, -24)),
    ]
    for model, batch, text, off in callouts:
        if (model, batch) in pt_map:
            tg, ej = pt_map[(model, batch)]
            ax2.annotate(
                text,
                xy=(ej, tg),
                xytext=off,
                textcoords="offset points",
                fontsize=7.3,
                color=t["fg"],
                arrowprops={"arrowstyle": "-", "color": t["muted"], "lw": 0.7},
                zorder=5,
            )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.018, 9.5)
    ax2.set_ylim(2.5, 1300)
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax2.set_xlabel("Total card energy per token (J/token, lower is better, log scale)")
    ax2.set_ylabel("Aggregate decode throughput (tokens/s, higher is better, log scale)")
    ax2.set_title("B. Throughput vs Total Card Energy (hwmon, 20-25 W)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(
        loc="lower left",
        frameon=True,
        facecolor=t["bg"],
        edgecolor=t["spine"],
        fontsize=7.8,
        labelcolor=t["fg"],
    )

    fig.suptitle(
        "Mobilint MLA100 (ARIES, fw 1.2.8): LLM & VLM Throughput and Card Energy",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        "Source: Xylolabs data/mobilint-mla100-official.csv & mobilint-mla100.csv (Mobilint MLA100 PCIe 4.0 x8, fw 1.2.8, qbruntime 1.6.0 & mxcc v4; card total power from driver hwmon).",
        ha="center",
        fontsize=8.0,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.032, 1, 0.945])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"mobilint-mla100-summary-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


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


def _get_mla_b1_decode(
    mla_open: list[dict[str, str]], mla_off: list[dict[str, str]], names: tuple[str, ...]
) -> float | None:
    vals: list[float] = []
    for r in mla_open:
        if r["model"] in names and r["decode_tok_s"]:
            vals.append(float(r["decode_tok_s"]))
    for r in mla_off:
        if (
            r["model"] in names
            and r["batch"] == "1"
            and r["decode_tok_s"]
            and ("prefill 128 / decode 128" in r["input_spec"] or r["category"] == "asr-decode")
        ):
            vals.append(float(r["decode_tok_s"]))
    return max(vals) if vals else None


def _get_dx_npu_decode(dx: list[dict[str, str]], names: tuple[str, ...]) -> float | None:
    vals = [
        float(r["decode_tok_s"])
        for r in dx
        if r["model"] in names
        and r["decode_tok_s"]
        and "Vendor" not in r["runtime_stack"]
        and r["category"] in ("llm-decode", "vlm-decoder", "asr-end-to-end")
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


def _draw_grouped_hbar(
    ax: plt.Axes,
    t: dict[str, str],
    rows: list[tuple[str, list[tuple[str, float]]]],
    color_map: dict[str, str],
    xlim: float,
    label_pad: float,
    bar_span: float = 0.78,
    fontsize: float = 7.7,
    ylabel_size: float = 8.7,
) -> None:
    style_axes(ax, t, "x")
    y_pos = np.arange(len(rows))
    for i, (_, entries) in enumerate(rows):
        n = len(entries)
        h = bar_span / max(n, 1)
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (key, val), off in zip(entries, offsets):
            ax.barh(i + off, val, height=h * 0.86, color=color_map[key], edgecolor="none", zorder=3)
            ax.text(
                val + label_pad,
                i + off,
                f"{val:.1f}",
                va="center",
                ha="left",
                fontsize=fontsize,
                color=t["fg"],
            )
        if i < len(rows) - 1:
            ax.axhline(i + 0.5, color=t["grid"], linestyle="-", linewidth=0.65, alpha=0.6, zorder=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontweight="bold", fontsize=ylabel_size)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.invert_yaxis()
    ax.set_xlim(0, xlim)


def render_chart_8_npu_only_llm_by_model(
    tt: list[dict[str, str]],
    mla_open: list[dict[str, str]],
    mla_off: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.2, 10.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

    cmap = {
        "bh": t["bh1"],
        "mla": t["mla100"],
        "dx": t["dxm1"],
        "qc": t["qcs"],
    }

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
                v = _get_mla_b1_decode(mla_open, mla_off, mla_m)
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

    # Panel A: 15 models with 3-way & 4-way NPU overlaps (0.135B-4B class)
    specs_a = [
        ("SmolLM2-135M-Instruct", "SmolLM2-135M-Instruct", (), ("SmolLM2-135M-Instruct",), ("HuggingFaceTB/SmolLM2-135M-Instruct",)),
        ("MiniCPM5-1B", "MiniCPM5-1B", (), ("openbmb/MiniCPM5-1B",), ("openbmb/MiniCPM5-1B",)),
        ("Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct", ("mobilint/Llama-3.2-1B-Instruct-aries-rb", "Llama-3.2-1B-Instruct-aries-rb"), ("meta-llama/Llama-3.2-1B-Instruct",), ("meta-llama/Llama-3.2-1B-Instruct",)),
        ("Qwen3-0.6B", "Qwen3-0.6B", ("mobilint/Qwen3-0.6B-aries-rb", "Qwen3-0.6B-aries-rb"), ("Qwen/Qwen3-0.6B",), ()),
        ("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct", ("mobilint/Qwen2.5-0.5B-Instruct-aries-rb", "Qwen2.5-0.5B-Instruct-aries-rb"), ("Qwen/Qwen2.5-0.5B-Instruct",), ("Qwen/Qwen2.5-0.5B-Instruct",)),
        ("Qwen3-1.7B", "Qwen3-1.7B", ("mobilint/Qwen3-1.7B-aries-rb", "Qwen3-1.7B-aries-rb"), ("Qwen/Qwen3-1.7B",), ("Qwen/Qwen3-1.7B",)),
        ("Qwen3-VL-2B-Instruct", "Qwen3-VL-2B-Instruct", ("mobilint/Qwen3-VL-2B-Instruct", "Qwen3-VL-2B-Instruct"), ("Qwen/Qwen3-VL-2B-Instruct",), ("Qwen/Qwen3-VL-2B-Instruct",)),
        ("Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct", ("Llama-3.2-3B-Instruct-aries-rb",), ("meta-llama/Llama-3.2-3B-Instruct",), ("meta-llama/Llama-3.2-3B-Instruct",)),
        ("MiniCPM5-2B", "MiniCPM5-2B", (), ("openbmb/MiniCPM5-2B",), ("openbmb/MiniCPM5-2B",)),
        ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", ("Qwen2.5-1.5B-Instruct-aries-rb",), ("Qwen/Qwen2.5-1.5B-Instruct",), ()),
        ("Qwen3-4B", "Qwen3-4B", ("Qwen3-4B-aries-rb",), ("Qwen/Qwen3-4B",), ()),
        ("Gemma-4-E2B-it", "gemma-4-E2B-it", ("google/gemma-4-E2B-it (W8A8, 4-core Single)",), ("google/gemma-4-E2B-it",), ("google/gemma-4-E2B-it",)),
        ("LFM3-1.7B", "LFM3-1.7B", (), ("LiquidAI/LFM3-1.7B",), ("LiquidAI/LFM3-1.7B",)),
        ("Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", ("Qwen2.5-3B-Instruct-aries-rb",), (), ("Qwen/Qwen2.5-3B-Instruct",)),
        ("Nanbeige4.3-3B (44L)", "Nanbeige4.3-3B", (), ("Nanbeige/Nanbeige4.3-3B (22Lx2 Looped)",), ("Nanbeige/Nanbeige4.3-3B",)),
    ]

    # Panel B: 7 models with 2-way NPU overlaps (Qwen3.5, VLM 4B-8B, 7B-8B class)
    specs_b = [
        ("Qwen3.5-0.8B", "Qwen3.5-0.8B", (), ("Qwen/Qwen3.5-0.8B",), ()),
        ("Qwen3.5-2B", "Qwen3.5-2B", (), ("Qwen/Qwen3.5-2B",), ()),
        ("Qwen3-VL-4B-Instruct", "Qwen3-VL-4B-Instruct", ("Qwen3-VL-4B-Instruct",), (), ()),
        ("Qwen3-8B", "Qwen3-8B", ("Qwen3-8B-aries-rb",), (), ()),
        ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct", ("Qwen3-VL-8B-Instruct",), (), ()),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct", ("mobilint/Llama-3.1-8B-Instruct-aries-rb", "Llama-3.1-8B-Instruct-aries-rb"), (), ()),
        ("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct", ("Qwen2.5-7B-Instruct-aries-rb",), (), ()),
    ]

    rows_a = build_rows(specs_a)
    rows_b = build_rows(specs_b)

    _draw_grouped_hbar(ax1, t, rows_a, cmap, xlim=355, label_pad=3.2, bar_span=0.80, fontsize=7.3, ylabel_size=8.4)
    ax1.set_xlabel("Decode throughput (tokens/s, batch 1, MTP off)")
    ax1.set_title("A. 3-Way & 4-Way NPU Overlaps (0.135B–4B Class)", fontsize=10.8, fontweight="bold", pad=10)

    _draw_grouped_hbar(ax2, t, rows_b, cmap, xlim=265, label_pad=3.0, bar_span=0.68, fontsize=8.0, ylabel_size=8.8)
    ax2.set_xlabel("Decode throughput (tokens/s, batch 1, MTP off)")
    ax2.set_title("B. Qwen3.5, VLM 4B–8B & 7B–8B Overlaps (2-Way NPU)", fontsize=10.8, fontweight="bold", pad=10)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=t["bh1"], label="Tenstorrent Blackhole p300c (1 chip, traced --kernels)"),
        plt.Rectangle((0, 0), 1, 1, color=t["mla100"], label="Mobilint MLA100 (ARIES, fw 1.2.8, batch 1)"),
        plt.Rectangle((0, 0), 1, 1, color=t["dxm1"], label="DEEPX DX-M1 (dxm1-open / dxcc INT8)"),
        plt.Rectangle((0, 0), 1, 1, color=t["qcs"], label="QCS6490 DragonWing (Hexagon HTP v68 NPU)"),
    ]
    fig.suptitle(
        "NPU-Only LLM & VLM Decode by Model — All 4 Dedicated NPUs (Batch 1, MTP Off)",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.978,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=2,
        frameon=True,
        facecolor=t["panel"],
        edgecolor=t["spine"],
        fontsize=8.3,
        labelcolor=t["fg"],
    )
    fig.text(
        0.5,
        0.010,
        "Source: Xylolabs data/*.csv (100% dedicated NPU rows; GPUs & CPU-only rows excluded). Blackhole: 1-chip tg128 d0 (TP2 reaches 109.8 on Qwen3-8B, TP4 reaches 106.0 on Llama-3.1-8B). MLA100: best batch-1 of aries-open & qbruntime 1.6.0. QCS6490: HTP v68 tg32.",
        ha="center",
        fontsize=7.7,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.032, 1, 0.898])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"npu-only-llm-by-model-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_9_npu_only_edge_llm_by_model(
    mla_open: list[dict[str, str]],
    mla_off: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.2, 9.4), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.patch.set_facecolor(t["bg"])

    cmap = {
        "mla": t["mla100"],
        "dx": t["dxm1"],
        "qc": t["qcs"],
    }

    def build_edge(
        specs: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    ) -> list[tuple[str, list[tuple[str, float]]]]:
        out: list[tuple[str, list[tuple[str, float]]]] = []
        for label, mla_m, dx_m, qc_m in specs:
            entries: list[tuple[str, float]] = []
            if mla_m:
                v = _get_mla_b1_decode(mla_open, mla_off, mla_m)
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

    # Panel A: Fast sub-2B edge models (0-160 linear)
    specs_a = [
        ("Qwen2.5-0.5B-Instruct", ("mobilint/Qwen2.5-0.5B-Instruct-aries-rb", "Qwen2.5-0.5B-Instruct-aries-rb"), ("Qwen/Qwen2.5-0.5B-Instruct",), ("Qwen/Qwen2.5-0.5B-Instruct",)),
        ("Llama-3.2-1B-Instruct", ("mobilint/Llama-3.2-1B-Instruct-aries-rb", "Llama-3.2-1B-Instruct-aries-rb"), ("meta-llama/Llama-3.2-1B-Instruct",), ("meta-llama/Llama-3.2-1B-Instruct",)),
        ("Qwen3-0.6B", ("mobilint/Qwen3-0.6B-aries-rb", "Qwen3-0.6B-aries-rb"), ("Qwen/Qwen3-0.6B",), ()),
        ("SmolLM2-135M-Instruct", (), ("SmolLM2-135M-Instruct",), ("HuggingFaceTB/SmolLM2-135M-Instruct",)),
        ("Qwen2.5-1.5B-Instruct", ("Qwen2.5-1.5B-Instruct-aries-rb",), ("Qwen/Qwen2.5-1.5B-Instruct",), ()),
        ("Qwen3-1.7B", ("mobilint/Qwen3-1.7B-aries-rb", "Qwen3-1.7B-aries-rb"), ("Qwen/Qwen3-1.7B",), ("Qwen/Qwen3-1.7B",)),
        ("MiniCPM5-1B", (), ("openbmb/MiniCPM5-1B",), ("openbmb/MiniCPM5-1B",)),
        ("Qwen3-ASR-0.6B (Dec)", (), ("Qwen/Qwen3-ASR-0.6B",), ("Qwen/Qwen3-ASR-0.6B",)),
        ("LFM2.5-1.2B-Instruct", (), ("LiquidAI/LFM2.5-1.2B-Instruct",), ("LiquidAI/LFM2.5-1.2B-Instruct",)),
        ("LFM2.5-1.2B-Thinking", (), ("LiquidAI/LFM2.5-1.2B-Thinking",), ("LiquidAI/LFM2.5-1.2B-Thinking",)),
    ]

    # Panel B: 1.3B-4B, VLM & ASR-1.7B models (0-36 linear)
    specs_b = [
        ("Qwen2.5-3B-Instruct", ("Qwen2.5-3B-Instruct-aries-rb",), (), ("Qwen/Qwen2.5-3B-Instruct",)),
        ("Llama-3.2-3B-Instruct", ("Llama-3.2-3B-Instruct-aries-rb",), ("meta-llama/Llama-3.2-3B-Instruct",), ("meta-llama/Llama-3.2-3B-Instruct",)),
        ("Qwen3-4B", ("Qwen3-4B-aries-rb",), ("Qwen/Qwen3-4B",), ()),
        ("LFM3-1.7B", (), ("LiquidAI/LFM3-1.7B",), ("LiquidAI/LFM3-1.7B",)),
        ("Qwen3-VL-2B-Instruct", ("mobilint/Qwen3-VL-2B-Instruct", "Qwen3-VL-2B-Instruct"), ("Qwen/Qwen3-VL-2B-Instruct",), ("Qwen/Qwen3-VL-2B-Instruct",)),
        ("Kanana-2-o-1.3B", (), ("kakaocorp/kanana-2-o-1.3b",), ("kakaocorp/kanana-2-o-1.3b",)),
        ("Qwen3-ASR-1.7B (Dec)", ("mobilint/Qwen3-ASR-1.7B (EN)",), (), ("Qwen/Qwen3-ASR-1.7B",)),
        ("MiniCPM5-2B", (), ("openbmb/MiniCPM5-2B",), ("openbmb/MiniCPM5-2B",)),
        ("Gemma-4-E2B-it", ("google/gemma-4-E2B-it (W8A8, 4-core Single)",), ("google/gemma-4-E2B-it",), ("google/gemma-4-E2B-it",)),
        ("LFM2.5-2.6B", (), ("LiquidAI/LFM2.5-2.6B",), ("LiquidAI/LFM2.5-2.6B",)),
        ("Nanbeige4.3-3B (44L)", (), ("Nanbeige/Nanbeige4.3-3B (22Lx2 Looped)",), ("Nanbeige/Nanbeige4.3-3B",)),
    ]

    rows_a = build_edge(specs_a)
    rows_b = build_edge(specs_b)

    _draw_grouped_hbar(ax1, t, rows_a, cmap, xlim=160, label_pad=2.0, bar_span=0.76, fontsize=7.9, ylabel_size=8.6)
    ax1.set_xlabel("Decode throughput (tokens/s, batch 1, linear scale)")
    ax1.set_title("A. Fast Sub-2B Edge Models (0.1B–1.7B)", fontsize=10.8, fontweight="bold", pad=10)

    _draw_grouped_hbar(ax2, t, rows_b, cmap, xlim=35.5, label_pad=0.45, bar_span=0.78, fontsize=7.8, ylabel_size=8.6)
    ax2.set_xlabel("Decode throughput (tokens/s, batch 1, linear scale)")
    ax2.set_title("B. 1.3B–4B, VLM & ASR-1.7B Models (Zoomed Scale)", fontsize=10.8, fontweight="bold", pad=10)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=t["mla100"], label="Mobilint MLA100 (ARIES, 16 GiB LPDDR4X, fw 1.2.8, batch 1)"),
        plt.Rectangle((0, 0), 1, 1, color=t["dxm1"], label="DEEPX DX-M1 (4 GiB LPDDR5, dxm1-open / dxcc INT8)"),
        plt.Rectangle((0, 0), 1, 1, color=t["qcs"], label="QCS6490 DragonWing (Hexagon HTP v68 NPU, W4A16/W8A16)"),
    ]
    fig.suptitle(
        "Edge NPU-Only Decode by Model: Mobilint MLA100 vs DEEPX DX-M1 vs QCS6490 DragonWing",
        fontsize=13.2,
        fontweight="bold",
        color=t["fg"],
        y=0.978,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=True,
        facecolor=t["panel"],
        edgecolor=t["spine"],
        fontsize=7.9,
        labelcolor=t["fg"],
    )
    fig.text(
        0.5,
        0.010,
        "Source: Xylolabs data/mobilint-mla100*.csv, deepx-dx-m1-open-runtime.csv, qualcomm-qcs6490.csv (21 shared edge models; batch 1, MTP off, Kryo CPU rows excluded). Split linear scales keep both fast sub-2B and 1.3B–4B rows legible.",
        ha="center",
        fontsize=7.7,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.032, 1, 0.912])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"npu-only-edge-llm-by-model-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def render_chart_10_npu_only_vision_speech_by_model(
    tt_tasks: list[dict[str, str]],
    mla_off: list[dict[str, str]],
    dx: list[dict[str, str]],
    qc: list[dict[str, str]],
    dark: bool,
) -> None:
    import re

    t = theme(dark)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 7.8), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.patch.set_facecolor(t["bg"])

    cmap = {
        "bh": t["bh1"],
        "mla": t["mla100"],
        "dx": t["dxm1"],
        "qc": t["qcs"],
    }

    def bh_vision_fps(model: str) -> float:
        vals = [
            float(r["primary_value"])
            for r in tt_tasks
            if r["task"] == "vision" and r["model"].lower() == model.lower() and r["primary_metric"] == "fps"
        ]
        assert vals, f"Missing Blackhole vision row for {model}"
        return max(vals)

    def mla_1inf_fps(model: str) -> float:
        r = next(x for x in mla_off if x["model"] == model and x["mode"] == "global8 1-in-flight" and x["fps"])
        return float(r["fps"])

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
                ("mla", mla_1inf_fps("MobileNet_V2.tv2_in1k")),
                ("dx", dx_fps("MobileNetV2")),
                ("qc", qc_vision_fps("MobileNetV2 (224x224)", "W8A8")),
                ("bh", bh_vision_fps("MobileNetV2")),
            ],
        ),
        (
            "ResNet-50\n(224x224)",
            [
                ("mla", mla_1inf_fps("ResNet50.tv1_in1k")),
                ("dx", dx_fps("ResNet-50")),
                ("qc", qc_vision_fps("ResNet-50 (224x224)", "W8A8")),
                ("bh", bh_vision_fps("ResNet-50")),
            ],
        ),
        (
            "YOLO11n\n(640x640)",
            [
                ("mla", mla_1inf_fps("YOLO11n")),
                ("bh", bh_vision_fps("YOLO11n")),
                ("dx", dx_fps("YOLO11n")),
                ("qc", qc_vision_fps("YOLO11n (640x640)", "W8A8")),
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

    style_axes(ax1, t, "x")
    y_a = np.arange(len(vis_rows))
    for i, (_, entries) in enumerate(vis_rows):
        n = len(entries)
        h = 0.72 / n
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (key, val), off in zip(entries, offsets):
            ax1.barh(i + off, val, height=h * 0.85, color=cmap[key], edgecolor="none", zorder=3)
            ax1.text(
                val * 1.07,
                i + off,
                f"{val:,.1f} FPS",
                va="center",
                ha="left",
                fontsize=7.9,
                color=t["fg"],
            )
        if i < len(vis_rows) - 1:
            ax1.axhline(i + 0.5, color=t["grid"], linestyle="-", linewidth=0.65, alpha=0.6, zorder=1)
    ax1.set_xscale("log")
    ax1.set_xlim(10, 8500)
    ax1.set_xticks([10, 25, 50, 100, 250, 500, 1000, 2500, 5000])
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([r[0] for r in vis_rows], fontweight="bold", fontsize=8.6)
    ax1.set_ylim(-0.55, len(vis_rows) - 0.45)
    ax1.invert_yaxis()
    ax1.set_xlabel("Single-stream synchronous throughput (FPS, log scale, higher is better)")
    ax1.set_title("A. Vision & openpilot Single-Stream FPS (1-in-Flight, Batch 1)", fontsize=10.6, fontweight="bold", pad=10)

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
            "SenseVoiceSmall\n(CTC)",
            [
                ("qc", qc_asr_rtf("FunAudioLLM/SenseVoiceSmall (")),
                ("dx", dx_asr_rtf("FunAudioLLM/SenseVoiceSmall")),
            ],
        ),
        (
            "Whisper-tiny",
            [
                ("bh", bh_asr_rtf("whisper-tiny")),
                ("dx", dx_asr_rtf("openai/whisper-tiny")),
                ("qc", qc_asr_rtf("openai/whisper-tiny (")),
            ],
        ),
        (
            "Whisper-base",
            [
                ("bh", bh_asr_rtf("whisper-base")),
                ("dx", dx_asr_rtf("openai/whisper-base")),
                ("qc", qc_asr_rtf("openai/whisper-base (")),
            ],
        ),
        (
            "Whisper-small",
            [
                ("bh", bh_asr_rtf("whisper-small")),
                ("dx", dx_asr_rtf("openai/whisper-small")),
                ("qc", qc_asr_rtf("openai/whisper-small (")),
            ],
        ),
        (
            "Whisper-medium",
            [
                ("bh", bh_asr_rtf("whisper-medium")),
                ("dx", dx_asr_rtf("openai/whisper-medium")),
                ("qc", qc_asr_rtf("openai/whisper-medium")),
            ],
        ),
        (
            "Qwen3-ASR-0.6B",
            [
                ("dx", dx_asr_rtf("Qwen/Qwen3-ASR-0.6B")),
                ("qc", qc_asr_rtf("Qwen/Qwen3-ASR-0.6B (")),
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

    style_axes(ax2, t, "x")
    y_b = np.arange(len(asr_rows))
    for i, (_, entries) in enumerate(asr_rows):
        n = len(entries)
        h = 0.74 / n
        offsets = np.linspace(-(n - 1) / 2 * h, (n - 1) / 2 * h, n)
        for (key, val), off in zip(entries, offsets):
            ax2.barh(i + off, val, height=h * 0.85, color=cmap[key], edgecolor="none", zorder=3)
            ax2.text(
                val * 1.08,
                i + off,
                f"{val:.4f}" if val < 0.1 else f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=7.8,
                color=t["fg"],
            )
        if i < len(asr_rows) - 1:
            ax2.axhline(i + 0.5, color=t["grid"], linestyle="-", linewidth=0.65, alpha=0.6, zorder=1)
    ax2.axvline(1.0, color=t["muted"], linestyle="--", linewidth=1.0, zorder=2)
    ax2.text(0.92, -0.35, "1.0x real-time", ha="right", va="top", fontsize=7.6, color=t["muted"])
    ax2.set_xscale("log")
    ax2.set_xlim(0.0045, 1.35)
    ax2.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([r[0] for r in asr_rows], fontweight="bold", fontsize=8.5)
    ax2.set_ylim(-0.55, len(asr_rows) - 0.45)
    ax2.invert_yaxis()
    ax2.set_xlabel("End-to-end Real-Time Factor (RTF, log scale, lower is better)")
    ax2.set_title("B. Speech Recognition (ASR) End-to-End RTF (Lower Is Better)", fontsize=10.6, fontweight="bold", pad=10)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=t["bh1"], label="Tenstorrent Blackhole p300c (1c traced --kernels)"),
        plt.Rectangle((0, 0), 1, 1, color=t["mla100"], label="Mobilint MLA100 (global8 1-in-flight, fw 1.2.8)"),
        plt.Rectangle((0, 0), 1, 1, color=t["dxm1"], label="DEEPX DX-M1 (dxm1-open 3.0.0 / 3.2.2 INT8)"),
        plt.Rectangle((0, 0), 1, 1, color=t["qcs"], label="QCS6490 DragonWing (HTP v68 W8A8 Vision / W8A16 ASR)"),
    ]
    fig.suptitle(
        "NPU-Only Vision, Driving & Speech Benchmarks by Model",
        fontsize=13.5,
        fontweight="bold",
        color=t["fg"],
        y=0.978,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.940),
        ncol=2,
        frameon=True,
        facecolor=t["panel"],
        edgecolor=t["spine"],
        fontsize=8.2,
        labelcolor=t["fg"],
    )
    fig.text(
        0.5,
        0.010,
        "Vision: synchronous 1-in-flight batch-1 FPS (Blackhole MobileNetV2/ResNet-50/YOLO11n traced E2E H2D+exec+D2H; on-device sync 614/519/206 FPS; *openpilot v0.11.2 eager bf16x2). ASR: Blackhole 30 s warm traced; DX-M1 11.065 s; QCS6490 30 s / 10.4 s / 10 s.",
        ha="center",
        fontsize=7.5,
        color=t["muted"],
    )
    plt.tight_layout(rect=[0, 0.034, 1, 0.892])
    suffix = "dark" if dark else "light"
    fig.savefig(OUT / f"npu-only-vision-speech-by-model-{suffix}.png", dpi=220, facecolor=t["bg"])
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    ch = load_csv("cross-hardware-llm.csv")
    tt = load_csv("tenstorrent-blackhole-llm.csv")
    tt_tasks = load_csv("tenstorrent-blackhole-tasks.csv")
    dx = load_csv("deepx-dx-m1-open-runtime.csv")
    qc = load_csv("qualcomm-qcs6490.csv")
    mla_open = load_csv("mobilint-mla100.csv")
    mla_off = load_csv("mobilint-mla100-official.csv")

    for dark in (False, True):
        render_chart_1_cross_hardware(ch, tt, dx, qc, dark)
        render_chart_2_bandwidth_efficiency(ch, dx, qc, dark)
        render_chart_3_blackhole_scaling_energy(tt, dark)
        render_chart_4_edge_npus(dx, qc, dark)
        render_chart_5_dx_m1_runtime_comparison(dx, dark)
        render_chart_6_mla100_runtime_comparison(mla_open, mla_off, dark)
        render_chart_7_mla100_catalog_energy(mla_open, mla_off, dark)
        render_chart_8_npu_only_llm_by_model(tt, mla_open, mla_off, dx, qc, dark)
        render_chart_9_npu_only_edge_llm_by_model(mla_open, mla_off, dx, qc, dark)
        render_chart_10_npu_only_vision_speech_by_model(tt_tasks, mla_off, dx, qc, dark)

    written = sorted(OUT.glob("*.png"))
    print(f"Rendered {len(written)} charts into {OUT}:")
    for p in written:
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
