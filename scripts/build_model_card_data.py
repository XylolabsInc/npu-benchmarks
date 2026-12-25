#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build data/model-card-*.csv from the tables in public Xylolabs Hugging Face model cards.

Every row is a number printed in a card table (README.md or BENCHMARKS.md). A row pins the
card by repo id, file name and the file's SHA-256 (``card_sha256``); the revision in ``source``
is the one the build read. Our releases squash Hub history, so that revision can disappear;
the checker then compares the SHA-256 of the card on ``main`` instead. Rows for third-party quants, reference models (BF16/FP32), withheld candidates,
per-prompt outputs, file sizes and checksums are left out. Run check_model_card_data.py
to confirm that every value still appears on its source line.

    python3 scripts/build_model_card_data.py --cache /tmp/npu-benchmarks-cards
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import html
import json
import os
import re
import sys
import urllib.error
import urllib.request

# ------------------------------------------------------------------ text helpers

def strip_md(s):
    s = s.replace("\\|", "│")
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"<br\s*/?>", " ", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("**", "").replace("`", "").replace("\\*", "*").replace("\\_", "_").replace("\\<", "<").replace("\\>", ">")
    s = re.sub(r"(?<![\w])__|__(?![\w])", "", s)
    s = html.unescape(s).replace("│", "|").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def blank(m):
    return "\n" * m.group(0).count("\n")


def clean_doc(text):
    text = re.sub(r"\A---\n.*?\n---\n", blank, text, count=1, flags=re.S)
    text = re.sub(r"<!-- verbatim -->.*?<!-- /verbatim -->", blank, text, flags=re.S)
    text = re.sub(r"<!--.*?-->", blank, text, flags=re.S)
    text = re.sub(r"^```.*?^```", blank, text, flags=re.S | re.M)
    return text


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [p.strip() for p in re.split(r"(?<!\\)\|", line)]


# Sections that hold conditions, layouts, files or upstream text rather than measurements.
SKIP_SECTION = re.compile(
    r"condition|setup|hardware and|^hardware$|which file|fits? in memory|hardware fit|hardware scenarios$|precision map|"
    r"^precision( and| layout|$)|tensor[- ]class|tensor type|layout|calibration|checksum|^files?\b|^weights|weight coverage|"
    r"graph breakdown|graphs and|^graphs|provenance|reference and evaluation|method|integrity|pack details|"
    r"shard|size comparison|where the time goes|how the weights|routed expert plan|architecture|model overview|"
    r"specification|technical summary|usage|license|trademark|how to run|quickstart|slowstart|download|model files|"
    r"citation|upstream|original model|introduction|highlights|best practices|model summary|intended use|"
    r"receipts|versions|changelog|updates|exports?$|moved from the readme|sidecars|family|lossless components|"
    r"operator split|^configuration$|^curves$|^charts$|^notes$|summary notes|source data|evaluation setup|"
    r"pack layout|^quantization$|quantization summary|^quantizations$|variants$",
    re.I,
)
UPSTREAM_SECTION = re.compile(r"benchmark results|^evaluation results|model performance|^performance on|leaderboard", re.I)

MS_PER_TOKEN = r"ms/tok(?:en)?|ms per (?:output )?token"
KNOWN_UNITS = rf"kHz|Hz|B(?=\s|$|\))|img/min|img/s|images/min|J/img|s/img|s/step|it/s|tok/s|tokens?/s|tokens per second|tok/sec|t/s|{MS_PER_TOKEN}|ms|s|sec|W|J/tok(?:en)?|mJ/tok|%|GiB|MiB|GB|MB|KB|FPS|fps|x|×|C|°C|dB"
UNIT_AFTER = re.compile(r"^\s*(" + KNOWN_UNITS + r")(?![\w/])", re.I)
NUM_RE = re.compile(r"(?<![\w.\-/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w.]*[A-DF-Za-df-z_])")
_INT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
FRAC_RE = re.compile(r"(?<![\w.\-/+,])(" + _INT + r"(?:\+\d+)?/" + _INT + r"(?:\s*\+\s*\d+/\d+)*)(?![\d.]|,\d)")


def mask(s):
    """Blank out digits that are part of names, sizes, versions or hashes so only measured values remain."""
    pats = [
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\bv?\d+\.\d+\.\d+(?:[\w.-]*)",
        r"\b[0-9a-f]{7,40}\b(?=[^\w]|$)",
        r"[A-Za-z][A-Za-z_+]*[-_.]?\d[\w.\-]*",
        r"\d+(?:\.\d+)?-(?:[A-Za-z][\w]*)",
        r"\d+\s*[x×]\s*\d+(?![\d.])",
        r"[#@]\d+",
        r"\d+(?:\.\d+)?(?=[A-Za-z])(?!(?:" + KNOWN_UNITS + r")(?![\w]))[A-Za-z]+",
        r"\(\s*n\s*=\s*\d[\d,]*\s*\)",
        r"\b[A-Za-z_]+\s*=\s*\d[\d.,]*",
    ]
    out = s
    for p in pats:
        if p.startswith(r"\b[0-9a-f]"):
            out = re.sub(p, lambda m: " " * len(m.group(0)) if re.search(r"[a-f]", m.group(0)) and re.search(r"\d", m.group(0)) else m.group(0), out)
        else:
            out = re.sub(p, lambda m: re.sub(r"\d", "_", m.group(0)), out)
    return out


def split_top(s, seps):
    for sep in seps:
        parts, depth, cur, i = [], 0, "", 0
        while i < len(s):
            ch = s[i]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            if depth == 0 and s.startswith(sep, i):
                parts.append(cur)
                cur = ""
                i += len(sep)
                continue
            cur += ch
            i += 1
        parts.append(cur)
        if len(parts) > 1:
            return [p.strip() for p in parts]
    return [s.strip()]


def norm_unit(u):
    lu = (u or "").strip().lower()
    if re.fullmatch(MS_PER_TOKEN, lu):
        return "ms/tok"
    table = {"hz": "Hz", "khz": "kHz", "img/min": "img/min", "images/min": "img/min", "img/s": "img/s", "j/img": "J/img", "s/img": "s/img",
             "s/step": "s/step", "it/s": "it/s", "tok/s": "tok/s", "token/s": "tok/s", "tokens/s": "tok/s", "tokens per second": "tok/s", "tok/sec": "tok/s",
             "t/s": "tok/s", "j/tok": "J/tok", "j/token": "J/tok",
             "mj/tok": "mJ/tok", "fps": "FPS", "sec": "s", "s": "s", "ms": "ms", "w": "W", "×": "x", "x": "x",
             "°c": "C", "c": "C", "%": "%", "gib": "GiB", "mib": "MiB", "gb": "GB", "mb": "MB", "kb": "KB", "db": "dB"}
    return table.get(lu, u or "")


HEADER_UNIT = re.compile(rf"\((img/min|img/s|J/img|s/img|s/step|it/s|%|{MS_PER_TOKEN}|ms|s|W|J/tok(?:en)?|tok/s|tokens/s|tokens per second|GB|GiB|MB|MiB|FPS|fps|Hz|dB|x)\)", re.I)


def header_unit(h):
    m = HEADER_UNIT.search(h)
    if m:
        return norm_unit(m.group(1))
    m = re.search(rf"\b(tok/s|{MS_PER_TOKEN}|ms|s|J/tok|W|MB|GB|GiB|MiB)\s*$", h)
    return norm_unit(m.group(1)) if m else ""


# ------------------------------------------------------------------ metric classification

NOT_METRIC = re.compile(
    r"\b(size|bytes|sha|checksum|bpw|bits per weight|layers?|shards?|graphs?|nodes|params?|parameters|vocab|"
    r"temp|temperature|duty|load|loaded|rows|blocks?|chunks|count|steps|date|commit|revision|seed|batch|"
    r"groups?|experts?|dims?|heads?|files?|clips|threads|cores?|ratio|fold|speedup|relative|calls|"
    r"isl|osl|users|items (?:kept|lost)|lost|kept|regressions?|broken|gpu weights|routed shards|total weights|"
    r"prompt -> gen|tokens$|samples$|questions$|n$|headroom|disposition|subgraphs|interval|bpw|×|vs stock|/ ?stock)\b",
    re.I,
)

REF_LABEL = re.compile(r"^\s*(fp32|bf16|fp16|f16|f32|pytorch|torch|hf|hugging ?face|transformers|reference|ref|base|"
                       r"upstream|teacher|original|unquantized|native|stock|vendor|q4_k_m|whisper\.cpp|llama\.cpp|cpu fp32)\b", re.I)


UNIT_FOR = {"kl": ("",), "decision_kl": ("",), "top1": ("%", ""), "top5": ("%", ""), "ppl": ("",), "mmlu": ("%", ""),
            "mmlu_retention": ("%", ""), "retention": ("%", ""), "cosine": ("",), "pcc": ("",),
            "wer": ("%", ""), "cer": ("%", ""), "decode_tok_s": ("tok/s", ""), "prefill_tok_s": ("tok/s", ""),
            "spec_decode_tok_s": ("tok/s", ""), "power_w": ("W", ""), "energy_j_per_tok": ("J/tok", "mJ/tok", ""),
            "ttft": ("ms", "s"), "tpot": ("ms", "ms/tok"), "latency": ("ms", "ms/tok", "s", "s/img", "s/step"), "prefill_time": ("ms", "s"),
            "memory": ("GiB", "MiB", "GB", "MB"), "fps": ("FPS", ""), "rtf": ("",), "spec_acceptance": ("%", ""),
            "throughput": ("img/min", "img/s", "it/s"), "energy_j_per_image": ("J/img",),
            "answer_check": ("", "%"), "chrf": ("",), "rate_hz": ("Hz",), "eval_score": ("", "%"), "chinese_char_replies": ("%",), "retrieval": ("", "%"), "fidelity": ("", "dB", "%")}


def unit_ok(cls, unit):
    return bool(cls) and unit in UNIT_FOR.get(cls[0], (unit,))


# Share of a model's Korean replies that contain Chinese characters. The table names the benchmark whose questions were asked ("KoBALT-700"), so without
# its own metric and label a share of 0.3 % reads like a benchmark score of 0.3 %. Only the column or the table's own heading decides: a table in a
# subsection may hold accuracy.
CHINESE_CHARS = re.compile(r"\bcjk\b|chinese characters?|output purity|language mixing", re.I)
CHINESE_LABEL = "replies with Chinese characters (lower is better)"


def chinese_char_label(label):
    base = re.sub(r"\s*\b(?:cjk|chinese characters?)\b.*$", "", label, flags=re.I).strip(" ,:;(-↓")
    return f"{base}: {CHINESE_LABEL}" if base else CHINESE_LABEL


MEM_WORDS = r"npu dram|dram|rss|resident|peak mem|memory|vram|footprint|device mem|host mem|weights? in|ram\b|npu graphs|lpddr"


def classify(label, unit=""):
    l = label.lower()
    u = unit
    if u == "B" or u == "kHz":
        return None
    if u == "Hz":
        return ("rate_hz", "performance")
    if u in ("GiB", "MiB", "GB", "MB", "KB"):
        return ("memory", "performance") if re.search(MEM_WORDS, l) else None
    if u == "W":
        return ("power_w", "performance") if not re.search(r"\btdp\b|limit|cap\b", l) else None
    if u in ("J/tok", "mJ/tok"):
        return ("energy_j_per_tok", "performance")
    if u == "FPS":
        return ("fps", "performance")
    if u in ("img/min", "img/s", "it/s"):
        return ("throughput", "performance")
    if u == "J/img":
        return ("energy_j_per_image", "performance")
    if u in ("s/img", "s/step"):
        return ("latency", "performance")
    if u == "tok/s":
        if re.search(r"dflash|\bmtp\b|speculative|drafter|draft|spec\b", l) and not re.search(r"plain|--spec 0", l):
            return ("spec_decode_tok_s", "performance")
        if re.search(r"prefill|\bpp\d*\b|prompt processing|prompt eval", l) and not re.search(r"decode|\btg\d", l):
            return ("prefill_tok_s", "performance")
        return ("decode_tok_s", "performance")
    if u in ("ms", "s", "ms/tok"):
        if re.search(r"^audio\b(?!.*(?:encoder|tower|wall|latency|time|first))|audio length|duration|seconds of audio|khz audio|"
                     r"clip length|utterance length|\bof audio\b", l):
            return None
        if re.search(r"\bswap\b", l):  # "swap after first token, 3.2 s" is the time of the swap
            return None
        if re.search(r"ttft|first token|time to first", l):
            return ("ttft", "performance")
        if re.search(r"\bnpu\b|host|firmware|\bfw\b|dispatch|overhead|outside|\bcalls?\b|\bhead\b|\bbody\b|breakdown", l):
            return ("latency", "performance")
        if re.search(r"tpot|ms/tok|ms per token|per[- ]token|per tok|\bitl\b", l) or u == "ms/tok":
            return ("tpot", "performance")
        if re.search(r"prefill|\bpp\d*\b|prompt", l):
            return ("prefill_time", "performance")
        if re.search(r"load|compile|startup|boot", l):
            return None
        return ("latency", "performance")
    if re.search(r"\b(mode|stack|driver)\b", l) and not re.search(r"tok/s|\(ms\)|\(w\)", l):
        return None
    if NOT_METRIC.search(l) and not re.search(r"\bkl\b|top-?[15]|ppl|perplexity|wer|cer|mmlu|cos|pcc|rel-?l2|tok/s|decode|prefill|ttft|power|energy|answer|check|fps|rtf|latency|greedy", l):
        return None
    if re.search(r"\bwins?\b|\bgain\b|improvement|advantage|margin|\bdelta\b|\bdiff|difference|ratio|/ ?stock|× ?stock|x stock|vs stock|relative|fold|\blost\b|regress|broken|gained|\bties?\b|delta vs|headroom", l):
        return None
    if re.search(r"decision kl|decision mean kl", l):
        return ("decision_kl", "accuracy")
    if re.search(r"\bkl\b|kld|kl[- ]div|\bkl\b", l) or re.search(r"(^|\s)kl($|\s|\()", l):
        if u == "%":
            return ("top1", "accuracy")
        return ("kl", "accuracy")
    if re.search(r"top-?5|top5", l):
        return ("top5", "accuracy")
    if re.search(r"top-?1|top1|argmax|same[- ]top|token agreement|\bagreement\b|top-1 match", l):
        return ("top1", "accuracy")
    if re.search(r"\bppl\b|perplexity", l):
        return ("ppl", "accuracy")
    if re.search(r"\bleak\b", l):
        return ("eval_score", "accuracy")
    if re.search(r"(?<!k)mmlu", l):
        if re.search(r"retention|retain|% of|of bf16|vs bf16 \(%\)|/ ?bf16", l):
            return ("mmlu_retention", "accuracy")
        return ("mmlu", "accuracy")
    if re.search(r"retention|retained", l):
        return ("retention", "accuracy")
    if re.search(r"\bpcc\b", l):
        return ("pcc", "accuracy")
    if re.search(r"\bcos(ine)?\b|cos sim", l):
        return ("cosine", "accuracy")
    if re.search(r"\bwer\b|\bword error rate\b|\bwer_pct\b", l) or (l == "word errors" and u == "%"):
        return ("wer", "accuracy")
    if re.search(r"\bcer\b|\bcharacter error rate\b|^wrong characters\b", l):
        return ("cer", "accuracy")
    if re.search(r"ndcg|recall@|\br@\d+|mrr|map@|hit@|maxsim", l):
        return ("retrieval", "accuracy")
    if re.search(r"chrf", l):
        return ("chrf", "accuracy")
    if re.search(r"auc|pearson|spearman|rel-?l2|mase|prob delta|similarity (?:matrix )?error|rmse|\bmae\b|\bmse\b|max[_ ]abs|psnr|ssim|lpips|\bsnr\b|\(db\)|clip score|\bfid\b|bleu|chrf|rouge|\bf1\b|"
                 r"exact match|pass@|rel[- ]ln|prob gap|prob mae|max err|error vs", l) or u == "dB":
        return ("fidelity", "accuracy")
    if re.search(r"ifeval|\bifbench\b|\blcb\b|\bhle\b|\bbfcl\b|\bmmmu\b|\bhmmt\b|automationbench|kobalt|click\b|hrm8k|aime|livecodebench|mbpp|gsm8k|humaneval|csat|libero|\bleak\b|gpqa|math-?500|"
                 r"arc-?[ce]|hellaswag|winogrande|truthfulqa|bbh|mgsm|kmmlu|hae-?rae|success rate|\bscore\b|benchmark", l) and u in ("%", ""):
        return ("eval_score", "accuracy")
    if re.search(r"answer|\bans\d*\b|greedy check|\bqa\b|correct|prompt check|text check|question check|pass rate|passed|"
                 r"decision agree|same[- ]answer|sanity|success|csat|gsm8k|humaneval|ifeval|aime|livecodebench|mbpp|"
                 r"click|kobalt|hrm8k|\bscore\b|libero|greedy \d+ vs|greedy match|parity|\d+-q check|valid svg|joint-head|"
                 r"multimodal top|accuracy|\bacc\b", l):
        if re.search(r"tok/s|decode|prefill|\bms\b", l):
            pass
        else:
            return ("answer_check", "accuracy")
    # performance
    if re.search(r"energy|j/tok|j/token", l) or u in ("J/tok", "mJ/tok"):
        return ("energy_j_per_tok", "performance")
    if re.search(r"power|\bwatts?\b|board w|card w|\(w\)|^w$", l) or u == "W":
        return ("power_w", "performance")
    if re.search(r"ttft|first token|time to first", l):
        return ("ttft", "performance") if u in ("ms", "s", "") else None
    if re.search(r"tpot|ms/tok|ms per token|per[- ]token|per tok|\bitl\b", l) or u == "ms/tok":
        if re.search(r"\bnpu\b|host|firmware|\bfw\b|dispatch|overhead|outside|\bcalls?\b|\bhead\b|\bbody\b", l):
            return ("latency", "performance")
        return ("tpot", "performance")
    if re.search(r"\brtf\b|real[- ]time factor|rtfx", l):
        return ("rtf", "performance")
    if re.search(r"\bfps\b|frames?/s|img/s|images?/s|it/s|async", l) or u == "FPS":
        return ("fps", "performance")
    if re.search(r"accept", l):
        return ("spec_acceptance", "performance")
    if re.search(r"dflash|\bmtp\b|speculative|drafter|draft", l):
        return ("spec_decode_tok_s", "performance") if u in ("tok/s", "") else None
    if re.search(r"prefill|\bpp\d*\b|prompt processing|prompt eval|\bprompt\b", l) and not re.fullmatch(r"prompts?( set| name| id)?", l.strip()):
        if u in ("ms", "s"):
            return ("prefill_time", "performance")
        return ("prefill_tok_s", "performance")
    if re.search(r"decode|\btg\d*\b|\bd\d+\b|generation|tok/s|tokens/s|tokens per second|throughput|steady|sustained|plain|speed|t/s", l) or u == "tok/s":
        if u in ("ms",):
            return ("tpot", "performance")
        return ("decode_tok_s", "performance")
    if re.search(r"latency|wall|e2e|end-to-end|time|encoder|transcription|inference|\(ms\)|\(s\)", l) or u in ("ms", "s"):
        return ("latency", "performance")
    if re.search(r"npu dram|dram|rss|resident|peak mem|memory|vram|footprint", l) and u in ("GiB", "MiB", "GB", "MB", ""):
        return ("memory", "performance")
    return None


DATASETS = [
    (r"wikitext-?2|\bwiki\b|wiki[ -]", "WikiText-2"),
    # The prose held-out corpus only, not held-out images, frames, SVG or code sets.
    (r"held[- ]?out(?![- ](?:svg|code|images?|frames?|clips?|episodes?|sets?|splits?|questions?|prompts?|kia|ev6|samples?|tasks?|items?|pairs?|chat|decisions?|korean|\w+ (?:images?|decisions?|questions?|items?)))|\bheld\b(?!-)", "held-out text"),
    (r"\bchat\b", "chat"),
    (r"kmmlu-pro", "KMMLU-Pro"),  # Korean exams, not a translation of MMLU
    (r"kmmlu", "KMMLU"),
    (r"(?<!k)mmlu-pro", "MMLU-Pro"),
    (r"(?<!k)mmlu", "MMLU"),
    (r"librispeech|test-clean", "LibriSpeech"),
    (r"fleurs", "FLEURS"),
    (r"kspon", "KsponSpeech"),
    (r"common ?voice", "Common Voice"),
    (r"scifact", "SciFact"),
    (r"csat|수능", "CSAT"),
    (r"gsm8k", "GSM8K"),
    (r"humaneval", "HumanEval"),
    (r"libero", "LIBERO"),
    (r"\bc4\b", "C4"),
    (r"imagenet", "ImageNet"),
    (r"\bcoco\b", "COCO"),
]


def find_dataset(*texts):
    for t in texts:
        if not t:
            continue
        best = None
        for rx, name in DATASETS:
            m = re.search(rx, t, re.I)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), name)
        if best:
            return best[1]
    return ""


_REF_LEAD = (r"(?:\bvs\.?|\bversus|\bagainst|\bto|\brelative to|\bcompared (?:to|with)|\bfrom)\s+(?:an?\s+|the\s+)?"
             r"(?:(?:same-model|local|full|exact|full-gpu|native)\s+)*"
             r"(?:pytorch\s+|torch\s+|hf\s+|hugging face\s+(?:transformers\s+)?|transformers\s+|cpu\s+|mlx\s+|gguf\s+)?")


def _ref_rx(p):
    """'vs BF16', 'BF16 reference', 'with BF16 as the reference', 'BF16 is the KL reference', 'reference weights were BF16'."""
    return (_REF_LEAD + r"(?:" + p + r")\b"
            r"|\b(?:" + p + r")\s+(?:reference|baseline|teacher|logits|checkpoint|gguf)"
            r"|\bwith\s+(?:the\s+)?(?:(?:same-model|native|exact|full-gpu)\s+)?(?:" + p + r")(?:\s+\w+)?\s+as\s+(?:the\s+)?(?:kl\s+)?reference"
            r"|\b(?:" + p + r")(?:\s+\w+)?\s+(?:is|was)\s+the\s+(?:kl\s+|logit\s+|accuracy\s+)?reference"
            r"|\breference(?:\s+\w+)?\s+(?:is|was|were)\s+(?:the\s+)?(?:(?:native|exact|full-gpu)\s+)?(?:" + p + r")\b"
            r"|\bcompare[sd]?\b[^.]{0,40}?\bwith\s+(?:the\s+)?(?:" + p + r")\b"
            r"|\bagainst\s+[\w.]+-(?:" + p + r")\b"
            r"|\breference logits?:?[^.]{0,60}?\b(?:" + p + r")\b(?!-)"
            r"|\bself-kl on (?:" + p + r")\b")


REFS = [
    (_ref_rx(r"fp32|float32|f32"), "FP32"),
    (_ref_rx(r"bf16|bfloat16"), "BF16"),
    (_ref_rx(r"fp16|float16"), "FP16"),
    (_REF_LEAD + r"upstream\b|\bupstream (?:weights|reference|checkpoint)", "upstream weights"),
]


UPSTREAM_REF = re.compile(r"(?:against|vs\.?|to|reference:?|converted from)\s+(?:the\s+)?(?:upstream\s+)?(?!(?:fp32|bf16|fp16|f32|f16)/)[A-Za-z0-9-]+/[A-Za-z0-9._-]+", re.I)
FLOAT_PRECISION = r"fp32|float32|f32|bf16|bfloat16|fp16|float16|f16"
ALTERNATIVE_REFS = re.compile(rf"\b(?:{FLOAT_PRECISION})\s*/\s*(?:hf\s+|pytorch\s+)?(?:{FLOAT_PRECISION})\b", re.I)
COMPOUND_REF = re.compile(
    r"\bbf16(?:\s+dense)?\s*(?:\+|and)\s*(?:(?:native|ocp)\s+)*(?:mxfp[48]|fp8)\b"
    r"|\b(?:mxfp[48]|fp8)\s*(?:\+|and)\s*(?:dense\s+)?bf16\b"
    r"|\b(?:mxfp[48]|fp8)\b[^.;:]{0,80}\b(?:dequantized|unpacked|cast|converted)\s+(?:to|as|into)\s+bf16\b",
    re.I,
)


def find_ref(*texts):
    """Reference precision from 'vs BF16'-style phrasing; blank when a text names two references."""
    for t in texts:
        if not t:
            continue
        if ALTERNATIVE_REFS.search(t) or COMPOUND_REF.search(t):
            return ""
        if UPSTREAM_REF.search(t):
            return "upstream weights"
        found = {name for rx, name in REFS if re.search(rx, t, re.I)}
        if len(found) == 1:
            return next(iter(found))
        if len(found) > 1:
            return ""
    return ""


SAMPLES_RE = re.compile(r"(?<![\w.\-])(\d[\d,]*)\s*[- ]?(tok(?:en)?s?|rows?|questions?|qs|items?|clips?|prompts?|samples?|positions?|frames?|"
                        r"episodes?|utterances?|images?|segments?|chunks?)\b", re.I)
SAMPLE_UNITS = {"tok": "tokens", "toks": "tokens", "token": "tokens", "qs": "questions", "row": "rows", "question": "questions",
                "item": "items", "clip": "clips", "prompt": "prompts", "sample": "samples", "position": "positions",
                "frame": "frames", "episode": "episodes", "utterance": "utterances", "image": "images",
                "segment": "segments", "chunk": "chunks"}


PRODUCT_RE = re.compile(r"(?<![\w.\-])(\d[\d,]*)\s*[×x]\s*(\d[\d,]*)[- ]?(tok(?:en)?s?|chunks?|rows?|windows?)\b", re.I)


def find_samples(*texts):
    for t in texts:
        if not t:
            continue
        pm = PRODUCT_RE.search(t)
        if pm:
            u = pm.group(3).lower()
            return f"{pm.group(1)} × {pm.group(2)} {SAMPLE_UNITS.get(u, u if u.endswith('s') else u + 's')}"
        # "512-token chunks" or "a 128-token prompt" give a length, not a sample count.
        m = next((x for x in SAMPLES_RE.finditer(t)
                  if not re.search(r"\d\s*[×x]\s*$", t[:x.start()]) and not re.match(r"[- ]?(?:token|tok)\b", t[x.start(2) - 1:x.end(2)], re.I)
                  or not re.match(r"\s+(?:chunks?|windows?|contexts?|prompts?|sequences?|blocks?|segments?|context)\b", t[x.end():], re.I)), None)
        if m:
            unit = m.group(2).lower()
            unit = SAMPLE_UNITS.get(unit, unit)
            return f"{m.group(1)} {unit}"
    return ""


TARGET_HW = {
    "deepx-dx-m1": "DEEPX DX-M1",
    "mobilint-aries": "Mobilint MLA100",
    "qc-npu": "QCS6490 DragonWing",
    "tenstorrent-tensix": "Tenstorrent Blackhole p300c",
}


COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "eight": 8, "single": 1}
COUNT = r"\d+|" + "|".join(COUNT_WORDS)
DEVICES = [
    (r"dgx spark|\bgb10\b", "NVIDIA GB10"),
    (r"\bh200\b", "NVIDIA H200"),
    (r"\bh100\b", "NVIDIA H100"),
    (r"\bb300\b", "NVIDIA B300"),
    (r"\bb200\b", "NVIDIA B200"),
    (r"rtx ?pro ?6000|sm_?120", "NVIDIA RTX PRO 6000"),
]


def device_with_count(text):
    """'2x NVIDIA H200', 'on 4x NVIDIA H200 SXM', 'NVIDIA GB10' -> ('2× NVIDIA H200', name); None if 0 or 2+ devices."""
    found = {}
    for rx, name in DEVICES:
        for m in re.finditer(rx, text, re.I):
            pre = text[max(0, m.start() - 16):m.start()]
            cm = re.search(r"(\d+|one|two|three|four|eight|single)\s*(?:x|×|-way)?\s*(?:nvidia\s+)?$", pre, re.I)
            n = cm.group(1).lower() if cm else None
            n = COUNT_WORDS.get(n, n) if n else None
            found.setdefault(name, set()).add(int(n) if n else None)
    if len(found) != 1:
        return None
    name, counts = next(iter(found.items()))
    counts.discard(None)
    return (f"{counts.pop()}× {name}" if len(counts) == 1 else name), name


def chips_from(text):
    m = re.search(rf"\bchips?\s*(\d+)\b(?!\s*(?:,|and\b))|\b(\d+)\s*\(tp\d\)|"
                  rf"\b(\d+)\s*(?:x|×)\s*(?:blackhole\s+)?p300c\b|\b({COUNT})(?:-|\s+)chips?\b", text, re.I)
    if not m:
        return None
    n = next(g for g in m.groups() if g)
    return COUNT_WORDS.get(n.lower(), None) if not n.isdigit() else int(n)


def chips_from_hardware_note(after, variant):
    for line in after.splitlines():
        note = strip_md(line).lstrip("-* ")
        if not re.match(r"hardware:|TT-QuietBox 2 \(", note, re.I):  # cards may drop the label
            continue
        counts = {chips_from(m["chips"]) for m in re.finditer(
            rf"\b(?P<folder>[\w.-]+)/\s+on\s+(?P<chips>(?:{COUNT})\s+chips?)\b", note, re.I
        ) if re.search(rf"(?<![\w.-]){re.escape(m['folder'])}(?:-packed)?(?![\w.-])", variant, re.I)}
        if not counts:
            counts = {chips_from(m[1]) for m in re.finditer(rf"\beach folder ran on ((?:{COUNT})\s+chips?)\b", note, re.I)}
        if len(counts) == 1:
            return counts.pop()
    return None


def hardware_for(target, hardware, variant, label, after):
    """Read explicit chip counts from the row or a hardware note that names its build."""
    row_texts = (hardware, variant, label)
    if target == "tenstorrent-tensix":
        joined = " · ".join(t for t in row_texts if t)
        n = chips_from(joined)
        tp = re.search(r"\btp(\d+)(?:\+ep\d+)?\b", joined, re.I)
        if tp and not n:
            n = int(tp.group(1))
        if not n:
            n = chips_from_hardware_note(after, variant)
        if not n:
            return "Tenstorrent Blackhole p300c"
        return f"{n}× Tenstorrent Blackhole p300c" + (f" ({tp.group(0).upper()})" if tp else "")
    if target in TARGET_HW:
        return TARGET_HW[target]
    if target == "coreml":
        return f"Apple {hardware}" if hardware in ("Neural Engine", "GPU", "CPU") else ""
    for t in row_texts:
        d = device_with_count(t) if t else None
        if d:
            return d[0]
    return ""





# ------------------------------------------------------------------ row filtering

REF_ROW = re.compile(
    r"^(bf16|fp16|fp32|f16|f32|bfloat16|float16|float32|pytorch|torch|hf\b|hugging ?face|transformers|reference|"
    r"base\b|original|native|upstream|teacher|full[- ]precision|unquantized|source|cpu fp32|cpu reference|vendor|stock)|"
    r"\b(reference|baseline)\b|\(bf16\)|\bbf16 (?:gguf|reference|baseline)",
    re.I,
)
RIVAL_ROW = re.compile(
    r"unsloth|bartowski|mradermacher|lmstudio|mlx-community|byteshape|nace-ai|ggml-org|atomicchat|abiray|"
    r"\bstock\b|vendor|official|\brtn\b|llama\.cpp|whisper\.cpp|deepx v\d|deepx's|deepx dx-m1 llm software|dx-rt|qbruntime|^mobilint/|community|jesdga|"
    r"florian|redhat|neuralmagic|nvidia/|modelopt|intel/|autoround|gptqmodel|sglang|vllm|ollama|\bbefore\b|previous|"
    r"old pack|prior release|superseded|third[- ]party|rival|competitor|\bq4_k_m \(|tencent|\bpublished by\b",
    re.I,
)
OURS_ROW = re.compile(r"xylolabs|this pack|this repo|this model|this release|\bours\b", re.I)
DETAIL_COL0 = re.compile(
    r"^(item|prompt|prompt id|question|test case|sample|clip|clip id|utterance|image id|thinking item|logit prompt|"
    r"held-out image|text|shard|layer group|module|module group|tensor class|tensor|subsystem|seed|pair|path|"
    r"file or output|output|part|codename|model codename|sidecar|features|log-mel|weights \(host|prompt feed|"
    r"input|one \d|modality|category|subject|width|candidate|precision arm|regime|layer|"
    r"example|case|query|image|audio|video|episode|frame|chunk|block|graph|kernel|op|operator)\b",
    re.I,
)
VERTICAL_COL0 = re.compile(r"^(metric|measurement|property|benchmark|stage / metric|dataset / metric|metric \(|"
                           r"specification|quantity|statistic|stat|test|dataset)\b|^$", re.I)
VALUE_HDR = re.compile(r"^(value|values|result|results|measured|ours|xylolabs|this pack|this repo|this model|live|"
                       r"on-device|npu|after|now|current|dx-m1|mla100)\b", re.I)
LABEL_HDR = re.compile(
    r"^(quant|folder|provider|hardware|build|variant|configuration|config|file|checkpoint|quantizer|mode|stack|pack|"
    r"memory|task|profile|bundle|release|model|tier|benchmark set|ours|precision|variant / test|system|format|"
    r"drafter|preset|encoder|quantization|weights|model / build|runtime|rung|chips|driver|target|formats|"
    r"routed experts|notes|prefill mode|binary|engine|backend|device|accelerator|platform|kernels?|tp|setting|"
    r"repo / file|repo|source|method|recipe|dtype|scheme|layout|runner|date|status|result|rule 7|rule7|fit|"
    r"unified memory|context|split|corpus|set|text|language|lang|dataset|benchmark|task / dataset|track|"
    r"precision / mode|test|scenario|workload|batch|users|isl|osl|variant / folder|folder / chips|prompt -> gen|"
    r"tokens|prompt -> generated|in -> out|component|resolution|steps|arm|row|prompt|prompt set|k|width|dxnn|topology|input)\b",
    re.I,
)
PROVIDER_HDR = re.compile(r"^(provider|quantizer|source|publisher|author|repo|repository)\b", re.I)
VARIANT_SKIP_HDR = re.compile(r"^(formats|precision|notes|routed experts|status|result|rule ?7|fit|date|runner|"
                              r"unified memory|binary|driver|recipe|scheme|layout|dtype|method)$", re.I)
def is_compare_header(h):
    hl = h.lower().strip()
    if re.search(r"\b(this|ours|xylolabs)\b", hl):
        return False
    if re.match(r"^(against|minus|vs\.?|versus|compared|gap)\b", hl):
        return True
    if re.search(r"\bstock\b|vendor|dx-rt|qbruntime|whisper\.cpp|llama\.cpp|deepx v\d|published", hl):
        return True
    return bool(re.match(r"^(q\d_k\w*|q8_0|q4_0|iq\d\w*|gguf|bf16|fp16|fp32|f16|pytorch|hf|transformers|reference|ref)\b", hl))


COMPARE_HDR_UNUSED = re.compile(r"(?:^|\b)(?:q\d_k(?:_[sml])?|q8_0|q4_0|iq\d\w*|gguf|bf16|fp16|fp32|f16|whisper\.cpp|llama\.cpp|"
                         r"vendor|stock|dx-rt|qbruntime|against|minus)\b(?!.*\b(?:this|ours|xylolabs)\b)", re.I)
FORMAT_WORDS = {
    "bf16": r"\bbf16\b",
    "gguf": r"\bgguf\b|\bq\d_k|\biq\d|\bq8_0\b|\bq4_0\b|\bud-",
    "mlx": r"\bmlx\b",
    "nvfp4": r"nvfp4",
    "exl3": r"\bexl3\b",
    "coreml": r"\bcore ?ml\b",
    "tenstorrent-tensix": r"tensix|\bbfp[48]\b|bfloat[48]_b",
    "sushi-stq": r"\bstq\b|sushi[- ]stq",
    "sushi": r"\bsushi\b(?![- ]stq)",
    "strata": r"strata",
    "basalt": r"basalt",
    "gsq-rco": r"gsq-rco",
}


# ------------------------------------------------------------------ value parsing

RANGE_RE = re.compile(r"^\s*(\d[\d,]*(?:\.\d+)?)\s*[-–]\s*(\d[\d,]*(?:\.\d+)?)\s*(" + KNOWN_UNITS + r")?\s*$", re.I)


def find_values(text):
    """Return a list of (start, end, value, unit, is_fraction) over the unmasked text."""
    rm = RANGE_RE.match(text)
    if rm and float(rm.group(1).replace(",", "")) < float(rm.group(2).replace(",", "")):
        return [(rm.start(1), rm.end(), f"{rm.group(1).replace(',', '')}-{rm.group(2).replace(',', '')}", norm_unit(rm.group(3) or ""), False)], text
    m_text = mask(text)
    vals = []
    taken = []
    for m in FRAC_RE.finditer(m_text):
        frac = re.sub(r"\s+", "", m.group(1)).replace(",", "")
        frac = re.sub(r"/(\d+)\+", r"/\1 + ", frac)
        vals.append((m.start(), m.end(), frac, "", True))
        taken.append((m.start(), m.end()))
    for m in NUM_RE.finditer(m_text):
        if any(a <= m.start() < b for a, b in taken):
            continue
        um = UNIT_AFTER.match(m_text[m.end():])
        unit = norm_unit(um.group(1)) if um else ""
        end = m.end() + (um.end() if um else 0)
        vals.append((m.start(), end, m.group(1).replace(",", ""), unit, False))
    vals.sort()
    return vals, m_text


def words_of(text):
    t = re.sub(r"(?<![\w@\-])\d[\d.,]*(?![\w\-])", " ", text)
    t = re.sub(r"\b(" + KNOWN_UNITS + r")(?![\w])", " ", t, flags=re.I)
    t = re.sub(r"[()\[\]:=,;%]", " ", t)
    return re.sub(r"\s+", " ", t).strip(" -/+")


def sub_metric_label(hmain, sub):
    keys = r"\bKL\b|\bPPL\b|top-?1|\bWER\b|\bCER\b|cosine|tok/s|decode|prefill"
    if re.search(keys, hmain, re.I) and classify(sub):
        return re.sub(keys, sub, hmain, count=1, flags=re.I)
    return (hmain + " " + sub).strip()


# A name that stands for a benchmark of its own: in "CLIcK / KMMLU-Pro" the first name is no part of the second.
BENCHMARK_NAME = re.compile(r"(?i)^(?:super ?gpqa|gpqa|click|kobalt|haerae|hae-rae|kobest|k?mmlu|mmmu|csat|aime|hmmt|hle|math-?500|hrm8k|gsm8k|livecodebench|lcb|humaneval|mbpp|"
                            r"ifeval|ifbench|bfcl|automationbench|officeqa|aa-|c-eval|arc-|hellaswag|winogrande|truthfulqa|bbh|mgsm)")
STAT_WORD = re.compile(r"(?i)(min|max|med|median|mean|avg|average|p\d\d)")
# A word-only parenthesis right after a value qualifies it: "0.8918 (pooler)", "3.79 tok/s (EN)", "0.0087 (live)".
QUALIFIER_AFTER = re.compile(r"^\s*\(([A-Za-z][A-Za-z +/\-]{0,30})\)")


LIST_QUALIFIED = re.compile(r"(?P<pre>[A-Za-z][\w -]*?)?\s*(?P<list>\d[\d.]*(?:\s*/\s*\d[\d.]*){1,5})\s*\((?P<q>[A-Za-z][A-Za-z -]{0,20})\)")


def parse_cell(cell, header):
    """Yield (label, value, unit, is_fraction)."""
    c = re.sub(r"\b(\d+) of (\d+)\b", r"\1/\2", cell.strip())
    lm = LIST_QUALIFIED.search(c)
    if lm and not FRAC_RE.search(lm.group("list")):
        q = lm.group("q").strip()
        pre = (lm.group("pre") or "").strip()
        kw = re.search(r"cosine|\bKL\b|top-?1|\bPPL\b|\bPCC\b", c[:lm.start()], re.I)
        lab = pre if pre and classify(pre) else (kw.group(0) if kw else header)
        word = f"{q} map" if q.lower() == "deepstack" else q
        listed = [(f"{lab} ({word} {i})", v.strip(), "", False, "inline")
                  for i, v in enumerate(lm.group("list").split("/"), 1)]
        rest = (c[:lm.start()] + " " + c[lm.end():]).strip()
        rest = re.sub(r"^(?:and|,|;)\s+", "", rest)
        return listed + (parse_cell(rest, lab) if re.search(r"\d", rest) else [])
    if not re.search(r"\d", c) or re.fullmatch(r"[-—–?✓✗xX ]*", c):
        return []
    # header pieces
    hm = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", header)
    hmain, hparen = (hm.group(1), hm.group(2)) if hm else (header, "")
    hparts = split_top(header, (" / ",)) if " / " in re.sub(r"\([^()]*\)", "", header) else [header]
    hsubs = split_top(hparen, (" / ", ", ")) if hparen else []
    hunit = header_unit(header)
    if len(hparts) > 1 and all(BENCHMARK_NAME.match(h) for h in hparts) and re.fullmatch(r"\d+\.\d+(?:/\d+\.\d+)+", c.strip()) and c.count("/") == len(hparts) - 1:
        c = c.strip().replace("/", " / ")   # "82.2/71.4" under "CLIcK / KMMLU-Pro"
    parts = split_top(c, (" / ", "; ", ", ", " + ")) if len(find_values(c)[0]) > 1 else [c]
    if len(parts) > 1 and all(FRAC_RE.fullmatch(p.strip()) for p in parts) and " + " in c:
        parts = [c]
    out = []
    if len(hparts) > 1 and len(parts) > 1 and len(hparts) != len(parts):
        return []
    paired = len(hparts) == len(parts) and len(parts) > 1
    qual = len(hsubs) == len(parts) and len(parts) > 1 and not paired
    for i, part in enumerate(parts):
        base = hparts[i] if paired else (f"{hmain} ({hsubs[i]})" if qual else header)
        if paired:
            pv = find_values(part)[0]
            pu = next((x[3] for x in pv if x[3]), hunit)
            if pu and classify(base, "") and not unit_ok(classify(base, ""), pu):
                alt = next((h for h in hparts if classify(h, "") and unit_ok(classify(h, ""), pu)), None)
                if alt:
                    base = alt
        if paired and i > 0 and len(base.split()) <= 2 and classify(base, hunit) and not BENCHMARK_NAME.match(base):
            km0 = re.search(r"\s(\S+)$", hparts[0])
            if km0 and classify(km0.group(1), ""):
                base = f"{hparts[0][:km0.start()]} {base}"
        if paired and not find_dataset(base) and not BENCHMARK_NAME.match(base):
            dsp = next((find_dataset(h) for h in hparts if find_dataset(h)), "")
            if dsp:
                base = f"{dsp} {base}"
        if paired and not classify(base, hunit):
            sib = next((h for h in hparts if classify(h, hunit)), "")
            km = re.search(r"\bKL\b|\bPPL\b|top-?1|\bWER\b|\bCER\b", sib, re.I)
            if km:
                base = f"{base} {km.group(0)}"
            elif sib and len(sib.split()) > 1:
                base = f"{base} {' '.join(sib.split()[1:])}"
        vals, mtext = find_values(part)
        if not vals:
            continue
        # main value = first value outside parentheses
        depth_at = []
        d = 0
        for ch in mtext:
            depth_at.append(d)
            if ch in "([":
                d += 1
            elif ch in ")]":
                d = max(0, d - 1)
        outside = [v for v in vals if depth_at[v[0]] == 0]
        inside = [v for v in vals if depth_at[v[0]] > 0]
        if outside:
            v = outside[0]
            pre = words_of(part[:v[0]])
            post = words_of(part[v[1]:].split("(")[0]) if v[4] else ""
            label = base
            extra = (pre + " " + post).strip()
            if not v[4]:
                post = words_of(re.split(r"[(]", part[v[1]:])[0])
                extra = (pre + " " + post).strip()
            if extra and STAT_WORD.fullmatch(extra):
                label = f"{base} {extra}"
            elif extra and re.search(r"[A-Za-z]{2,}", extra) and len(extra) < 60:
                if REF_LABEL.match(extra):
                    label = None
                elif unit_ok(classify(extra, v[3] or hunit), v[3] or hunit):
                    ds = find_dataset(base)
                    label = extra if (find_dataset(extra) or not ds) else f"{ds} {extra}"
                else:
                    label = f"{base} {extra}".strip()
            if label and re.fullmatch(r"\d[\d.]*-\d[\d.]*", v[2]):
                label = f"{label} (range)"
            qm = QUALIFIER_AFTER.match(part[v[1]:])
            if label and qm:
                label = f"{label} ({qm.group(1).strip()})"
            if label:
                out.append((label, v[2], v[3] or (hunit if not v[4] else ""), v[4], "header" if label == base else "inline"))
            for v2 in outside[1:]:
                pre2 = words_of(part[outside[0][1]:v2[0]])
                if pre2 and re.search(r"[A-Za-z]{2,}", pre2):
                    if REF_LABEL.match(pre2):
                        continue
                    lab2 = f"{base} {pre2}" if STAT_WORD.fullmatch(pre2) else (pre2 if classify(pre2, v2[3]) else f"{base} {pre2}")
                    qm2 = QUALIFIER_AFTER.match(part[v2[1]:])
                    if qm2:
                        lab2 = f"{lab2} ({qm2.group(1).strip()})"
                    out.append((lab2, v2[2], v2[3], v2[4], "inline"))
            mainlab = label or base
            mainfrac = v[4]
        else:
            mainlab, mainfrac = base, False
        # parenthetical values
        k = 0
        for g in re.finditer(r"\(([^()]*)\)", mtext):
            if re.search(r"\d\s*(?:to|–|~)\s*\d|\d\s*-\s*\d", part[g.start():g.end()]):
                continue
            gvals = [x for x in inside if g.start() < x[0] < g.end()]
            for x in gvals:
                piece_start = max(part.rfind(",", g.start(), x[0]), part.rfind(";", g.start(), x[0]), g.start()) + 1
                ends = [e for e in (part.find(",", x[1], g.end()), part.find(";", x[1], g.end())) if e != -1]
                piece = part[piece_start:min(ends) if ends else g.end() - 1]
                w = words_of(re.sub(r"\d+/\d+", " ", piece))
                if x[4] and not w:
                    k += 1
                    continue
                if mainfrac and not x[4] and not (w and classify(w, x[3])):
                    k += 1
                    continue
                if w and re.fullmatch(r"(?i)(?:[\w-]+\s+){0,2}(images?|tokens?|rows?|items?|prompts?|clips?|frames?|samples?|questions?|utterances?|pairs?)", w.strip()):
                    k += 1
                    continue
                if w and (REF_LABEL.match(w) or re.search(r"\b(bf16|fp32|fp16|reference|ref)\b", w, re.I)):
                    k += 1
                    continue
                if w and re.search(r"[A-Za-z]{2,}", w):
                    if classify(w, x[3]) and re.search(r"\bKL\b|\bPPL\b|cosine", mainlab, re.I) and len(w.split()) <= 2:
                        lab = re.sub(r"\bKL\b|\bPPL\b|cosine", w, mainlab, count=1, flags=re.I)
                    elif classify(w, x[3]):
                        dsm = find_dataset(mainlab)
                        lab = w if (find_dataset(w) or not dsm) else f"{dsm} {w}"
                    elif STAT_WORD.fullmatch(w.strip()):
                        lab = f"{re.sub(r'\s+(?:min|max|med|median|mean|avg|average|p\d\d)$', '', mainlab, flags=re.I)} {w.strip()}"
                    else:
                        lab = f"{mainlab} {w}"
                elif hsubs and not qual and k < len(hsubs):
                    lab = sub_metric_label(hmain, hsubs[k])
                elif x[3] and x[3] != (outside[0][3] if outside else ""):
                    # "23.9 tokens/s (41.8 ms)": the time in brackets is the time per token
                    # (speed times time is 1,000 ms), not the time of a whole prompt
                    per_token = (outside and re.fullmatch(r"tok(?:en)?s?/s", outside[0][3] or "") and x[3] in ("ms", "ms/tok")
                                 and re.fullmatch(r"[\d.]+", outside[0][2]) and re.fullmatch(r"[\d.]+", x[2])
                                 and 970 < float(outside[0][2]) * float(x[2]) < 1030)
                    timed = outside and re.fullmatch(r"tok(?:en)?s?/s|FPS", outside[0][3] or "", re.I) and x[3] == "ms"
                    lab = "TPOT" if per_token else f"{mainlab} latency" if timed else mainlab
                else:
                    k += 1
                    continue
                out.append((lab, x[2], x[3], x[4], "paren"))
                k += 1
    labels = collections.Counter(o[0] for o in out)
    out = [o for o in out if labels[o[0]] == 1]
    units = {o[2] for o in out if o[2] and not o[3]}
    same_family = len({(classify(o[0], o[2]) or ("?",))[0] for o in out}) == 1 if units else False
    if len(units) == 1 and len(parts) > 1 and (not paired or same_family):
        u = next(iter(units))
        out = [(a, b, (c or (u if not d else "")), d, e) for a, b, c, d, e in out]
    return out


# ------------------------------------------------------------------ card walking

# One dash per column is valid Markdown ("|-|-:|"); with a single dash the whole line must be a separator, so a row that starts with "-" is not one.
SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}|^\s*\|\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")


def iter_tables(text):
    lines = text.split("\n")
    heads = []
    cur = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^(#{1,6})\s+(.*)", ln)
        if m:
            lvl = len(m.group(1))
            heads = [x for x in heads if x[0] < lvl] + [(lvl, strip_md(m.group(2)))]
            cur = []
            i += 1
            continue
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and SEPARATOR.match(lines[i + 1]):
            header = split_row(ln)
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append((j + 1, split_row(lines[j])))
                j += 1
            after, k = [], j
            while k < len(lines) and len(after) < 4 and not lines[k].lstrip().startswith(("|", "#")):
                if lines[k].strip():
                    after.append(lines[k].strip())
                k += 1
            yield {"line": i + 1, "header": header, "rows": rows, "heads": list(heads),
                   "after": "\n".join(after), "own": " ".join(cur)}
            cur = []
            i = j
            continue
        if ln.strip():
            if not ln.lstrip().startswith(("-", "*", ">", "![", "<")):
                cur.append(ln.strip())
        else:
            cur = [] if cur and i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].lstrip().startswith("|") else cur
        i += 1


SPLIT_HDR = re.compile(r"^(set|benchmark set|split|text|corpus|eval set|evaluation set|dataset)$", re.I)
VARIANT_KEYED = re.compile(r"^(chips|mode|tp|context|batch|users|isl|osl|steps|k|width|dxnn|topology)$", re.I)
CONDITIONS_HDR = re.compile(r"^conditions?$", re.I)


def clean_variant_cell(cell):
    v = re.sub(r"^xylolabs\s+|, this repo$", "", cell, flags=re.I).strip()
    v = re.sub(r"\s*\*+$", "", v).strip()
    v = re.sub(r"\s*\((?:[\d,.]+\s*(?:bytes|B)?)\)", "", v)
    # Strip printed sizes ("8.28 GB", "1,076.4 MB") but keep build names such as "256GB" or "512GB".
    v = re.sub(r"(?:^|\s+)(?:\d[\d,]*\.\d+\s*|\d[\d,]*\s+)(?:GB|GiB|MB|MiB)"
               r"(?:\s*/\s*\d[\d,.]*\s*(?:GB|GiB|MB|MiB))?\b", "", v).strip(" /")
    return v


def variant_parts(header, colcls, cells, ncol):
    """Label cells that name a row; also return label columns left out, which can tell duplicate rows apart."""
    parts, skipped = [], []
    for i in range(ncol):
        h = header[i]
        if colcls[i] and i > 0:
            continue
        if PROVIDER_HDR.match(h) or re.match(r"^context binar(?:y|ies)\b", h, re.I):
            continue
        if i > 0 and not LABEL_HDR.match(h):
            continue
        v = clean_variant_cell(cells[i])
        if not v or v in ("-", "—"):
            continue
        if h.lower() == "precision" and header[0].lower() == "component":
            parts.append(v)
            continue
        if len(v) > 90:
            continue
        keyed = bool(VARIANT_KEYED.match(h))
        if i > 0 and not keyed and not re.fullmatch(r"\d+(?:GB|GiB|TB)", v) \
                and re.fullmatch(r"[\d.,\s/~×x+-]+(?:\s*(?:GB|GiB|MB|MiB|KB|B|%|ms|s|W|bpw))?(?:\s*/\s*[\d.,]+\s*(?:GB|GiB|MB|MiB))?", v):
            continue
        if (VARIANT_SKIP_HDR.match(h) and parts and not (re.match(r"^precision$", h, re.I) and len(v) <= 40)) \
                or (i > 0 and not keyed and parts and (len(v) > 40 or re.match(r"^(target|hardware|accelerator|device)$", h, re.I))) \
                or (re.match(r"^(file|repo / file)$", h, re.I) and parts):
            skipped.append(i)
            continue
        parts.append(f"{h} {v}" if keyed else v)
    return parts, skipped


# Numbers of ours that are skipped for one of these reasons are listed by name, so that a result cannot go missing unseen.
LISTED_REASONS = {
    "unclassified label", "no value read from the cell", "cell read only in part", "non-metric column", "unitless number in text", "time without unit",
    "ambiguous top-1 value", "garbled label", "count stored as percent", "score without a count or percent",
    "per-item or per-layer table", "unit does not fit metric", "load time or memory label", "evaluation wall time",
    "plain text, not plain decode", "text does not suit the model",
}
LEFT_OUT_NAMES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "left-out-names.tsv")


def left_out_name(example):
    """The skipped name without its value and repo; numbers become '#', so that "top-1" and "top-5" stay one name."""
    name = re.sub(r"^Xylolabs/\S+\s*", "", (example or "").split(" = ")[0])
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:[.,]\d+)*", "#", name)).strip()[:80]


def read_left_out_names(path=LEFT_OUT_NAMES):
    """{(reason, name): status}; "ok" is left out on purpose, "open" is a result the reader cannot read yet."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {(c[0], c[1]): c[2] for c in (line.rstrip("\n").split("\t") for line in f) if len(c) == 3 and c[0] != "reason"}


RAW_NAMES = {"wiki": "WikiText-2", "held": "Held-out", "chat": "Chat", "mean": "Mean"}


def plain_headers(header, about):
    """Column names as a reader would write them. `about` is the heading and the sentence above the table."""
    out = []
    bare = {h.strip().lower() for h in header}
    pairs = re.search(r"\beach cell shows KL\b[^.]*\band top-1\b", about, re.I)  # "0.02561 / 96.60%"
    score = re.match(r"(KL) divergence\b|(Top-1) agreement \(%\)", about)  # the heading names the score, the columns only the text
    for h in header:
        m = re.fullmatch(r"(wiki|held|chat|mean)_(kl|top1)", h.strip())
        if m:
            h = f"{RAW_NAMES[m[1]]} {'KL' if m[2] == 'kl' else 'top-1'}"
        elif pairs and re.fullmatch(r"Own answers|WikiText-2|Held-out", h):
            h = f"{h} KL / top-1"
        elif pairs and h in ("English", "Korean"):
            h = f"Own answers in {h} KL / top-1"
        elif score and re.fullmatch(r"Answers|WikiText-2|Held-out|Mean", h):
            h = f"{'Own answers' if h == 'Answers' else h} {'KL' if score[1] else 'top-1 (%)'}"
        elif {"pp", "tg", "ttft"} <= bare:  # speed table of a tt-model bundle
            h = {"pp": "Prefill (tok/s)", "tg": "Decode (tok/s)", "ttft": "TTFT (ms)"}.get(h.strip().lower(), h)
        elif re.fullmatch(r"WikiText-2|Held-out text", h) and re.search(r"\bperplexity\b", about, re.I) and not re.search(r"\bKL\b", " ".join(header)):
            h = f"{h} perplexity"
        elif re.fullmatch(r"(WikiText-2|Chat|Held-out|Mean)(, \d loops?)?|Median \(mean of the three\)", h) and re.search(r"\bKL\b", about) \
                and re.search(r"\btop-1\b", " ".join(header), re.I) and not re.search(r"\bKL\b", " ".join(header)):
            h = re.sub(r"^(WikiText-2|Chat|Held-out|Mean|Median)", r"\1 KL", h)
        elif re.fullmatch(r"(Spatial|Object|Goal|L10|Combined)( \(\d+\))?", h) and re.search(r"\bLIBERO\b", about):
            h = f"LIBERO {h}, success"
        elif h == "Hz":
            h = "Rate (Hz)"
        elif h == "ms" and "hz" in bare:
            h = "Latency (ms)"
        out.append(h)
    return out


def answer_scores(cell, header):
    """Two scores in one answer cell stay one value: "33/33, 7/7" and "33/33 + 7/7 (1 lost)" become "33/33 + 7/7"; otherwise ""."""
    if not re.search(r"answer|\bans\b|^\d+\+\d+$", header, re.I):
        return ""
    m = re.fullmatch(r"(\d+/\d+)\s*[+,]\s*(\d+/\d+)\s*(?:\([^()]*\))?", cell.strip())
    return f"{m[1]} + {m[2]}" if m else ""


def quality_scores(cell):
    """The scores of a "Quality" cell: "Wiki KL 0.0026 (97.27% top-1), Chat KL 0.0035 (98.44% top-1), MMLU 69.3%, 33/33 QA"."""
    out, rest = [], cell
    for m in re.finditer(r"(?:(Wiki|Chat|Held-out) )?KL (\d+\.\d+) \((\d+\.\d+)%[^()]*\)", cell):
        name = {"Wiki": "WikiText-2 ", "Chat": "Chat ", "Held-out": "Held-out "}.get(m[1], "")
        out += [(f"{name}KL", m[2], "", False, "inline"), (f"{name}top-1", m[3], "%", False, "inline")]
        rest = rest.replace(m[0], "")
    m = re.search(r"^KL (\d+\.\d+) \((\d+\.\d+) live\), top-1 (\d+\.\d+)%", cell)
    if m:
        out += [("KL", m[1], "", False, "inline"), ("KL on the card", m[2], "", False, "inline"), ("top-1", m[3], "%", False, "inline")]
        rest = rest.replace(m[0], "")
    for pattern, label, unit in ((r"\bMMLU (\d+\.\d+)%", "MMLU", "%"), (r"(\d+/\d+) QA\b", "QA answers", "")):
        m = re.search(pattern, rest)
        if m and out:
            out.append((label, m[1], unit, "/" in m[1], "inline"))
    return out


# Even BF16 finds plain WikiText-2 and held-out text very unlikely with these chat models (perplexity in the hundreds to
# tens of thousands), so a perplexity on it says nothing about a file.
# Repos whose BENCHMARKS.md still holds accuracy scores that their card has withdrawn. Remove a repo once it has new scores.
WITHDRAWN_ACCURACY: set[str] = set()
PLAIN_TEXT_UNSUITED = re.compile(r"^Xylolabs/(?:gemma-4-(?:E2B|E4B|12B|26B-A4B|31B)-it|medgemma-2-(?:26B-A4B|E4B)-it|Speed-2-Decider(?:-Pro)?|Ora-BF16)-NVFP4$")


class Extractor:
    def __init__(self, repos, targets):
        self.left_out = collections.defaultdict(collections.Counter)
        self.card_name = ""
        self.about_card = ""
        self.repos = set(repos)
        self.targets = targets
        self.records = []
        self.rejects = collections.defaultdict(collections.Counter)
        self.examples = collections.defaultdict(list)

    def reject(self, target, reason, example=None):
        self.rejects[target][reason] += 1
        if reason in LISTED_REASONS:
            self.left_out[(reason, left_out_name(example))][self.card_name] += 1
        if example and len(self.examples[(target, reason)]) < 3:
            self.examples[(target, reason)].append(example)

    def read_cell(self, target, cell, header):
        if header == "Quality" and quality_scores(cell):
            return quality_scores(cell)
        m = re.fullmatch(r"\d+(?:/\d+)? \((\d+(?:\.\d+)?)%\)", cell.strip()) if header.startswith("LIBERO ") else None
        if m:  # "157/200 (78.5%)"
            return [(header, m[1], "%", False, "inline")]
        both = answer_scores(cell, header)
        if both:
            return [(header, both, "", True, "header")]
        m = re.fullmatch(r"answers_of_(\d+)", header)
        if m and re.fullmatch(r"\d+", cell.strip()):
            return [("Answers", f"{cell.strip()}/{m[1]}", "", True, "header")]
        if " / " not in header:
            cell = re.sub(r"^(\d+) / (\d+)$", r"\1/\2", cell.strip())
        cell = re.sub(r"^(\d+\.\d+) \[\d+\.\d+, \d+\.\d+\]$", r"\1", cell.strip())  # the interval behind a score
        values = parse_cell(cell, header)
        if not values and re.search(r"\d", cell):
            self.reject(target, "no value read from the cell", f"{header} = {cell[:40]}")
        elif not re.fullmatch(r"\d+ of \d+", cell.strip()) and len(values) < len(re.findall(r"(?<![\w.,/-])\d[\d,]*(?:\.\d+)?|(?<=\d/)\d+\.\d+", re.sub(r"\([^()]*\)|(?<=\d)/\d+\b(?!\.)", " ", cell))):
            self.reject(target, "cell read only in part", f"{header} = {cell[:40]}")
        return values

    def variant_repo(self, repo, target, rowraw, variant):
        links = re.findall(r"huggingface\.co/(Xylolabs/[A-Za-z0-9._-]+)", rowraw)
        links = [l for l in links if l in self.repos]
        links += [l for l in re.findall(r"\b(Xylolabs/[A-Za-z0-9._-]+)", strip_md(rowraw)) if l in self.repos and l not in links]
        if links:
            return links[0]
        base = repo.split("/", 1)[1]
        if target == "mlx":
            mb = re.match(r"^(.+)-MLX-(\d+bit|bf16)$", base, re.I)
            vm = re.search(r"(\d+)[- ]?bit|\bbf16\b", variant, re.I)
            if mb and vm:
                tag = "bf16" if vm.group(0).lower() == "bf16" else f"{vm.group(1)}bit"
                cand = f"Xylolabs/{mb.group(1)}-MLX-{tag}"
                if cand in self.repos:
                    return cand
                if cand.lower() != repo.lower():
                    return None
        if target == "exl3":  # one repo per size: the row of another size belongs to that size's repo
            mb = re.match(r"^(.+)-EXL3-([\d.]+)bpw$", base, re.I)
            vm = re.search(r"\bexl3 ([\d.]+) ?bpw", variant, re.I)
            if mb and vm:
                cand = f"Xylolabs/{mb.group(1)}-EXL3-{vm.group(1)}bpw"
                return cand if cand in self.repos else repo if cand.lower() == repo.lower() else None
        stem = re.sub(r"-(GSQ-RCO-GGUF|GSQ-RCO|GGUF|MLX(-\w+)?|Sushi-STQ-[\d.]+bpw|Sushi|Strata(-tt-model)?|Basalt|NVFP4|"
                      r"Tenstorrent-Tensix|tt-model|DEEPX|Mobilint-ARIES|QC)$", "", base)
        own = re.search(FORMAT_WORDS.get(target, r"$^"), variant, re.I)
        if own and target != "sushi-stq":
            return repo
        vm = re.search(r"([\d.]+)\s*bpw", variant)
        if vm and (re.search(r"\bstq\b|sushi", variant, re.I) or target == "sushi-stq"):
            cand = f"Xylolabs/{stem}-Sushi-STQ-{vm.group(1)}bpw"
            if cand in self.repos:
                return cand
        if not own:
            for rx, suffix in ((r"lossless|sushi(?![- ]stq)", "-Sushi"), (r"nvfp4", "-NVFP4"), (r"gsq-rco", "-GSQ-RCO-GGUF"),
                               (r"strata", "-Strata"), (r"basalt", "-Basalt")):
                if re.search(rx, variant, re.I) and f"Xylolabs/{stem}{suffix}" in self.repos:
                    return f"Xylolabs/{stem}{suffix}"
        return repo

    def table(self, tb, repo, target, fname, rev):
        heads = tb["heads"]
        header = plain_headers([strip_md(h) for h in tb["header"]], " ".join([h for _, h in heads[-1:]] + [strip_md(tb.get("own", ""))]))
        names = [h for _, h in heads]
        sec_last = names[-1] if names else ""
        section = " / ".join(names[1:] if len(names) > 1 and heads[0][0] == 1 else names)[-160:] or sec_last
        if classify(header[0], header_unit(header[0])) and header_unit(header[0]) and all(
                re.fullmatch(r"[\d.,]+", strip_md(raw[0]).strip()) for _, raw in tb["rows"] if raw):  # no row names: "TTFT (ms) | TPOT (ms)"
            header = [""] + header
            tb = {**tb, "rows": [(n, [""] + list(raw)) for n, raw in tb["rows"]]}
        ncol = len(header)
        nrows = len(tb["rows"])
        if ncol < 2 or nrows == 0:
            return
        if re.search(r"ablation|withheld|rejected|candidates?\b", sec_last, re.I):
            self.reject(target, "ablation or withheld-candidate section", f"{repo} {sec_last}")
            return
        if any(re.match(r"(earlier|older) series\b|previous release\b", h, re.I) for _, h in heads if _ >= 2):  # earlier releases, kept on the card for comparison
            self.reject(target, "older series", f"{repo} {sec_last}")
            return
        if any(SKIP_SECTION.search(h) for _, h in heads if _ >= 2) and not re.search(r"accuracy|benchmark|throughput|speed|kl\b", sec_last, re.I):
            self.reject(target, "conditions/layout/file section", f"{repo} {sec_last}")
            return
        if fname == "README.md" and any(UPSTREAM_SECTION.search(h) for _, h in heads):
            self.reject(target, "upstream section", f"{repo} {sec_last}")
            return
        own_caption = strip_md(tb.get("own", ""))[:600]
        self.own_caption = own_caption
        if any(re.match(r"community (?:results|benchmarks|measurements)\b", h, re.I) for _, h in heads):
            self.reject(target, "measured by other people", f"{repo} {sec_last}")
            return
        if re.search(r"\blowest to highest\b", f"{sec_last} {own_caption} {header[0]}", re.I):
            self.reject(target, "range over several wordings", f"{repo} {sec_last}")
            return
        self.after = tb["after"]
        condition_cols = [i for i, h in enumerate(header) if CONDITIONS_HDR.fullmatch(h)]
        col0 = header[0]
        colcls = [classify(h, header_unit(h)) for h in header]
        per_input = bool(re.fullmatch(r"per (?:picture|clip)", col0, re.I))  # columns are builds, rows are measurements
        vertical = per_input or (bool(VERTICAL_COL0.match(col0)) and not any(colcls[1:]))
        if re.match(r"(earlier|older) series\b", own_caption, re.I):  # the same build with an earlier runtime or firmware
            self.reject(target, "older series", f"{repo} {sec_last}")
            return
        if not vertical and DETAIL_COL0.match(col0) and not OURS_ROW.search(col0) and not re.fullmatch(r"prompt read by", col0, re.I):
            self.reject(target, "per-item or per-layer table", f"{repo} {sec_last} [{col0}]")
            return
        table_text = re.sub(r"not in this repo", "", " ".join(" ".join(r) for _, r in tb["rows"]), flags=re.I)
        has_ours = bool(OURS_ROW.search(table_text))
        # When a table marks the shipped option ("(shipped in bfp4-packed/)"), the other rows are options that were not shipped.
        shipped_marked = any(re.search(r"\bshipped\b", " ".join(r), re.I) and not re.search(r"not shipped|unshipped", " ".join(r), re.I)
                             for _, r in tb["rows"])
        if not has_ours and re.search(r"third[- ]party|rival|competitor|other quantizers|community|published by", sec_last, re.I):
            self.reject(target, "third-party comparison table", f"{repo} {sec_last}")
            return
        # dataset carry-over (e.g. "Chat KL | Top-1"); "-": the column covers several texts, so the caption must not name one either
        plain_top1 = sum(1 for h, cc in zip(header, colcls) if cc and cc[0] in ("top1", "ppl") and not find_dataset(h))
        after_mean, seen = False, set()
        col_ds, last = [], ""
        for h, cc in zip(header, colcls):
            ds = find_dataset(h)
            if ds:
                last, after_mean = ds, False
                seen.add(ds)
            elif cc and cc[0] in ("top1", "ppl") and len(seen) > 1 and (after_mean or plain_top1 == 1):
                ds = "-"
            elif cc and cc[0] in ("top1", "ppl") and last:
                ds = last
            elif cc or re.search(r"\b(mean|average|avg|overall|all)\b", h, re.I):  # what follows a mean over several texts belongs to none of them
                last = ""
                after_mean = after_mean or not cc or bool(re.search(r"\b(mean|average|avg|overall|all)\b", h, re.I))
            col_ds.append(ds)
        # Rows whose names repeat (e.g. one build on 1, 2 and 4 chips) keep the left-out column that tells them apart.
        extra_cols = []
        if not vertical:
            names = collections.defaultdict(list)
            for _, raw in tb["rows"]:
                cells = [strip_md(x) for x in raw] + [""] * ncol
                rowtext = " ".join(cells) + " " + " ".join(raw)
                prov = " ".join(cells[i] for i in range(ncol) if PROVIDER_HDR.match(header[i]))
                first = re.sub(r"^\*?xylolabs\s+", "", cells[0], flags=re.I)
                if (has_ours and not OURS_ROW.search(rowtext)) or (prov and not re.search(r"xylolabs", prov, re.I)) \
                        or REF_ROW.search(first) or (RIVAL_ROW.search(cells[0]) and not re.search(r"xylolabs", cells[0], re.I)):
                    continue
                parts, skipped = variant_parts(header, colcls, cells, ncol)
                names[" · ".join(parts)].append((cells, skipped))
            for group in names.values():
                if len(group) < 2:
                    continue
                for i in sorted({i for _, sk in group for i in sk}):
                    vals = {clean_variant_cell(c[i]) for c, _ in group}
                    if len(vals) > 1 and i not in extra_cols and not re.match(r"^(notes?|status|result|date|rule ?7|fit|runner)$", header[i], re.I):
                        extra_cols.append(i)
                        break
        # Beside a time per token, a bare "Tokens per second" column is the decode speed.
        if any(re.match(r"(tpot|decode)\b", h, re.I) for h in header):
            header = [f"Decode ({h.lower()})" if re.fullmatch(r"tokens per second", h, re.I) else h for h in header]
        for lineno, raw in tb["rows"]:
            cells = [strip_md(x) for x in raw]
            cells += [""] * (ncol - len(cells))
            rawrow = " ".join(raw)
            conditions = " · ".join(cells[i] for i in condition_cols if cells[i] not in ("", "-", "—"))
            if not re.search(r"\d", " ".join(cells[1:])):
                continue
            if vertical:
                mlabel = cells[0]
                if not mlabel or REF_LABEL.match(mlabel) or RIVAL_ROW.search(mlabel):
                    self.reject(target, "reference or third-party row", f"{repo} {mlabel}")
                    continue
                for ci in range(1, ncol):
                    h = header[ci]
                    if ci in condition_cols or re.search(r"^(rows|tokens|n|samples|items|count|notes?|ratio|source|status)$|ratio|delta|\bgap\b|\bdiff", h, re.I):
                        continue
                    if h and (REF_ROW.search(h) or RIVAL_ROW.search(h)) and not OURS_ROW.search(h):
                        self.reject(target, "reference or third-party column", f"{repo} {h}")
                        continue
                    if target not in ("gguf", "gsq-rco") and re.match(r"^(q\d_k\w*|iq\d\w*|q8_0|q4_0|gguf\b)", h, re.I):
                        self.reject(target, "reference or third-party column", f"{repo} {h}")
                        continue
                    if target == "bf16" and h and not VALUE_HDR.match(h):
                        base_name = re.sub(r"-Sushi$", "", repo.split("/", 1)[1])
                        if base_name.lower() not in h.lower() and not OURS_ROW.search(h):
                            self.reject(target, "reference or third-party column", f"{repo} {h}")
                            continue
                    variant = "" if (not h or VALUE_HDR.match(h)) else h
                    self.row_hw = ""
                    hint = " ".join(cells[x] + " rows" for x in range(1, ncol) if re.match(r"^(rows|n|samples)$", header[x], re.I))
                    vrepo = self.variant_repo(repo, target, rawrow, variant) or repo
                    for lab, val, unit, frac, src in self.read_cell(target, cells[ci], mlabel):
                        src = "inline" if src == "header" else src
                        if not unit and "." in val and BENCHMARK_NAME.match(lab) and re.search(r"\(%\)", header[0]):
                            unit = "%"   # the table says so once: "Benchmark (%)"
                        self.emit(repo, vrepo, target, fname, rev, lineno, section, sec_last, conditions, variant, lab, val, unit, "", hint, mlabel, src)
                continue
            first = cells[0]
            prov = " ".join(cells[i] for i in range(ncol) if PROVIDER_HDR.match(header[i]))
            rowtext = " ".join(cells)
            lab0 = next((cells[i] for i in range(ncol) if not PROVIDER_HDR.match(header[i])), first)
            if prov and not re.search(r"xylolabs|^ours?$|this (?:repo|pack|model)", prov, re.I):
                self.reject(target, "third-party or reference row", f"{repo} {prov[:50]}")
                continue
            if re.search(r"not shipped|unshipped|bfloat2_b|\bbfp2\b", rowtext, re.I) \
                    or (shipped_marked and not re.search(r"\bshipped\b", rowtext, re.I)):
                self.reject(target, "option that was not shipped", f"{repo} {lab0[:50]}")
                continue
            if re.search(r"superseded|withheld|not published|not in this repo|not released|unreleased|context only|not stored", rowtext, re.I):
                self.reject(target, "superseded or unpublished build", f"{repo} {lab0[:50]}")
                continue
            lab0_core = re.sub(r"^\*?xylolabs\s+", "", lab0, flags=re.I)
            if (REF_ROW.search(lab0_core) or re.search(r"not stored|withheld|candidate|emulat|ablation|cpu-sim", lab0, re.I)
                    or (RIVAL_ROW.search(lab0) and not re.search(r"xylolabs", lab0, re.I))
                    or (target not in ("gguf", "gsq-rco") and re.match(r"^(q\d_k\w*|iq\d\w*|q8_0|q4_0|gguf\b)", lab0, re.I))):
                self.reject(target, "third-party or reference row", f"{repo} {lab0[:50]}")
                continue
            if target == "bf16":
                base_name = re.sub(r"-Sushi$", "", repo.split("/", 1)[1])
                if base_name.lower() not in rowtext.lower() and not OURS_ROW.search(rowtext) and re.search(r"[A-Z][a-z]+-?\d", lab0):
                    self.reject(target, "third-party or reference row", f"{repo} {lab0[:50]}")
                    continue
            if has_ours and not OURS_ROW.search(rowtext + " " + rawrow):
                self.reject(target, "third-party or reference row", f"{repo} {first[:50]}")
                continue
            if not has_ours and (REF_ROW.search(first) or RIVAL_ROW.search(first) or (prov and (REF_ROW.search(prov) or RIVAL_ROW.search(prov)))):
                self.reject(target, "third-party or reference row", f"{repo} {first[:50]}")
                continue
            if has_ours and (REF_ROW.match(re.sub(r"^xylolabs\s+", "", first, flags=re.I)) and not re.search(r"xylolabs", first, re.I)):
                self.reject(target, "third-party or reference row", f"{repo} {first[:50]}")
                continue
            split_cols = [i for i in range(ncol) if SPLIT_HDR.match(header[i])]
            split_name = " ".join(cells[i] for i in split_cols).strip()
            vcells = [("" if i in split_cols else c) for i, c in enumerate(cells)]
            parts, _ = variant_parts(header, colcls, vcells, ncol)
            for i in extra_cols:
                v = clean_variant_cell(cells[i])
                if v and v not in ("-", "—"):
                    parts.append(f"{header[i]} {v}" if re.fullmatch(r"[\d.,]+", v) else v[:60])
            variant = " · ".join(dict.fromkeys(parts))
            if not variant:
                fm = re.search(r"([\w./-]+\.(?:mxqpack|gguf|dxnn|basalt|strata|safetensors))", sec_last)
                variant = fm.group(1) if fm else ""
            if re.fullmatch(r"rebuilds?", col0, re.I):  # the card says these rows are not the files in the repo
                variant += " (rebuild, not the published file)"
            # cross-format rows (another Xylolabs format inside this card)
            if target in FORMAT_WORDS:
                others = [t for t, rx in FORMAT_WORDS.items() if t != target and re.search(rx, variant, re.I)]
                own = re.search(FORMAT_WORDS[target], variant, re.I)
                if others and not own and not re.search(r"huggingface\.co/Xylolabs/", rawrow) \
                        and self.variant_repo(repo, target, rawrow, variant) == repo:
                    self.reject(target, "cross-format row (measured on its own card)", f"{repo} {variant[:50]}")
                    continue
            vrepo = self.variant_repo(repo, target, rawrow, variant)
            if vrepo is None:
                self.reject(target, "sibling row without a published repo", f"{repo} {variant[:50]}")
                continue
            hint = " ".join(cells[i] + " " + {"n": "samples"}.get(header[i].lower(), header[i].lower())
                            for i in range(ncol) if re.match(r"^(rows|n|samples|questions|items|tokens)$", header[i], re.I))
            self.row_hw = " · ".join(f"{header[i]} {cells[i]}" if re.match(r"^chips?\b", header[i], re.I) else cells[i]
                                    for i in range(ncol) if re.match(r"^(hardware|device|accelerator|gpus?|topology|platform|system|chips?|runs on)\b", header[i], re.I))
            if target == "tenstorrent-tensix":
                self.row_hw += " · " + " · ".join(cells[i] for i, h in enumerate(header) if re.match(r"^(profile|notes?)$", h, re.I))
            for ci in range(1, ncol):
                h = header[ci]
                if re.match(r"^(conditions?|notes?|status|comments?|remarks|details|description|command|setup)\b", h, re.I):
                    continue
                if not colcls[ci] and (LABEL_HDR.match(h) or PROVIDER_HDR.match(h)):
                    continue
                if not re.search(r"\d", cells[ci]):
                    continue
                if NOT_METRIC.search(h) and not colcls[ci]:
                    self.reject(target, "non-metric column", f"{h[:40]}")
                    continue
                if ((REF_ROW.search(h) or RIVAL_ROW.search(h) or is_compare_header(h)) and not OURS_ROW.search(h)):
                    self.reject(target, "reference or third-party column", f"{repo} {h[:40]}")
                    continue
                if re.match(r"^(value|result)s?$", h, re.I) and ci > 0 and re.search(r"metric|measure", header[ci - 1], re.I):
                    h = cells[ci - 1]
                    if not h:
                        continue
                for lab, val, unit, frac, src in self.read_cell(target, cells[ci], h):
                    ds_hint = col_ds[ci]
                    if split_name:
                        sds = find_dataset(split_name)
                        if sds and not find_dataset(lab):
                            ds_hint = sds
                        elif not sds:
                            lab = f"{lab} ({split_name})"
                    # A test named in the row's own build cell ("tg128, 54-tok prompt") replaces the header's test.
                    if re.search(r"\btg\d+|\bpp\d+|-tok(?:en)? prompt", variant) and re.search(r"\([^)]*\b(?:tg|pp)\d+[^)]*\)", lab):
                        lab = re.sub(r"\s*\([^)]*\b(?:tg|pp)\d+[^)]*\)", "", lab).strip()
                    self.emit(repo, vrepo, target, fname, rev, lineno, section, sec_last, conditions, variant, lab, val, unit, ds_hint, hint, h, src)

    def emit(self, repo, vrepo, target, fname, rev, lineno, section, sec_last, conditions, variant, label, val, unit, ds_hint, hint, col_header, src):
        if re.match(r"(earlier|older) series\b", variant, re.I) or re.match(r"(earlier|older) series\b", label, re.I) \
                or re.search(r"\bprevious release$|^previous (?:\w+ )?release\b", label, re.I) \
                or re.search(r"\bearlier series\b", variant, re.I):  # "1.56 s (previous release: 9.37 s)"
            self.reject(target, "older series", f"{repo} {(variant or label)[:40]}")
            return
        label = re.sub(r"\s+", " ", label).strip()
        if unit == "ms" and re.search(r"\bper (?:output )?tok(?:en)?\b", label, re.I):
            unit = "ms/tok"
        if label.startswith("Latency / throughput"):  # "121.32 tokens per second (1055.0 ms)"
            label = "Latency" if unit in ("ms", "s") else "Throughput"
        if label == "wer_pct" and not unit:
            label, unit = ("LibriSpeech WER" if "LibriSpeech" in conditions else "Word error rate"), "%"
        if re.fullmatch(r"[a-z]{2}-[a-z]{2}", label) and re.search(r"chrf", getattr(self, "own_caption", "") + " " + sec_last + " " + self.about_card, re.I):
            label = f"chrF++ {label}"
        cls = classify(label, unit)
        if unit == "%" and "/" not in val and CHINESE_CHARS.search(f"{label} {sec_last}"):
            cls, label = ("chinese_char_replies", "accuracy"), chinese_char_label(label)
        if "/" in val:
            if re.search(r"ratio|\bwins?\b|delta|\bvs stock\b", label, re.I):
                self.reject(target, "ratio or comparison", f"{label[:50]} = {val}")
                return
            if re.search(r"answer|check|correct|pass|\bqa\b|agree|match|parity|greedy|effort|items?|prompts?|questions?|\bans", label, re.I):
                cls = ("answer_check", "accuracy")
            elif not cls or cls[0] not in ("answer_check", "spec_acceptance", "retrieval", "fidelity", "top1", "mmlu"):
                self.reject(target, "unclassified label", f"{label[:50]} = {val}")
                return
        if not cls and re.search(r"mmlu", sec_last + " " + section, re.I) and unit == "%" and len(label) < 40:
            label = f"MMLU {label}"
            cls = classify(label, unit)
        if not cls:
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if REF_LABEL.match(label) and not re.search(r"top-?1|kl", label, re.I):
            self.reject(target, "reference value", f"{label[:50]}")
            return
        metric, kind = cls
        if metric == "ppl" and re.search(r"WikiText-2|Held-out", label) and PLAIN_TEXT_UNSUITED.match(repo):
            self.reject(target, "text does not suit the model", f"{repo} {label} = {val}")
            return
        if metric == "top1" and re.search(r"\bKL\b", label) and not re.search(r"top-?1", label, re.I):
            label = re.sub(r"\bKL\b", "top-1", label)
        if (re.search(r"['’]|\bcut off\b|\.\d+-\d|\b\d+\.$|^\W|(^|\s)\.\d|npu / cpu|skipped|until|\.dxnn", label, re.I)
                or (metric == "top1" and re.search(r"\bppl\b|perplexity", label, re.I))
                or (metric == "ppl" and re.search(r"top-?1", label, re.I))
                or re.fullmatch(r"(?i)(to|of|and|or|the|min|max|mean|med|median|host|npu|vision|graphs|wall|ms|s|p\d\d)", label.strip())):
            self.reject(target, "garbled label", f"{label[:50]} = {val}{unit}")
            return
        if kind == "performance" and metric != "memory" and re.search(r"\bload\b|resident|lpddr|\bmemory\b|\bgraphs\b|\bbytes?\b", label, re.I):
            self.reject(target, "load time or memory label", f"{label[:50]} = {val}{unit}")
            return
        if metric == "rate_hz" and not re.search(r"rate|hz|fps", label, re.I):
            label = re.sub(r"\blatency\b", "rate", label, flags=re.I) if re.search(r"\blatency\b", label, re.I) else f"{label} rate"
        pq = re.search(r"\bp(9\d)\b", label, re.I)
        if pq and metric in ("latency", "ttft", "tpot", "prefill_time"):
            metric = f"{metric}_p{pq.group(1)}"
        if kind == "performance" and metric == "latency" and re.search(r"mmlu|accuracy|quality|answer|eval", sec_last, re.I):
            self.reject(target, "evaluation wall time", f"{label[:50]} = {val}{unit}")
            return
        if kind == "performance" and not unit and src != "header" and metric not in ("rtf", "spec_acceptance"):
            self.reject(target, "unitless number in text", f"{label[:50]} = {val}")
            return
        if kind == "performance" and not unit and metric in ("decode_tok_s", "prefill_tok_s", "spec_decode_tok_s") and not re.search(
                r"\b(pp|tg|d)\d+\b|steady|sustained|decode|prefill|throughput|speed|plain|generation|dflash|spec", label, re.I):
            self.reject(target, "unitless number in text", f"{label[:50]} = {val}")
            return
        if not unit_ok(cls, unit) and not (metric in ("ttft", "latency", "prefill_time", "tpot") and unit == ""):
            self.reject(target, "unit does not fit metric", f"{label[:50]} = {val}{unit}")
            return
        if metric in ("decode_tok_s",) and re.search(r"\bpp\d+\b|prefill", variant, re.I) and not re.search(r"\btg\d+|decode", label, re.I):
            metric = "prefill_tok_s"
        if metric == "decode_tok_s" and re.search(r"dflash|\bmtp\b|speculative|drafter", variant + " " + label, re.I) \
                and not re.search(r"plain|--spec 0|mtp off|without", variant + " " + label, re.I):
            metric = "spec_decode_tok_s"
        if metric in ("answer_check", "eval_score") and "/" not in val and unit != "%":
            self.reject(target, "score without a count or percent", f"{label[:50]} = {val}")
            return
        if metric == "top1" and re.fullmatch(r"[\d.]+", val) and float(val) < 1.5:
            self.reject(target, "ambiguous top-1 value", f"{label[:50]} = {val}")
            return
        if metric == "answer_check" and unit not in ("", "%"):
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if kind == "performance" and unit == "%" and metric not in ("spec_acceptance",):
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if metric == "kl" and unit not in ("",):
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if metric in ("top1", "mmlu", "mmlu_retention", "wer", "cer", "retention") and unit not in ("%", ""):
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if metric in ("top1", "mmlu", "wer", "cer", "retention", "mmlu_retention") and not unit and "/" not in val:
            unit = "%"
        if metric == "decode_tok_s" and not unit and re.search(r"accuracy|\bkl\b", sec_last, re.I) and not re.search(
                r"decode|\btg\d*\b|\bd\d+\b|generation|throughput|steady|sustained|speed", label, re.I):
            self.reject(target, "plain text, not plain decode", f"{label[:50]} = {val}")  # a KL column "English, plain"
            return
        if metric == "decode_tok_s" and unit not in ("tok/s", ""):
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if metric in ("decode_tok_s", "prefill_tok_s", "spec_decode_tok_s"):
            unit = "tok/s"
        if metric == "power_w":
            if unit not in ("W", ""):
                self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
                return
            unit = "W"
        if metric == "energy_j_per_tok":
            if unit not in ("J/tok", "mJ/tok", ""):
                self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
                return
            unit = unit or "J/tok"
        if metric in ("ttft", "tpot", "latency", "prefill_time"):
            if unit not in ("ms", "s", "ms/tok"):
                hu = header_unit(label)
                if not hu:
                    self.reject(target, "time without unit", f"{label[:50]} = {val}")
                    return
                unit = hu
        if metric == "memory" and unit not in ("GiB", "MiB", "GB", "MB"):
            self.reject(target, "memory without unit", f"{label[:50]} = {val}")
            return
        if metric == "fps" and unit not in ("FPS", ""):
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if metric == "fps":
            unit = "FPS"
        if unit == "C" or unit == "x":
            self.reject(target, "unclassified label", f"{label[:50]} = {val}{unit}")
            return
        if metric == "memory" and (re.search(r"capacity|\bof lpddr|\bof \d", label, re.I)
                                   or (target == "qc-npu" and re.search(r"footprint|binary|file", label, re.I))):
            self.reject(target, "file size or capacity, not a measurement", f"{label[:50]} = {val}{unit}")
            return
        if metric == "memory" and target not in TARGET_HW:
            self.reject(target, "memory requirement, not a measurement", f"{label[:50]} = {val}{unit}")
            return
        if unit == "%" and re.fullmatch(r"[\d.]+", val) and float(val) > 100:
            self.reject(target, "count stored as percent", f"{label[:50]} = {val}{unit}")
            return
        dataset = ""
        ref = ""
        samples = ""
        hw = ""
        if kind == "accuracy":
            vds = {name for rx, name in DATASETS if re.search(rx, variant, re.I)}
            mixed = len(vds) > 1 or bool(re.search(r"\bmixed (?:texts?|corpus|splits?)\b|\bcombined (?:texts?|splits?)\b|\ball (?:three )?(?:texts|splits)\b", variant, re.I))
            several = ds_hint == "-"
            dataset = find_dataset(label) or ("" if several else ds_hint) or ("mixed" if mixed else find_dataset(variant))
            if metric not in ("kl", "top1", "top5", "ppl", "decision_kl") and not find_dataset(label):
                dataset = ""
            pm = re.search(r"\b(\d+)-prompt\b", label + " " + variant)
            if re.search(r"\bmean\b|\baverage\b|\bavg\b", label, re.I) and not find_dataset(label):
                dataset = ""
            elif pm and not find_dataset(label):
                dataset = ""
            elif re.search(r"prompt|ev6|frames?|questions?|items?|suite|decision|choice", label, re.I) and not find_dataset(label):
                dataset = ""
            elif re.search(r"\b(?:replies|own answers|continuations?)\b", label, re.I) and not find_dataset(label):
                dataset = ""  # the model's own text, whatever other texts the caption names
            elif not dataset and not several and metric in ("kl", "top1", "ppl"):
                found = {name for rx, name in DATASETS if re.search(rx, sec_last + " " + getattr(self, "own_caption", ""), re.I)}
                dataset = next(iter(found)) if len(found) == 1 else ""
            if metric in ("mmlu", "mmlu_retention") and not dataset.startswith("MMLU"):
                dataset = "MMLU"
            if metric not in ("wer", "cer", "answer_check", "retrieval", "mmlu"):
                ref = find_ref(label, col_header, getattr(self, "own_caption", ""), sec_last)
            samples = find_samples(label, col_header, hint)
            if not samples:
                pm = PRODUCT_RE.search(getattr(self, "own_caption", ""))
                if pm and (not dataset or len({n for rx, n in DATASETS if re.search(rx, self.own_caption, re.I)}) <= 1):
                    samples = f"{pm.group(1)} × {pm.group(2)} {SAMPLE_UNITS.get(pm.group(3).lower(), pm.group(3).lower())}"
        else:
            hw = hardware_for(target, self.row_hw, variant, label, self.after)
        self.records.append({
            "repo": vrepo, "card": repo, "target": self.targets.get(vrepo, target), "kind": kind, "section": section, "variant": variant,
            "label": label, "metric": metric, "value": val, "unit": unit, "reference": ref, "dataset": dataset,
            "samples": samples, "hardware": hw, "conditions": conditions,
            "file": fname, "revision": rev, "line": lineno,
        })


    def card(self, repo, target, fname, rev, text):
        self.card_name = repo
        self.about_card = " ".join(re.findall(r"[^.\n]*chrF\+\+ as the six-direction mean[^.\n]*", text))
        for tb in iter_tables(clean_doc(text)):
            self.table(tb, repo, target, fname, rev)


def variant_norm(v):
    v = re.sub(r"\([^)]*\)", " ", v)
    v = re.sub(r"xylolabs/?", " ", v, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", v.lower())


def decimals(v):
    return len(v.split(".")[1]) if "." in v else 0


def dedupe(records):
    """Drop numbers that a card repeats in a second table, file or sibling card."""
    records = sorted(records, key=lambda r: (r["repo"], 0 if r["card"] == r["repo"] else 1, r["card"],
                                             0 if r["file"] == "BENCHMARKS.md" else 1, r["line"]))
    out = []
    by_variant = collections.defaultdict(list)   # rule A
    by_value = {}                                 # rules B and C
    by_value_any = {}                             # rule B when one side names no dataset
    for r in records:
        table = (r["card"], r["file"], r["section"])
        frac = "/" in r["value"]
        # TPOT is per token by definition. Compare equivalent units when a second table
        # abbreviates the same TPOT as "ms", while keeping the cited unit in the row.
        unit = r["unit"]
        if r["metric"].split("_p9")[0] == "tpot" and unit == "ms":
            unit = "ms/tok"
        ka = (r["repo"], r["kind"], r["metric"], r["dataset"], unit, variant_norm(r["variant"]))
        dup = False
        for prev_table, prev_val in by_variant[ka]:
            if prev_table == table:
                continue
            if frac or "/" in prev_val or RANGE_RE.match(prev_val) or RANGE_RE.match(r["value"]):
                dup = prev_val == r["value"]   # fractions and ranges have no single number to compare
            else:
                a, b = float(prev_val), float(r["value"])
                d = min(decimals(prev_val), decimals(r["value"]))
                dup = abs(a - b) <= 0.5 * 10 ** (-d) + 1e-12
            if dup:
                break
        if not dup and not frac:
            kb = (r["repo"], r["kind"], r["metric"], r["dataset"], unit, r["value"])
            sig = len(re.sub(r"[^0-9]", "", r["value"]).lstrip("0"))
            prev = by_value.get(kb) or by_value.get((r["repo"], r["kind"], r["metric"], "", unit, r["value"]))
            if not prev and not r["dataset"]:
                prev = by_value_any.get(kb[:3] + kb[4:])
            if prev and prev[0] != table:
                if (sig >= 3 and prev[1] != (r["card"], r["file"])) or sig >= 4:
                    dup = True
        if dup:
            continue
        by_variant[ka].append((table, r["value"]))
        if not frac:
            by_value.setdefault(kb, (table, (r["card"], r["file"])))
            by_value_any.setdefault(kb[:3] + kb[4:], (table, (r["card"], r["file"])))
        out.append(r)
    return out


# ------------------------------------------------------------------ fetching and output

ORG = "Xylolabs"
HF = "https://huggingface.co"
SKIP_REPO = re.compile(r"uncensored|cyber-frost|-superseded$|-device-spool$|-imatrix-v1$", re.I)


def target_of(repo):
    """Same suffix rules as the model zoo (modelzoo.xylolabs.com)."""
    name = repo.split("/", 1)[1]
    if name.startswith("NVIDIA-"):
        name = name[len("NVIDIA-"):]
    rules = [
        (r"-GSQ-RCO(-GGUF)?$", "gsq-rco"), (r"-GGUF$", "gguf"), (r"-MLX(-(\d+bit|bf16))?$", "mlx"),
        (r"-Sushi-STQ-.+$", "sushi-stq"), (r"-Sushi$", "sushi"), (r"-Strata-tt-model$", "tenstorrent-tensix"), (r"-Strata$", "strata"),
        (r"-Basalt$", "basalt"), (r"-NVFP4$", "nvfp4"), (r"-INT4$", "int4"), (r"-EXL3-[\d.]+bpw$", "exl3"), (r"-CoreML$", "coreml"), (r"-Tenstorrent-Tensix$", "tenstorrent-tensix"),
        (r"-tt-model$", "tenstorrent-tensix"), (r"-DEEPX$", "deepx-dx-m1"), (r"-Mobilint-ARIES$", "mobilint-aries"),
        (r"-QC$", "qc-npu"),
    ]
    for rx, t in rules:
        if re.search(rx, name, re.I):
            return t
    return "bf16"


class HubApiRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith(f"{HF}/api/"):
            raise ValueError(f"Unexpected Hub API redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_get(url, token=None):
    if not url.startswith(f"{HF}/api/"):
        raise ValueError(f"Expected a Hub API URL: {url}")
    headers = {"User-Agent": "npu-benchmarks-model-cards/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.build_opener(HubApiRedirect()).open(req, timeout=60) as r:
        return r.read(), r.headers


def fetch_card(repo, revision, fname, token):
    if fname not in ("BENCHMARKS.md", "README.md"):
        raise ValueError(f"Unexpected model card filename: {fname}")
    if revision == "main":
        meta, _ = http_get(f"{HF}/api/models/{repo}/revision/main", token)
        revision = json.loads(meta)["sha"]
    body, _ = http_get(f"{HF}/api/resolve-cache/models/{repo}/{revision}/{fname}", token)
    return body


def hf_token(token_file=None):
    """Hub token from a file (``--token-file``, else ``$HF_TOKEN_PATH``, else the hub's default
    ``~/.cache/huggingface/token``) or from ``$HF_TOKEN``. Never pass the token itself as an argument."""
    for p in (token_file, os.environ.get("HF_TOKEN_PATH"), os.path.expanduser("~/.cache/huggingface/token")):
        if p and os.path.exists(os.path.expanduser(p)):
            tok = open(os.path.expanduser(p)).read().strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def http_status(exc):
    """HTTP status of a urllib error, or None."""
    return getattr(exc, "code", None)


def access_reason(code, token):
    """Why a gated or private card was skipped."""
    if token:
        return f"HTTP {code}: gated or private card, and this token has no access"
    return f"HTTP {code}: gated or private card; set --token-file, $HF_TOKEN_PATH or $HF_TOKEN to include it"


def list_models(token):
    models, url = [], f"{HF}/api/models?author={ORG}&limit=1000&full=true"
    while url:
        body, headers = http_get(url, token)
        models += json.loads(body)
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("link") or "")
        url = m.group(1) if m else None
    return [m for m in models if not m.get("private") and not SKIP_REPO.search(m["id"])]


def fetch_cards(cache, token):
    os.makedirs(cache, exist_ok=True)
    models = list_models(token)
    index = []

    def one(m):
        names = {s["rfilename"] for s in m.get("siblings", [])}
        d = os.path.join(cache, m["id"].replace("/", "__"), m["sha"])
        os.makedirs(d, exist_ok=True)
        skipped = {}
        # Only the two card text files, fetched through the Hub API.
        for fname in ("BENCHMARKS.md", "README.md"):
            p = os.path.join(d, fname)
            if fname in names and not os.path.exists(p):
                try:
                    body = fetch_card(m["id"], m["sha"], fname, token)
                except urllib.error.HTTPError as e:
                    if e.code in (401, 403):
                        skipped[fname] = access_reason(e.code, token)
                        continue
                    if e.code == 404:
                        skipped[fname] = "HTTP 404: card file or revision is gone"
                        continue
                    raise
                with open(p, "wb") as f:
                    f.write(body)
        return {"id": m["id"], "sha": m["sha"], "dir": d, "skipped": skipped}

    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        index = list(ex.map(one, models))
    return index


ACC_COLS = ["repo", "target", "variant", "metric", "label", "value", "unit", "reference", "dataset", "samples",
            "section", "conditions", "card_sha256", "source"]
PERF_COLS = ["repo", "target", "variant", "metric", "label", "value", "unit", "hardware", "section", "conditions",
             "card_sha256", "source"]


def source_url(r):
    return f"{HF}/{r['card']}/blob/{r['revision']}/{r['file']}#L{r['line']}"


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([source_url(r) if c == "source" else r.get(c, "") for c in cols])


# A card opens with this notice while its build gives poor or wrong output in vLLM; its accuracy values are not copied.
VLLM_NOTICE = re.compile(r"^>\s*\*\*This (?:build|file|repo(?:sitory)?)\b[^*\n]*\bvLLM\b[^*\n]*\*\*", re.M)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="/tmp/npu-benchmarks-cards", help="card download cache")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    ap.add_argument("--rejects", help="write a JSON summary of skipped numbers here")
    ap.add_argument("--accept-left-out", action="store_true", help="add new left-out names to left-out-names.tsv as open instead of stopping")
    ap.add_argument("--offline", action="store_true", help="reuse the card list from the last online run in --cache")
    ap.add_argument("--token-file", help="read the Hub token from this file (gated cards); never pass the token itself")
    a = ap.parse_args()
    index_path = os.path.join(a.cache, "index.json")
    if a.offline:
        index = json.load(open(index_path))
    else:
        index = fetch_cards(a.cache, hf_token(a.token_file))
        with open(index_path, "w") as f:
            json.dump(index, f)
    skipped = sorted((m["id"], f, why) for m in index for f, why in (m.get("skipped") or {}).items())
    repos = [m["id"] for m in index]
    targets = {r: target_of(r) for r in repos}
    ex = Extractor(repos, targets)
    card_sha = {}
    noticed = set()
    for m in sorted(index, key=lambda m: m["id"]):
        for fname in ("BENCHMARKS.md", "README.md"):
            p = os.path.join(m["dir"], fname)
            if os.path.exists(p):
                raw = open(p, "rb").read()
                card_sha[(m["id"], fname)] = hashlib.sha256(raw).hexdigest()
                text = raw.decode("utf-8")
                if fname == "README.md" and VLLM_NOTICE.search(text):
                    noticed.add(m["id"])
                ex.card(m["id"], targets[m["id"]], fname, m["sha"], text)
    known = read_left_out_names()
    new = sorted(k for k in ex.left_out if k not in known)
    if new and a.accept_left_out:
        known.update((k, "open") for k in new)
        with open(LEFT_OUT_NAMES, "w", encoding="utf-8") as f:
            f.write("reason\tname\tstatus\n" + "".join(f"{k[0]}\t{k[1]}\t{v}\n" for k, v in sorted(known.items())))
    elif new:
        print(f"STOP: {len(new)} names the reader does not know. Teach it to read them, or add them to {os.path.basename(LEFT_OUT_NAMES)}:")
        for k in new:
            print(f"  {k[0]}: {k[1]!r}, {sum(ex.left_out[k].values())} values, e.g. in {next(iter(ex.left_out[k]))}")
        raise SystemExit(3)
    waiting = [k for k in ex.left_out if known.get(k) == "open"]
    if waiting:
        print(f"{sum(sum(ex.left_out[k].values()) for k in waiting)} values under {len(waiting)} names wait for the reader (status open)")
    for r in ex.records:
        r["card_sha256"] = card_sha[(r["card"], r["file"])]
    keep = [r for r in ex.records if not SKIP_REPO.search(" ".join((r["repo"], r["variant"], r["label"], r["section"])))]
    recs = dedupe(keep)
    recs.sort(key=lambda r: (r["target"], r["repo"].lower()))
    acc = [r for r in recs if r["kind"] == "accuracy" and r["card"] not in noticed | WITHDRAWN_ACCURACY]
    perf = [r for r in recs if r["kind"] == "performance"]
    write_csv(os.path.join(a.out, "model-card-accuracy.csv"), ACC_COLS, acc)
    write_csv(os.path.join(a.out, "model-card-performance.csv"), PERF_COLS, perf)
    if a.rejects:
        with open(a.rejects, "w") as f:
            json.dump({t: {k: [n, ex.examples.get((t, k), [])] for k, n in v.most_common()}
                       for t, v in ex.rejects.items()}, f, indent=1, ensure_ascii=False)
    c = collections.Counter((r["target"], r["kind"]) for r in recs)
    print(f"{len(index)} cards, {len(acc)} accuracy rows, {len(perf)} performance rows")
    if noticed:
        print(f"{len(noticed)} cards carry a vLLM notice; their accuracy values are left out")
    if skipped:
        print(f"{len(skipped)} card files skipped:")
        for repo, fname, why in skipped:
            print(f"  {repo}/{fname}: {why}")
    for k, v in sorted(c.items()):
        print(f"  {k[0]:20s} {k[1]:12s} {v}")


if __name__ == "__main__":
    main()
