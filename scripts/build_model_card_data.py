#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build data/model-card-*.csv from the tables in public Xylolabs Hugging Face model cards.

Rows come from measurements printed in README.md or BENCHMARKS.md. A row pins the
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


HEADING = re.compile(r"^(#{1,6})[ \t]+(.*)")


def clean_doc(text):
    text = re.sub(r"\A---\n.*?\n---\n", blank, text, count=1, flags=re.S)
    text = re.sub(r"<!-- verbatim -->.*?<!-- /verbatim -->", blank, text, flags=re.S)
    text = re.sub(r"<!--.*?-->", blank, text, flags=re.S)
    text = re.sub(r"^```.*?^```", blank, text, flags=re.S | re.M)
    # Blank the history to keep source line numbers.
    lines = text.split("\n")
    replaced = 0
    for i, line in enumerate(lines):
        if heading := HEADING.match(line):
            level = len(heading[1])
            if level <= replaced:
                replaced = 0
            if not replaced and re.fullmatch(r"replaced files(?:\s+#+)?\s*", strip_md(heading[2]), re.I):
                replaced = level
        if replaced:
            lines[i] = ""
    return "\n".join(lines)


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
    r"pack layout|^quantization$|quantization summary|^quantizations$|variants$|"
    r"^memory budget$|^build configuration$|^context binary sizes$",
    re.I,
)
UPSTREAM_SECTION = re.compile(r"benchmark results|^evaluation results|model performance|^performance on|leaderboard", re.I)

MS_PER_TOKEN = r"ms/tok(?:en)?|ms per (?:output )?token"
KNOWN_UNITS = rf"kHz|Hz|B(?=\s|$|\))|img/min|img/s|images/min|J/img|s/img|s/step|it/s|decisions/s|forecasts/s|series/s|tok/s|tokens?/s|tokens per second|tok/sec|t/s|{MS_PER_TOKEN}|ms|s|sec|W|J/tok(?:en)?|mJ/tok|%|GiB|MiB|GB|MB|KB|FPS|fps|x|×|C|°C|dB"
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
             "pictures per second": "img/s", "picture per second": "img/s",
             "seconds per picture": "s/img", "second per picture": "s/img",
             "s/step": "s/step", "it/s": "it/s", "decisions/s": "decisions/s", "forecasts/s": "forecasts/s", "series/s": "series/s",
             "tok/s": "tok/s", "token/s": "tok/s", "tokens/s": "tok/s", "tokens per second": "tok/s", "tok/sec": "tok/s",
             "t/s": "tok/s", "j/tok": "J/tok", "j/token": "J/tok",
             "mj/tok": "mJ/tok", "fps": "FPS", "sec": "s", "s": "s", "ms": "ms", "w": "W", "×": "x", "x": "x",
             "°c": "C", "c": "C", "%": "%", "gib": "GiB", "mib": "MiB", "gb": "GB", "mb": "MB", "kb": "KB", "db": "dB"}
    return table.get(lu, u or "")


HEADER_UNIT = re.compile(rf"\((img/min|img/s|J/img|s/img|s/step|it/s|%|{MS_PER_TOKEN}|ms|s|W|J/tok(?:en)?|tok/s|tokens/s|tokens per second|GB|GiB|MB|MiB|FPS|fps|Hz|dB|x)\)", re.I)


def header_unit(h):
    m = HEADER_UNIT.search(h)
    if m:
        return norm_unit(m.group(1))
    m = re.search(rf"(?<![\w/])(tok/s|tokens?/s|tokens per second|pictures? per second|seconds? per picture|decisions/s|forecasts/s|series/s|{MS_PER_TOKEN}|ms|s|J/tok|W|MB|GB|GiB|MiB)\s*$", h, re.I)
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
            "throughput": ("tok/s", "img/min", "img/s", "it/s", "decisions/s", "forecasts/s", "series/s"), "energy_j_per_image": ("J/img",),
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
    if u in ("img/min", "img/s", "it/s", "decisions/s", "forecasts/s", "series/s"):
        return ("throughput", "performance")
    if u == "J/img":
        return ("energy_j_per_image", "performance")
    if u in ("s/img", "s/step"):
        return ("latency", "performance")
    if u == "tok/s":
        if re.search(r"dflash|\bmtp\b|speculative|drafter|draft|spec\b", l) and not re.search(r"plain|--spec 0", l):
            return ("spec_decode_tok_s", "performance")
        if re.search(r"prefill|\bpp\d*\b|prompt processing|prompt eval|prompt (?:speed|rate|throughput)", l) and not re.search(r"decode|\btg\d", l):
            return ("prefill_tok_s", "performance")
        if re.search(r"\bthroughput, \d+ users\b", l):
            return ("throughput", "performance")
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
    if re.search(r"\b(?:decision (?:mean )?kl|(?:mean|max) (?:dec(?:ision)?|option) kl)\b", l):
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
    if not u and re.fullmatch(r"(?:mean )?wql(?: \((?:live )?npu\)| (?:live )?npu)?", l):
        return ("fidelity", "accuracy")
    if re.search(r"\bwer\b|\bword error rate\b|\bwer_pct\b", l) or (l == "word errors" and u == "%"):
        return ("wer", "accuracy")
    if re.search(r"\bcer\b|\bcharacter error rate\b|^wrong characters\b", l):
        return ("cer", "accuracy")
    if re.search(r"ndcg|recall@|\br@\d+|mrr|map@|hit@|maxsim|\bnanofiqa\d*|\bnanonfcorpus\b|\bnanoscidocs\b|\bnanoscifact\b", l):
        return ("retrieval", "accuracy")
    if re.search(r"chrf", l):
        return ("chrf", "accuracy")
    if re.search(r"auc|pearson|spearman|rel-?l2|mase|prob delta|similarity (?:matrix )?error|rmse|\bmae\b|\bmse\b|max[_ ]abs|psnr|ssim|lpips|\bsnr\b|\(db\)|clip score|\bfid\b|bleu|chrf|rouge|\bf1\b|"
                 r"exact match|pass@|rel[- ]ln|(?:option )?prob(?:ability)? gap|prob mae|max err|error vs|\biou\b", l) or u == "dB":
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
    (r"\bde (?:kl|top-?1)\b", "German"),
    (r"kmmlu-pro", "KMMLU-Pro"),  # Korean exams, not a translation of MMLU
    (r"kmmlu", "KMMLU"),
    (r"(?<!k)mmlu-pro", "MMLU-Pro"),
    (r"(?<!k)mmlu", "MMLU"),
    (r"librispeech|test-clean", "LibriSpeech"),
    (r"fleurs", "FLEURS"),
    (r"kspon", "KsponSpeech"),
    (r"common ?voice", "Common Voice"),
    (r"\bnanoscifact\b", "NanoSciFact"),
    (r"\bnanonfcorpus\b", "NanoNFCorpus"),
    (r"\bnanoscidocs\b", "NanoSCIDOCS"),
    (r"\bnanofiqa2018\b", "NanoFiQA2018"),
    (r"\bnanofiqa\b", "NanoFiQA"),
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
             r"(?:(?:same-model|local|full|exact|full-gpu|native|upstream)\s+)*"
             r"(?:pytorch\s+|torch\s+|hf\s+|hugging face\s+(?:transformers\s+)?|transformers\s+|cpu\s+|mlx\s+|gguf\s+)?")


def _ref_rx(p):
    """'vs BF16', 'BF16 reference', 'with BF16 as the reference', 'BF16 is the KL reference', 'reference weights were BF16'."""
    return (_REF_LEAD + r"(?:" + p + r")\b"
            r"|\b(?:" + p + r")\s+(?:reference|baseline|teacher|logits|checkpoint|gguf)"
            r"|\bwith\s+(?:the\s+)?(?:(?:same-model|native|exact|full-gpu)\s+)?(?:" + p + r")(?:\s+\w+)?\s+as\s+(?:the\s+)?(?:kl\s+)?reference"
            r"|\b(?:" + p + r")(?:\s+\w+)?\s+(?:is|was)\s+the\s+(?:kl\s+|logit\s+|accuracy\s+)?reference"
            r"|\breference(?:\s+\w+)?\s+(?:is|are|was|were)\s+(?:the\s+)?(?:(?:native|exact|full-gpu)\s+)?(?:" + p + r")\b"
            r"|\bcompare[sd]?\b[^.]{0,40}?\bwith\s+(?:the\s+)?(?:" + p + r")\b"
            r"|\bagreement\s+with\s+(?:the\s+)?(?:" + p + r")\b"
            r"|\b(?:against|from)\s+(?:the\s+)?(?:original|upstream) weights in (?:" + p + r")\b"
            r"|\b(?:against|from)\s+(?:the\s+)?[\w.-]+['’]s (?:" + p + r")\s+weights\b"
            r"|\b(?:same|original)\s+(?:\w+\s+){0,2}(?:" + p + r")\s+(?:weights|log-probability bases)\b"
            r"|\b(?:against|reference)\s*:?\s+(?:the\s+)?(?:\w+\s+){0,2}(?:" + p + r")\s+(?:weights|log-probability bases)\b"
            r"|\bagainst\s+[\w.]+-(?:" + p + r")\b"
            r"|\breference logits?:?[^.]{0,60}?\b(?:" + p + r")\b(?!-)"
            r"|\bself-kl on (?:" + p + r")\b")


REFS = [
    (_ref_rx(r"fp32|float32|f32"), "FP32"),
    (_ref_rx(r"bf16|bfloat16"), "BF16"),
    (_ref_rx(r"fp16|float16"), "FP16"),

]


UPSTREAM_REF = re.compile(r"(?:against|vs\.?|to|reference:?|converted from)\s+(?:the\s+)?(?:upstream\s+)?(?!(?:fp32|bf16|fp16|f32|f16)/)[A-Za-z0-9-]+/[A-Za-z0-9._-]+", re.I)
FLOAT_PRECISION = r"fp32|float32|f32|bf16|bfloat16|fp16|float16|f16"
# A qualified reference column holds the reference model's own value.
REFERENCE_COLUMN = re.compile(r"\((?:ref(?:erence)?|baseline)\)", re.I)
ALTERNATIVE_REFS = re.compile(rf"\b(?:{FLOAT_PRECISION})\s*/\s*(?:hf\s+|pytorch\s+)?(?:{FLOAT_PRECISION})\b", re.I)
COMPOUND_REF = re.compile(
    r"\bbf16(?:\s+dense)?\s*(?:\+|and)\s*(?:(?:native|ocp)\s+)*(?:mxfp[48]|fp8)\b"
    r"|\b(?:mxfp[48]|fp8)\s*(?:\+|and)\s*(?:dense\s+)?bf16\b"
    r"|\b(?:mxfp[48]|fp8)\b[^.;:]{0,80}\b(?:dequantized|unpacked|cast|converted)\s+(?:to|as|into)\s+bf16\b",
    re.I,
)


COMBINED_MXFP4_REF = re.compile(
    r"\bmxfp4\s*(?:\+|/)\s*bf16\b|\bmxfp4 experts, [^.;:]{0,35}\bbf16\b",
    re.I,
)
PINNED_REF_FORMAT = re.compile(
    r"\breference(?: checkpoint)?\s*(?::|is)\s+[\w./ -]{1,180}?\s+in (FP8|BF16|FP32)\b", re.I,
)
UPSTREAM_WORDS = re.compile(
    _REF_LEAD + r"upstream\b|\bupstream (?:weights|reference|checkpoint)|\breference:\s*(?:the )?original weights\b", re.I)


def find_ref(*texts):
    """Read a specified precision ahead of a generic upstream label."""
    generic = False
    for t in texts:
        if not t:
            continue
        if COMBINED_MXFP4_REF.search(t):
            return "MXFP4 + BF16"
        if re.search(r"\breference weights (?:are|were) BF16/F16 GGUF\b", t, re.I):
            return "BF16/F16 GGUF"
        if re.search(r"\bMXFP8 reference dequantized to BF16\b|\bBF16 reference from the released MXFP8 model\b", t, re.I):
            return "MXFP8 dequantized to BF16"
        if ALTERNATIVE_REFS.search(t) or COMPOUND_REF.search(t):
            return ""
        if re.search(r"\bFP8 block-dequantized BF16 forward pass\b", t, re.I):
            return "FP8 dequantized to BF16"
        if re.search(r"\boriginal FP8 weights evaluated in FP32\b", t, re.I):
            return "FP8 (evaluated in FP32)"
        if re.search(r"\bBF16 (?:trunk )?\(?with (?:FP8 )?E4M3 Engram\b", t, re.I):
            return "BF16 with E4M3 Engram"
        if match := PINNED_REF_FORMAT.search(t):
            return match[1].upper()
        found = {name for rx, name in REFS if re.search(rx, t, re.I)}
        if len(found) == 1:
            return next(iter(found))
        if len(found) > 1:
            return ""
        if re.search(_ref_rx(r"fp8"), t, re.I):
            return "FP8"
        generic = generic or bool(UPSTREAM_REF.search(t) or UPSTREAM_WORDS.search(t))
    return "upstream weights" if generic else ""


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


ACCELERATOR_NAMES = {
    "qc-npu": re.compile(r"\bQCS[- ]?\d{4}\b|\bHexagon HTP v\d+\b", re.I),
    "deepx-dx-m1": re.compile(r"\bDX[- ]?[A-Z]+\d+\b", re.I),
    "tenstorrent-tensix": re.compile(r"\bBlackhole\b|\bp300c\b|\bWormhole\b", re.I),
}


def contradictory_device(target, hardware):
    if target not in ACCELERATOR_NAMES or not hardware:
        return False
    if re.match(r"\s*(?:CPU(?:-only)?\b|NVIDIA\b|Apple\b|AMD\b)", hardware, re.I):
        return True
    named = {chip for chip, rx in ACCELERATOR_NAMES.items() if rx.search(hardware)}
    if named and target not in named:
        return True
    if target == "qc-npu" and target in named:
        return not qc_npu_device(hardware) and not re.fullmatch(r"Hexagon HTP v68", hardware, re.I)
    if target == "deepx-dx-m1" and target in named:
        return not re.search(r"\bDX[- ]?M1\b", hardware, re.I)
    return target == "tenstorrent-tensix" and bool(re.search(r"\bWormhole\b", hardware, re.I))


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
    r"\bstock\b|vendor|official|\brtn\b|llama\.cpp|whisper\.cpp|deepx v\d|deepx's|deepx dx-m1 llm software|dx-rt|community|jesdga|"
    r"florian|redhat|neuralmagic|nvidia/|modelopt|intel/|autoround|gptqmodel|sglang|vllm|ollama|\bbefore\b|previous|"
    r"old pack|prior release|superseded|third[- ]party|rival|competitor|\bq4_k_m \(|tencent|\bpublished by\b|^raon-1-mini$",
    re.I,
)
OURS_ROW = re.compile(r"xylolabs|this pack|this repo|this model|this release|\bours\b", re.I)
DETAIL_COL0 = re.compile(
    r"^(item|prompt|prompt id|question|test case|sample|clip|clip id|utterance|image id|thinking item|logit prompt|"
    r"held-out image|text(?! pack\b)|shard|layer group|module|module group|tensor class|tensor|subsystem|seed|pair|path|"
    r"file or output|output|part|codename|model codename|sidecar|features|log-mel|weights \(host|prompt feed|"
    r"input|one \d|modality|category|subject|width|candidate|precision arm|regime|layer|"
    r"example|case|query|image|audio|video|episode|frame|chunk|block|graph|kernel|op|operator)\b",
    re.I,
)
VERTICAL_COL0 = re.compile(r"^(metric|measurement|property|benchmark|stage / metric|dataset / metric|metric \(|"
                           r"specification|quantity|statistic|stat|test|dataset)\b|^$", re.I)
VALUE_HDR = re.compile(r"^(value|values|result|results|measured|ours|xylolabs|this pack|this repo|this model|live|"
                       r"on-device|npu|after|now|current|dx-m1)\b", re.I)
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
    if re.search(r"\bstock\b|vendor|dx-rt|whisper\.cpp|llama\.cpp|deepx v\d|published", hl):
        return True
    return bool(re.match(r"^(q\d_k\w*|q8_0|q4_0|iq\d\w*|gguf|bf16|fp16|fp32|f16|pytorch|hf|transformers|reference|ref)\b", hl))


COMPARE_HDR_UNUSED = re.compile(r"(?:^|\b)(?:q\d_k(?:_[sml])?|q8_0|q4_0|iq\d\w*|gguf|bf16|fp16|fp32|f16|whisper\.cpp|llama\.cpp|"
                         r"vendor|stock|dx-rt|against|minus)\b(?!.*\b(?:this|ours|xylolabs)\b)", re.I)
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

RANGE_RE = re.compile(r"^\s*(\d[\d,]*(?:\.\d+)?)(?:\s*[-\u2013]\s*|\s+to\s+)(\d[\d,]*(?:\.\d+)?)\s*("
                      + KNOWN_UNITS + r")?\s*$", re.I)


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
    prose = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = HEADING.match(ln)
        if m:
            lvl = len(m.group(1))
            heads = [x for x in heads if x[0] < lvl] + [(lvl, strip_md(m.group(2)))]
            cur = []
            prose = []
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
                   "after": "\n".join(after), "own": " ".join(cur), "prose": tuple(prose)}
            cur = []
            i = j
            continue
        if ln.strip():
            if not ln.lstrip().startswith(("-", "*", ">", "![", "<")):
                cur.append(ln.strip())
                prose.append(ln.strip())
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
    "plain text, not plain decode", "text does not suit the model", "comparison deltas",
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
    pairs = re.search(r"\beach (?:cell shows|score gives) KL\b[^.]*\band top-1\b|"
                      r"\btop-1, shown after KL in each cell\b", about, re.I)  # "0.02561 / 96.60%"
    score = re.match(r"(KL) divergence\b|(Top-1) agreement \(%\)", about)  # the heading names the score, the columns only the text
    own_answers = about.startswith("Own answers ") and {"kl", "english", "korean", "top-1"} <= bare
    reply_kl = {"replies a", "replies b"} <= bare and re.search(
        r"\bKL columns are means\b|\bcolumns from replies A to chat are mean KL\b", about, re.I)
    for h in header:
        m = re.fullmatch(r"(wiki|held|chat|mean)_(kl|top1)", h.strip())
        if m:
            h = f"{RAW_NAMES[m[1]]} {'KL' if m[2] == 'kl' else 'top-1'}"
        elif pairs and re.fullmatch(r"Own answers|All answers|WikiText-2|Held-out", h):
            h = f"{'Own answers' if h == 'All answers' else h} KL / top-1"
        elif pairs and re.fullmatch(r"(English|Korean)( answers)?", h):
            h = f"Own answers in {h.split()[0]} KL / top-1"
        elif own_answers and h in ("English", "Korean"):
            h = f"Own answers in {h} KL"
        elif own_answers and h in ("KL", "Top-1"):
            h = f"Own answers {h}"
        elif reply_kl and h in ("Replies A", "Replies B"):
            h = f"KL, replies {h[-1]}"
        elif score and re.fullmatch(r"Answers|WikiText-2|Held-out|Mean", h):
            h = f"{'Own answers' if h == 'Answers' else h} {'KL' if score[1] else 'top-1 (%)'}"
        elif "one user" in bare and (m := re.fullmatch(r"Prompt of ([\d,]+) tokens|(One|Eight) users?", h)):  # speed in vLLM
            h = f"Prefill, {m[1]} tokens (tok/s)" if m[1] else "Decode, 1 user (tok/s)" if m[2] == "One" else "Throughput, 8 users (tok/s)"
        elif h == "Answers" and {"right", "wrong or incomplete"} <= bare:
            h = "Answers given"
        elif {"pp", "tg", "ttft"} <= bare:  # speed table of a tt-model bundle
            h = {"pp": "Prefill (tok/s)", "tg": "Decode (tok/s)", "ttft": "TTFT (ms)"}.get(h.strip().lower(), h)
        elif re.fullmatch(r"WikiText-2|Held-out text", h) and re.search(r"\bperplexity\b", about, re.I) and not re.search(r"\bKL\b", " ".join(header)):
            h = f"{h} perplexity"
        elif re.fullmatch(r"chat|held-out|\d+K tokens", h, re.I) and re.search(r"\blower perplexity is better\b", about, re.I):
            h = f"{h} perplexity"
        elif re.fullmatch(r"(WikiText-2|Chat|Held-out|Tool calls|Own replies|Code|Python|Long documents|Mean)(, \d loops?)?|Median \(mean of the three\)", h) and re.search(r"\bKL\b", about) \
                and re.search(r"\btop-1\b", " ".join(header), re.I) and not re.search(r"\bKL\b", " ".join(header)):
            h = re.sub(r"^(WikiText-2|Chat|Held-out|Tool calls|Own replies|Code|Python|Long documents|Mean|Median)", r"\1 KL", h)
        elif re.fullmatch(r"(Spatial|Object|Goal|L10|Combined)( \(\d+\))?", h) and re.search(r"\bLIBERO\b", about):
            h = f"LIBERO {h}, success"
        elif h == "Hz":
            h = "Rate (Hz)"
        elif h.casefold() == "scored rows":
            h = "Rows"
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


# A scalar at a known position in a table has a stricter grammar than a number in prose.
DECIMAL = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SIGNED = rf"[+−-]?{DECIMAL}"
SCALAR = re.compile(rf"({DECIMAL})\s*(%|ms|s|MiB|GiB|MB|GB|tok/s|tokens?/s|tokens per second|W|J/tok)?", re.I)
LOGIT_SCORE = re.compile(rf"({DECIMAL})\s*(%?)\s*(?:±\s*{DECIMAL}\s*%?|\[\s*{SIGNED},\s*{SIGNED}\s*\])")
PRIMARY_SCORE = re.compile(rf"({DECIMAL})(%?)(?:,\s*{SIGNED}\s*\[\s*{SIGNED},\s*{SIGNED}\s*\])?")
BENCHMARK_SCORE = re.compile(rf"({SIGNED})(%?)(†?)(?: \([^()]*\))?")
PRINTED_ENERGY = re.compile(rf"({DECIMAL})(?:\s+(and|to)\s+({DECIMAL}))?\s*(mJ|J)")
MINUTES_SECONDS = re.compile(r"(\d+)\s+min\s+(\d{1,2})\s+s")
PER_INPUT_ENERGY = re.compile(r"Energy per (query|passage|pair|image|page|text)", re.I)
TOKEN_BUCKET = re.compile(rf"(?:up to {DECIMAL}|{DECIMAL} to {DECIMAL})")
SENTENCE_SETS = ("KorSTS", "KLUE-STS", "STS benchmark")
RETRIEVAL_SETS = ("Ko-StrategyQA", "SciFact")


def joined(*parts):
    return " · ".join(dict.fromkeys(part for part in parts if part))


def sentences(prose):
    return re.split(r"(?<=\.)\s+(?=[A-Z])", prose)


def column_dataset(label):
    if re.search(r"^(?:KL,? )?(?:32K|32,768)(?:[- ]tokens?)?(?: perplexity)?$", label, re.I):
        return "32K text"
    return find_dataset(label)


def time_in_seconds(cell):
    if (m := MINUTES_SECONDS.fullmatch(cell)) and int(m[2]) < 60:
        return str(60 * int(m[1]) + int(m[2]))
    return ""


def split_parallel_rows(tb, header):
    """A Markdown cell can stack published builds with <br>, one value per build in each column."""
    if not re.fullmatch(r"quant(?:ization)?|build|file", header[0], re.I):
        return tb, []
    rows, skipped = [], []
    for line, raw in tb["rows"]:
        parts = [re.split(r"<br\s*/?>", cell, flags=re.I) for cell in raw]
        n = len(parts[0])
        if n == 1:
            rows.append((line, raw))
        elif len(parts) == len(header) and all(len(col) == n for col in parts):
            rows.extend((line, list(cells)) for cells in zip(*parts))
        else:
            skipped.append((line, raw[0]))
    return {**tb, "rows": rows}, skipped


def coreml_unit(text):
    units = set(re.findall(r"\b(?:Neural Engine|GPU|CPU)\b", text))
    return next(iter(units)) if len(units) == 1 else ""


def coreml_score_name(name):
    if name in SENTENCE_SETS:
        return "fidelity", f"{name} Spearman × 100", name
    for dataset in RETRIEVAL_SETS:
        if name.split(", ", 1)[0] == dataset:
            suffix = name[len(dataset):]
            return "retrieval", f"{dataset} nDCG@10 × 100{suffix}", dataset
    if name in ("Box AP", "AP50"):
        return "fidelity", name, ""
    return None


def pine_score_key(name):
    """Match the short labels in the README to the full table."""
    key = name.partition(" (")[0].lower()
    if key.startswith("automationbench"):
        return "automationbench 1.5" if "1.5" in key else "automationbench 1.0"
    return {"hle, text": "hle", "ifeval en": "ifeval", "kmmlu-pro 2026": "kmmlu-pro"}.get(key, key)


class MeasuredTable:
    """Read explicitly headed tables whose cell types and ownership are known."""

    def __init__(self, ex, tb, header, repo, target, fname, rev, section, intro):
        self.ex = ex
        self.header = header
        self.rows = [(n, [strip_md(c) for c in cells]) for n, cells in tb["rows"] if len(cells) == len(header)]
        self.repo, self.target, self.fname, self.rev = repo, target, fname, rev
        self.section = section
        self.heading = tb["heads"][-1][1] if tb["heads"] else ""
        self.caption = strip_md(tb["own"])
        self.prose = [strip_md(p) for p in tb["prose"]]
        self.after = [strip_md(p) for p in tb["after"].splitlines()]
        self.intro = intro
        setup = [s for p in intro for s in sentences(p) if re.search(r"\bmeasured on\b|^runtime stack uses|^target compile parameters", s, re.I)]
        self.setup = re.sub(r" \([0-9a-f]{7,40}\)", "", joined(*setup))

    def add(self, line, metric, label, value, unit="", *, variant="", conditions="", device="",
            repo=None, dataset="", samples="", reference="", summary=None, abbreviated=False):
        if not value:
            return
        kind = "accuracy" if metric in ("kl", "top1", "fidelity", "cosine", "retrieval", "answer_check", "eval_score", "mmlu") else "performance"
        hardware = device if re.match(r"\d+× Tenstorrent Blackhole", device) else hardware_for(self.target, device, variant, label, "") or device
        conditions = joined(conditions, hardware if kind == "accuracy" else "")
        if metric in ("decode_tok_s", "spec_decode_tok_s") and not conditions:
            self.ex.reject(self.target, "unclassified label", f"{label} without conditions = {value}")
            return
        self.ex.record(self.repo, repo or self.repo, self.target, self.fname, self.rev, line, self.section,
                       conditions, variant, label, metric, kind, value, unit, reference, dataset, samples, hardware)
        self.ex.records[-1].update(structured=True, summary=summary, abbreviated=abbreviated)

    def scalar(self, line, metric, label, cell, unit="", **meta):
        m = SCALAR.fullmatch(cell)
        if m and (not unit or not m[2] or norm_unit(m[2]) == unit):
            resolved = unit or norm_unit(m[2])
            if metric in ("ttft", "latency", "prefill_time") and resolved not in ("ms", "s"):
                self.ex.reject(self.target, "time without unit", f"{label} = {cell}")
                return
            self.add(line, metric, label, m[1].replace(",", ""), resolved, **meta)
        elif re.search(r"\d", cell):
            self.ex.reject(self.target, "no value read from the cell", f"{label} = {cell}")

    def pine_benchmarks(self):
        model = "Pine-1"
        full = self.header[:2] == ["Category", "Benchmark"]
        short = self.header[0] == "Benchmark" and self.caption.startswith("Percent, higher is better")
        if model not in self.header or not (full or short):
            return False
        model_col = self.header.index(model)
        setup = next((p.partition(", unless")[0].rstrip(".") for p in self.intro if p.startswith("BF16,")), "")
        prose = " ".join(self.prose)
        limits = {}
        if note := re.search(r"Output limits: ([^.]+)\.", prose):
            for group in note[1].split("; "):
                if limit := re.fullmatch(r"([\d,]+)(?: tokens)? for (?:the )?(.+)", group):
                    for name in re.split(r",\s*|\s+and\s+", limit[2]):
                        limits[name.lower()] = limit[1]
        for line, row in self.rows:
            name = row[1 if full else 0]
            cell = row[model_col]
            if name == "Params" or name.endswith("(ref)") or "‡" in cell or not re.search(r"\d", cell):
                continue
            token_limit = next((v for k, v in limits.items() if name.lower().startswith(k + " ") or name.lower() == k),
                               limits.get("rest", ""))
            conditions = joined(setup, f"{token_limit} output tokens at most" if token_limit else "")
            if (re.match(r"HAE-RAE|KoBEST|KMMLU \(MC|C-Eval", name)
                    and "ask for one letter with thinking off" in prose):
                conditions = joined(conditions, "Thinking off, one-letter answer, mean of three prompt wordings")
            csat = re.fullmatch(rf"(\d+ CSAT) \((?:(\d+) text questions, /|of )({DECIMAL})\)", name)
            if csat and "No model saw a picture" in prose:
                conditions = joined(conditions, "Text only", "High effort" if "thinking ran at high effort" in prose else "")
            if name == "AutomationBench (Zapier 60Q)" and "60Q uses version 1.0.6" in joined(*self.after):
                conditions = joined(conditions, "Version 1.0.6")
            if count := re.search(r"\b\d+ runs?\b", cell):
                conditions = joined(conditions, count[0])
            parts = re.fullmatch(r"(.*?) \((Inst / Prompt)\)", name)
            name = parts[1] if parts else name
            labels = [f"{name} ({mode})" for mode in parts[2].split(" / ")] if parts else [name]
            scores = cell.split(" / ") if parts else [cell]
            if len(labels) != len(scores):
                self.ex.reject(self.target, "no value read from the cell", f"{name} = {cell}")
                continue
            for i, (label, score) in enumerate(zip(labels, scores)):
                if not re.search(r"\d", score):
                    continue
                match = BENCHMARK_SCORE.fullmatch(score)
                if not match:
                    self.ex.reject(self.target, "no value read from the cell", f"{label} = {score}")
                    continue
                unit = match[2] or ("points" if csat else "%" if short else "")
                if not unit and name != "AA-Omniscience Index":
                    self.ex.reject(self.target, "score without a count or percent", f"{label} = {score}")
                    continue
                metric = "mmlu" if name == "MMLU-Pro" else "eval_score"
                samples = f"{csat[2]} questions" if csat and csat[2] else find_samples(name)
                self.add(line, metric, label, match[1].replace("−", "-").replace(",", ""), unit,
                         variant=model, conditions=joined(conditions, "Earlier grader" if match[3] else ""),
                         dataset=find_dataset(name) or name, samples=samples,
                         summary=("pine", pine_score_key(name), i), abbreviated=short)
        return True

    def coreml_energy(self, line, label, cell, input_kind, **meta):
        match = PRINTED_ENERGY.fullmatch(cell)
        if not match:
            if re.search(r"\d", cell):
                self.ex.reject(self.target, "no value read from the cell", f"{label} = {cell}")
            return
        first, second = (match[i].replace(",", "") if match[i] else "" for i in (1, 3))
        meta["conditions"] = joined(meta.get("conditions", ""), self.ex.energy_note)
        metric = "energy_j_per_image" if input_kind == "image" else "energy_j_per_input"
        unit = match[4] + "/" + ("img" if input_kind == "image" else input_kind)
        if match[2] == "and":
            conditions = meta.pop("conditions", "")
            for i, value in enumerate((first, second), 1):
                self.add(line, metric, label, value, unit, conditions=joined(conditions, f"round {i}"), **meta)
        elif match[2] == "to":
            self.add(line, metric, f"{label} (observed range)", f"{first}-{second}", unit, **meta)
        else:
            self.add(line, metric, label, first, unit, **meta)

    def coreml_score(self, line, name, cell, *, variant, device, abbreviated=False):
        metric, label, dataset = coreml_score_name(name)
        match = PRIMARY_SCORE.fullmatch(cell)
        if not match:
            if re.search(r"\d", cell):
                self.ex.reject(self.target, "no value read from the cell", f"{name} = {cell}")
            return
        protocols = [p for p in self.prose if re.search(r"Spearman|nDCG@10|pycocotools", p, re.I)]
        notes = " ".join(s for p in protocols for s in sentences(p) if not re.search(r"\binterval\b|without reranking", s, re.I))
        original_index = name.endswith(", index of the original")
        dataset = dataset or ("COCO" if "COCO" in notes else "DocLayNet" if "DocLayNet" in notes else "")
        sample_note = re.search(rf"\b{re.escape(dataset)}\s*\(([^()]*)\)", notes) if dataset else None
        samples = ""
        if sample_note:
            if m := re.search(rf"({DECIMAL})\s+(pairs|queries)\b", sample_note[1]):
                samples = f"{m[1]} {m[2]}"
            elif name in SENTENCE_SETS and (m := re.search(rf",\s*({DECIMAL})$", sample_note[1])):
                samples = f"{m[1]} pairs"
        elif name in ("Box AP", "AP50"):
            m = re.search(rf"({DECIMAL}) (images|pages)\b", notes)
            samples = m[0] if m else ""
        if not re.search(r"(?:x|×) 100", notes, re.I) and name not in ("Box AP", "AP50") and float(match[1].replace(",", "")) <= 1:
            label = label.replace(" × 100", "")
        if original_index:
            protocols = [s for p in self.intro for s in sentences(p) if "compared only on texts" in s]
            notes = joined(self.caption, *protocols)
        reference = "FP32" if re.search(r"\bFP32\b", joined(notes, *self.intro, *self.header), re.I) else ""
        self.add(line, metric, label, match[1].replace(",", ""), match[2], variant=variant, device=device,
                 conditions=joined(notes, "Index made by the original FP32 model" if original_index else ""),
                 dataset=dataset, samples=samples, reference=reference,
                 summary=("coreml score", label, device), abbreviated=abbreviated)

    def package_repo(self, cell):
        """A named build must match a public package in the card index."""
        if m := re.match(r"(?:Xylolabs/)?([\w.-]+)", cell):
            repo = f"Xylolabs/{m[1]}"
            group = lambda name: re.sub(r"(?:-ctx[\d,]+)?-CoreML$", "", name, flags=re.I)
            if self.ex.targets.get(repo) == "coreml" and group(repo) == group(self.repo):
                return repo
        return None

    def coreml_language_model(self):
        h = self.header
        device = ("Apple Neural Engine + CPU"
                  if re.search(r"\bNeural Engine and the CPU through Core ML\b", joined(*self.intro)) else "Neural Engine")
        if h[:4] == ["Build", "Context", "Prefill, tokens/s", "Answer, tokens/s"]:
            fill = re.search(r"\bthe first number is for up to ([\d,]+) tokens, "
                             r"the second for more than ([\d,]+)(?: tokens)?\.", joined(*self.after), re.I)
            for line, row in self.rows:
                repo = self.package_repo(row[0])
                if repo is None:
                    continue
                if not re.fullmatch(r"[\d,]+", row[1]):
                    continue
                context = f"Context {row[1]} tokens"
                self.ex.coreml_contexts[repo] = context
                variant = joined(row[0], context)
                speed = joined(context, self.setup, *(s for s in sentences(self.caption) if "tokens per second" in s))
                for i, (metric, label) in enumerate((("prefill_tok_s", "Prefill"), ("decode_tok_s", "Decode")), 2):
                    pair = re.fullmatch(rf"({DECIMAL}) to ({DECIMAL})", row[i])
                    speeds = [(row[i], speed, "")]
                    if fill and pair:
                        last_first = int(fill[2].replace(",", "")) + 1
                        speeds = [
                            (pair[1], joined(speed, f"up to {fill[1]} tokens in use"), f"up to {fill[1]}"),
                            (pair[2], joined(speed, f"more than {fill[2]} tokens in use"), f"{last_first:,} to {row[1]}"),
                        ]
                    for value, conditions, bucket in speeds:
                        summary = ("coreml language", metric)
                        self.scalar(line, metric, label, value, "tok/s", repo=repo, variant=variant,
                                    conditions=conditions, device=device, summary=(*summary, bucket) if bucket else summary)
                reference = "FP32" if re.search(r"original .*\bFP32\b", joined(*self.intro), re.I) else ""
                sample = re.search(rf"({DECIMAL} rows) per language", self.caption)
                for name, cell in zip(h[4:], row[4:]):
                    if name.startswith("KL, "):
                        dataset = name.removeprefix("KL, ")
                        self.scalar(line, "kl", name, cell, repo=repo, variant=variant, dataset=dataset,
                                    reference=reference, samples=sample[1] if sample else "",
                                    conditions=joined(context, next(iter(sentences(self.caption)), "")),
                                    device=device, summary=("coreml language", "kl", dataset))
            return True
        if h == ["Tokens so far, prompt and answer", "Answer", "Reading a prompt"]:
            for line, (bucket, answer, prefill) in self.rows:
                if not TOKEN_BUCKET.fullmatch(bucket):
                    continue
                for metric, label, cell in (("decode_tok_s", "Decode", answer), ("prefill_tok_s", "Prefill", prefill)):
                    self.scalar(line, metric, label, cell, variant=self.repo.split("/", 1)[1], device=device,
                                conditions=joined(self.ex.coreml_contexts.get(self.repo, ""), f"{bucket} tokens in use"),
                                summary=("coreml language", metric, bucket), abbreviated=True)
            return True
        if h[0] == "Prompt" and re.fullmatch(r"(?:Time to )?First word", self.heading, re.I):
            for line, row in self.rows:
                if not re.fullmatch(r"[\d,]+ tokens", row[0]):
                    continue
                for build, cell in zip(h[1:], row[1:]):
                    if repo := self.package_repo(build):
                        self.scalar(line, "ttft", "Time to first word", cell, repo=repo, variant=build,
                                    device=device, conditions=joined(self.ex.coreml_contexts.get(repo, ""),
                                                                            f"Prompt: {row[0]}", self.caption, *self.after[:1]),
                                    summary=("first word", row[0]))
            return True
        if h[:2] == ["Package", "Context"] and any(c.startswith("First word, ") for c in h[2:]):
            for line, row in self.rows:
                if not (repo := self.package_repo(row[0])):
                    continue
                conditions = joined(f"Context {row[1]}", self.caption)
                for label, cell in zip(h[2:], row[2:]):
                    if m := re.fullmatch(r"First word, ([\d,]+)-token prompt", label):
                        prompt = f"{m[1]} tokens"
                        self.scalar(line, "ttft", "Time to first word", cell, repo=repo, variant=row[0],
                                    device="Neural Engine", conditions=joined(conditions, f"Prompt: {prompt}"),
                                    summary=("first word", prompt), abbreviated=True)
                    elif label == "Answer" and re.search(r"tok(?:en)?s?/s", cell):
                        self.scalar(line, "decode_tok_s", "Decode", cell, "tok/s", repo=repo, variant=row[0],
                                    device="Neural Engine", conditions=conditions, summary=("coreml language", "decode_tok_s"),
                                    abbreviated=True)
            return True
        if h == ["Text", "KL divergence from the original", "Same most likely token"]:
            for line, (dataset, kl, top1) in self.rows:
                reference = "FP32" if re.search(r"original in FP32", joined(*self.after), re.I) else ""
                for metric, label, cell, unit in (("kl", f"KL, {dataset}", kl, ""), ("top1", "Same most likely token", top1, "%")):
                    self.scalar(line, metric, label, cell, unit, dataset=dataset, reference=reference,
                                device="Neural Engine", conditions=joined(*self.after[:1]),
                                summary=("coreml language", metric, dataset), abbreviated=True)
            return True
        return False

    def coreml_packages(self):
        h = self.header
        if h[0] == "Test set" and any(own_build(c) for c in h[1:]) and any(coreml_score_name(r[0]) for _, r in self.rows):
            comparison = "can't embed the passages" in self.caption
            fallback_device = "Neural Engine" if any("compared on the Neural Engine" in p for p in self.intro) else ""
            for line, row in self.rows:
                if coreml_score_name(row[0]):
                    for build, cell in zip(h[1:], row[1:]):
                        if own_build(build):
                            self.coreml_score(line, row[0], cell, variant=build, device=coreml_unit(build) or fallback_device,
                                              abbreviated=comparison and ", index of the original" not in row[0])
            return True
        if h[:3] == ["End token", "Runs on", "Wrong"] and h[3:] == ["Lowest cosine"] and "wrong means a cosine" in self.caption:
            count_note = next((s for s in sentences(self.caption) if "wrong means" in s), self.caption)
            m = re.search(rf"{DECIMAL} passages\b", count_note)
            for line, (variant, device, wrong, cosine) in self.rows:
                meta = dict(variant=variant, device=device, conditions=count_note, samples=m[0] if m else "")
                reference = find_ref(count_note)
                self.scalar(line, "fidelity", "Passages below the cosine threshold (count)", wrong, reference=reference, **meta)
                self.scalar(line, "cosine", "Lowest cosine", cosine, reference=reference, **meta)
            return True
        has_score = any(coreml_score_name(c) for c in h)
        has_energy = any(PER_INPUT_ENERGY.fullmatch(c) or c == "Energy above idle" for c in h)
        if h[0] not in ("Build", "Pages") or not (has_score or has_energy):
            return False
        if not any(own_build(row[0]) or (h[0] == "Pages" and own_build(row[1])) for _, row in self.rows):
            return False
        named_inputs = [m[1].lower() for c in h if (m := PER_INPUT_ENERGY.fullmatch(c))]
        single_input = named_inputs[0] if len(named_inputs) == 1 else ""
        shortened = self.fname == "README.md" and h[0] != "Pages"
        for line, row in self.rows:
            variant = row[0]
            device = row[1] if h[1] == "Runs on" else "Neural Engine"
            if h[:2] == ["Pages", "Image encoder"] and re.search(r"\btext in MLX\b", self.caption, re.I):
                device = "Apple M4 (Neural Engine encoder, MLX text)"
            if not (own_build(variant) or (h[0] == "Pages" and own_build(row[1]))):
                continue
            if h[1] == "Runs on" and not coreml_unit(device):
                continue
            dateline = next((p for p in self.after if "rows are from" in p), "")
            conditions = joined(self.caption, self.setup if self.fname == "BENCHMARKS.md" else "", dateline)
            last_input = single_input
            for name, cell in zip(h[1:], row[1:]):
                meta = dict(variant=variant, device=device, conditions=conditions)
                if coreml_score_name(name):
                    self.coreml_score(line, name, cell, variant=variant, device=device, abbreviated=self.fname == "README.md")
                elif m := PER_INPUT_ENERGY.fullmatch(name):
                    last_input = m[1].lower()
                    self.coreml_energy(line, name, cell, last_input, **meta,
                                       summary=("coreml input", name, device), abbreviated=self.fname == "README.md" and h[0] != "Pages")
                elif name == "Energy above idle" and single_input:
                    self.coreml_energy(line, f"{name} per {single_input}", cell, single_input, **meta)
                elif name in ("Query", "Passage") and "Energy is per text" in self.caption:
                    label = f"Energy per {name.lower()}"
                    self.coreml_energy(line, label, cell, name.lower(), **meta, summary=("coreml input", label, device), abbreviated=True)
                elif re.fullmatch(r"(?:(?:CPU|Mean|Median) )?Time(?: per \w+)?", name, re.I):
                    label = f"{name} per {last_input}" if last_input and " per " not in name else name
                    summary_label = re.sub(r"^Mean time", "Time", label)
                    self.scalar(line, "latency", label, cell, **meta, summary=("coreml input", summary_label, device),
                                abbreviated=shortened)
        return True

    def coreml_length_buckets(self):
        h = self.header
        if not re.fullmatch(r"Tokens(?: in the (text|pair))?", h[0]):
            return False
        input_kind = h[0].split()[-1] if " in the " in h[0] else "text"
        device = "Neural Engine" if "Neural Engine" in joined(self.caption, *self.intro) else ""
        if not device:
            return False
        energy_label, time_label = f"Energy per {input_kind}", f"Time per {input_kind}"
        if all(TOKEN_BUCKET.fullmatch(c) for c in h[1:]) and {row[0] for _, row in self.rows} == {"Time", "Energy"}:
            for line, row in self.rows:
                for bucket, cell in zip(h[1:], row[1:]):
                    bucket = bucket.replace("up to ", "1 to ")
                    meta = dict(variant=bucket + " tokens", conditions=joined(self.caption, bucket + " tokens"),
                                device=device, abbreviated=True)
                    if row[0] == "Time":
                        self.scalar(line, "latency", time_label, cell, **meta, summary=("token bucket", bucket, time_label))
                    else:
                        self.coreml_energy(line, energy_label, cell, input_kind, **meta, summary=("token bucket", bucket, energy_label))
            return True
        if not (h[1:] == ["Energy", "Time"] or any(own_build(c) for c in h[1:])):
            return False
        for line, row in self.rows:
            bucket = row[0]
            if not TOKEN_BUCKET.fullmatch(bucket):
                continue
            if h[1:] == ["Energy", "Time"]:
                energy, latency = row[1:]
            else:
                cell = next(row[i] for i, c in enumerate(h) if own_build(c))
                m = re.fullmatch(r"(.*\b(?:mJ|J)),\s*(.*)", cell)
                if not m:
                    if re.search(r"\d", cell):
                        self.ex.reject(self.target, "no value read from the cell", f"Energy and time per {input_kind} = {cell}")
                    continue
                energy, latency = m.groups()
            meta = dict(variant=bucket + " tokens", conditions=joined(self.caption, bucket + " tokens", self.setup), device=device)
            self.coreml_energy(line, energy_label, energy, input_kind, **meta, summary=("token bucket", bucket, energy_label))
            self.scalar(line, "latency", time_label, latency, **meta, summary=("token bucket", bucket, time_label))
        return True

    def generation_checks(self):
        h = self.header
        if h == ["Run", "Decode tokens/s"] and re.search(r"\bdecode speed for one request\b", self.caption, re.I):
            device = drafter_hardware(self.caption)
            if not device:
                return False
            for line, (run, speed) in self.rows:
                if run.isdigit():
                    self.scalar(line, "decode_tok_s", "Decode", speed, "tok/s", variant=f"Run {run}", device=device,
                                conditions="Single request, plain decode")
            return True
        if h == ["File", "Answers", "Tokens/s", "GPUs", "Memory"] and self.target == "exl3":
            if self.heading != "Checks and speed" or not re.search(r"\bEXL3 checks are text-only\b", joined(*self.after)):
                return False
            for line, (build, answers, speed, gpu, _) in self.rows:
                if self.ex.variant_repo(self.repo, self.target, build, build) != self.repo or not re.fullmatch(
                        r"Xylolabs EXL3 [\d.]+ bpw", build):
                    continue
                variant = build.removeprefix("Xylolabs ")
                device = drafter_hardware(gpu)
                conditions = "Text-only prompt checks in ExLlamaV3 and TabbyAPI"
                if re.fullmatch(r"\d+/\d+", answers):
                    self.add(line, "answer_check", "Answers", answers, variant=variant, conditions=conditions, device=device)
                if device:
                    self.scalar(line, "throughput", "Output speed", speed, "tok/s", variant=variant,
                                conditions=conditions, device=device)
            return True
        return False

    def mlx_draft_acceptance(self):
        h = self.header
        if (not self.heading.startswith("MTP Speculative Decoding Acceptance") or h[0] != "K"
                or not h[1].startswith("Acceptance") or h[2:] != ["Mean len", "Parity vs MTP-off"]):
            return False
        main = re.search(r"\bMeasured on (?:Xylolabs/)?([\w.-]+-MLX-\d+bit)\b", self.caption, re.I)
        if main and main[1].casefold() != self.repo.rsplit("/", 1)[-1].casefold():
            self.ex.reject(self.target, "tested a different release", f"{self.repo} {main[1]}")
            return True
        # Per-release cards also report a run without a separate main-model name.
        if not self.caption or "oMLX" not in self.caption or not (main or "accepted / drafted" in self.caption):
            return False
        for line, (depth, acceptance, mean, parity) in self.rows:
            if not depth.isdigit():
                continue
            meta = dict(variant=f"K {depth}", conditions=self.caption, device=drafter_hardware(self.caption))
            match = re.fullmatch(rf"({DECIMAL})% \(\d+/\d+\)", acceptance)
            if match:
                self.scalar(line, "spec_acceptance", "Acceptance", match[1], "%", **meta)
            self.scalar(line, "spec_acceptance", "Tokens per round", mean, "tok/round", **meta)
            if re.fullmatch(r"\d+/\d+", parity):
                self.add(line, "answer_check", "Parity vs MTP-off", parity, reference="MTP off",
                         samples=f"{parity.split('/')[-1]} prompts", **meta)
        return True

    def tensix_regimes(self):
        h = self.header
        device = self.tenstorrent_device()
        if not device or h[:3] != ["Regime", "Context", "Throughput"] or h[-2:] != ["Power (4-chip)", "Energy"]:
            return False
        for line, row in self.rows:
            regime, context, speed = row[:3]
            if not re.match(r"^(?:Decode|Prefill) \(\b", regime):
                continue
            conditions = joined(f"Context: {context} tokens", self.setup, *self.after[:1])
            meta = dict(variant=regime, conditions=conditions, device=device)
            prefill = regime.startswith("Prefill")
            rate, _, time = speed.partition(" (")
            self.scalar(line, "prefill_tok_s" if prefill else "decode_tok_s",
                        "Prefill" if prefill else "Decode", rate, "tok/s", **meta)
            if time.endswith(" TTFT)"):
                self.scalar(line, "ttft", "TTFT", time.removesuffix(" TTFT)"), **meta)
            if "Median" in h:
                measurement = row[h.index("Median")]
                if prefill and measurement.endswith(" TTFT"):
                    self.scalar(line, "ttft", "TTFT (median)", measurement.removesuffix(" TTFT"), **meta)
                elif not prefill:
                    self.scalar(line, "decode_tok_s", "Decode (median)", measurement, "tok/s", **meta)
            self.scalar(line, "power_w", "Power (4-chip)", row[-2], "W", **meta)
            self.scalar(line, "energy_j_per_tok", "Energy", row[-1], "J/tok", **meta)
        return True

    def prompt_timings(self):
        h = self.header
        if self.target == "deepx-dx-m1" and h == ["Metric", "Value"] and "First token:" in self.caption:
            measurements = [(line, cell) for line, (name, cell) in self.rows if name == "First token with --prefill"]
            if measurements:
                # The caller still reads the unrelated measurements in this summary table.
                for line, cell in measurements:
                    pair = re.fullmatch(rf"({DECIMAL}) ms \(without: ({DECIMAL}) ms(?:; [^()]+)?\)", cell)
                    if pair:
                        for mode, value in (("--prefill", pair[1]), ("token by token", pair[2])):
                            self.scalar(line, "ttft", "TTFT", value, "ms", variant=mode, conditions=self.caption,
                                        device=TARGET_HW[self.target], summary=("prompt mode", mode), abbreviated=True)
                return False
        ttft_label = re.compile(r"TTFT|Time to first token", re.I)
        if h in (["Prompt tokens", "TTFT"], ["Prompt tokens", "TTFT", "Decode"]) and "per length" in self.caption and self.tenstorrent_device():
            for line, (length, time, *rates) in self.rows:
                if not re.fullmatch(r"[\d,]+", length):
                    continue
                variant = f"Prompt {length} tokens"
                meta = dict(variant=variant, conditions=joined(variant, self.caption, self.setup))
                meta["device"] = self.tenstorrent_device()
                self.scalar(line, "ttft", "TTFT", time, **meta)
                if rates:
                    self.scalar(line, "decode_tok_s", "Decode", rates[0], "tok/s", **meta)
            return True
        if self.target == "deepx-dx-m1" and h[0] in ("Prompt", "Prompt mode") and ttft_label.fullmatch(h[1]) and (
                "--prefill" in self.heading or h[0] == "Prompt mode"):
            for line, row in self.rows:
                variant = row[0]
                if not re.match(r"Token by token\b|--prefill\b", variant, re.I):
                    continue
                mode = "--prefill" if variant.startswith("--prefill") else "token by token"
                study = joined(self.caption, *(p for p in self.after if "TTFT starts after" in p))
                self.scalar(line, "ttft", "TTFT", row[1], variant=variant, conditions=study, device=TARGET_HW.get(self.target, ""),
                            summary=("prompt mode", mode), abbreviated=self.fname == "README.md")
                for c, cell in zip(h[2:], row[2:]):
                    if c == "Text NPU memory":
                        self.scalar(line, "memory", c, cell, variant=variant, conditions=study, device=TARGET_HW.get(self.target, ""))
            return True
        if h == ["Start", "Kernels built", "Until the server listens"] and self.tenstorrent_device():
            for line, (stage, kernels, elapsed) in self.rows:
                meta = dict(variant=stage, conditions=joined(self.setup, f"{kernels} kernels built"), device=self.tenstorrent_device())
                label = "Time until the server listens"
                if seconds := time_in_seconds(elapsed):
                    self.add(line, "latency", label, seconds, "s", **meta)
                else:
                    self.scalar(line, "latency", label, elapsed, "s", **meta)
            return True
        return False

    def tenstorrent_device(self):
        if m := re.search(r"(\d+)\s*[x×]\s*Tenstorrent Blackhole", self.setup):
            return f"{m[1]}× Tenstorrent Blackhole p300c"
        return ""

    def drafter_runs(self):
        h = self.header
        about = joined(self.heading, *self.prose)
        if not re.search(r"\bdrafter\b", about, re.I):
            return False
        if h[:2] == ["Main model", "Prompts per text"] and "Tokens per round" in self.caption:
            speed_setup = next((sentences(p)[0] for p in self.prose if p.startswith("Speed with")), "")
            speed_setup = re.sub(r"^Speed with the card's drafter command and \w+, against the same command without the drafter:\s*",
                                 "", speed_setup)
            speed_setup = re.sub(r", \w+ prompts per text\b", "", speed_setup)
            for line, row in self.rows:
                if not re.fullmatch(r"(?:I?Q)[A-Z0-9_]+", row[0]) or not row[1].isdigit():
                    continue
                for dataset, cell in zip(h[2:], row[2:]):
                    conditions = joined(f"{dataset}, {row[1]} prompts", sentences(self.caption)[0], public_gpu_name(speed_setup))
                    self.scalar(line, "spec_acceptance", "Tokens per round", cell, "tok/round",
                                variant=row[0], conditions=conditions, device=drafter_hardware(speed_setup))
            return True
        short = {"Without", "With"} <= set(h) and "output tokens per second" in self.caption
        if not short and not {"Tokens/s without", "Tokens/s with"} <= set(h):
            return False
        if h[0] not in ("Main model", "Set", "Mode", "Text"):
            return False
        speed_setup = next((sentences(p)[0] for p in self.prose if p.startswith(("The speed runs used", "Speed with", "The table gives output tokens"))), "")
        for line, row in self.rows:
            fields = dict(zip(h, row))
            if h[0] == "Main model" and not re.fullmatch(r"(?:I?Q)[A-Z0-9_]+", row[0]):
                continue
            workload = fields.get("Text") or fields.get("Set", "")
            mode = fields.get("Mode", "")
            requests = fields.get("Requests", "")
            variant = joined(fields.get("Main model", ""), mode, workload)
            if other_build(variant):
                continue
            parallel = (f"{requests} concurrent requests" if requests and requests != "1"
                        else "1 request" if requests == "1" else "")
            workload_note = joined(workload, mode, parallel, f"{fields['Questions']} questions" if "Questions" in fields else "")
            single_request = requests == "1" or (not requests and "one request at a time" in speed_setup.lower())
            base_metric = "decode_tok_s" if single_request else "throughput"
            device = drafter_hardware(speed_setup)
            for state, metric in (("without", base_metric), ("with", "spec_decode_tok_s")):
                cell = fields.get(state.title() if short else f"Tokens/s {state}", "")
                label = f"Decode {state} drafter"
                setup = speed_setup
                if state == "without":
                    setup = re.sub(r" (?:and|with) \d+ drafted tokens\b", "", setup)
                    if setup.startswith("Speed with the card's drafter command"):
                        setup = setup.partition(": ")[2]
                conditions = joined(workload_note, public_gpu_name(setup))
                self.scalar(line, metric, label, cell, "tok/s", variant=variant, device=device, conditions=conditions,
                            summary=(label, workload, requests), abbreviated=short)
                time_label = f"First token {state} (s)"
                if time_label in fields:
                    self.scalar(line, "ttft", f"TTFT {state} drafter", fields[time_label], "s", variant=variant,
                                device=device, conditions=conditions)
            if "Tokens per round" in fields:
                self.scalar(line, "spec_acceptance", "Tokens per round", fields["Tokens per round"], "tok/round",
                            variant=variant, conditions=joined(workload_note, public_gpu_name(speed_setup)), device=device)
        return True

    def decision_benchmarks(self):
        h = self.header
        if h[0] == "Measure" and any(c.startswith("Paired ") and c.endswith(" interval") for c in h):
            known_release = bool(re.fullmatch(r"Xylolabs/LingDT-Decision-Fast(?:-[\d.]+)?-GGUF", self.repo))
            cols = [i for i, name in enumerate(h) if own_build(name) or (known_release and name == "5.18 GB")]
            if len(cols) != 1:
                self.ex.reject(self.target, "ambiguous comparison artifact", f"{self.repo} paired score table")
                return True
            description = joined(*self.intro[:1], self.caption)
            sample = re.search(r"([\d,]+) prompts per task and language", description)
            self.ex.decision_setup = description if sample else self.ex.decision_setup
            condition = self.ex.decision_setup or description
            sample = re.search(r"([\d,]+) prompts per task and language", condition)
            for line, row in self.rows:
                lang = row[h.index("Language")] if "Language" in h else ""
                n = sample[1] if sample else ""
                if n and not lang and re.search(r"English and Chinese equal", condition):
                    n = str(2 * int(n.replace(",", "")))  # the caption describes exactly two languages
                self.scalar(line, "fidelity", row[0], row[cols[0]], "%",
                            variant=f"Xylolabs {h[cols[0]]}" if known_release else h[cols[0]],
                            reference="BF16" if "BF16 weights" in condition else "",
                            conditions=joined(lang, condition), samples=f"{n} prompts" if n else "",
                            summary=("decision score", row[0].lower(), lang))
            return True
        short_labels = {"Single error": "Single-choice probability error", "Multi error": "Multi-choice probability error",
                        "Single agreement": "Single-choice agreement", "Multi agreement": "Multi-choice agreement"}
        if h[0] == "File" and short_labels.keys() <= set(h) and "compare with the reference" in self.caption:
            for line, row in self.rows:
                if OURS_ROW.search(row[0]):
                    for label, cell in zip(h[2:], row[2:]):
                        name = short_labels.get(label, label)
                        self.scalar(line, "fidelity", name, cell, "%", variant=row[0], conditions=self.caption,
                                    summary=("decision score", name.lower(), ""), abbreviated=True)
            return True
        if h[:4] == ["Placement", "File", "Trial prompts/s", "Median prompts/s"]:
            for line, row in self.rows:
                device, owner = row[:2]
                if not own_build(owner):
                    continue
                device = (device_with_count(device) or (device,))[0]
                meta = dict(variant=row[0], conditions=self.caption, device=device)
                for i, cell in enumerate(row[2].split(", "), 1):
                    self.scalar(line, "throughput", f"Trial {i} prompts/s", cell, "prompts/s", **meta)
                self.scalar(line, "throughput", "Median prompts/s", row[3], "prompts/s", **meta)
                for label, cell in zip(h[4:], row[4:]):
                    if label in ("Median peak RSS (MiB)", "Median peak VRAM (MiB)"):
                        self.scalar(line, "memory", label, cell, "MiB", **meta)
            return True
        return False

    def live_silicon(self):
        h = self.header
        if h[:3] == ["Evaluation", "Pass / Total", "At Token Limit"] and re.search(r"\blive HTP v68 silicon\b", self.caption, re.I):
            for line, row in self.rows:
                if other_build(row[0]) or not re.search(r"\blive HTP v68\b", row[0], re.I) or re.search(
                        r"\b(?:pytorch|bf16|fp32|fp16|reference)\b", row[0], re.I):
                    continue
                m = re.fullmatch(rf"(\d+)\s*/\s*(\d+)(?:\s+\({DECIMAL}%\))?", row[1])
                if m:
                    conditions = joined(self.caption, row[3] if len(row) > 3 else "")
                    meta = dict(variant=row[0], conditions=conditions, samples=f"{m[2]} prompts")
                    value = f"{m[1]}/{m[2]}"
                    self.add(line, "answer_check", "Pass / Total", value, **meta, summary=("live pass count", value))
                    self.scalar(line, "fidelity", "Answers at the token limit (count)", row[2], **meta)
            return True
        if h[:3] == ["Hardware", "Precision", "QNN Binaries"]:
            for line, row in self.rows:
                if not qc_npu_device(row[0]) or other_build(row[1]):
                    continue
                variant = row[1]
                meta = dict(variant=variant, conditions=self.caption, device=row[0], abbreviated=True)
                for name, cell in zip(h[3:], row[3:]):
                    if m := re.fullmatch(r"(pp|tg)(\d+) \(tokens/s\)", name):
                        metric = "prefill_tok_s" if m[1] == "pp" else "decode_tok_s"
                        self.scalar(line, metric, name, cell, "tok/s", **meta, summary=(metric, m[2], cell))
                    elif name.startswith("Accuracy") and (m := re.match(r"(\d+/\d+)\b", cell)):
                        self.add(line, "answer_check", "Pass / Total", m[1], **meta, summary=("live pass count", m[1]))
                    elif name == "RSS / Peak Temp":
                        rss = cell.partition(" / ")[0]
                        self.scalar(line, "memory", "Host RSS", rss, **meta, summary=("host rss", rss))
            return True
        if h[:4] != ["Configuration", "Target", "QNN Binaries", "Cold Load"]:
            return False
        for line, row in self.rows:
            if not qc_npu_device(row[1]) or other_build(row[0]):
                continue
            peak = next((cell for name, cell in zip(h, row) if name.lower() == "peak temp"), "")
            runtime = next((p for p in self.intro if p.startswith("Runtime stack uses")), "")
            runtime = runtime.replace("CPU pinned via ", "")
            meta = dict(variant=row[0], conditions=joined(self.heading, row[1], runtime,
                                                         f"Peak temperature {peak}" if peak else ""), device=row[1])
            for name, cell in zip(h[3:], row[3:]):
                if name == "Cold Load":
                    self.scalar(line, "latency", "Cold load time", cell, "s", **meta)
                elif name == "Host RSS":
                    self.scalar(line, "memory", name, cell, **meta, summary=("host rss", cell))
                elif name.startswith(("Prefill (", "Decode (")):
                    rate = re.fullmatch(rf"({DECIMAL})\s*(?:tok/s|tokens?/s|tokens per second)(?:\s*\((.*)\))?", cell)
                    if not rate:
                        self.ex.reject(self.target, "no value read from the cell", f"{name} = {cell}")
                        continue
                    prefill = name.startswith("Prefill")
                    metric = "prefill_tok_s" if prefill else "decode_tok_s"
                    length = re.search(r"(?:pp|tg)(\d+)", name)
                    self.scalar(line, metric, name, rate[1], "tok/s", **meta,
                                summary=(metric, length[1], rate[1]) if length else None)
                    if prefill and rate[2]:
                        self.scalar(line, "prefill_time", "Prefill time", rate[2], **meta)
                    elif rate[2]:
                        for statistic, value in re.findall(rf"\b(median|mean) ({DECIMAL}) ms(?: per token)?", rate[2]):
                            self.scalar(line, "tpot", f"TPOT ({statistic})", value, "ms/tok", **meta)
        return True


def other_build(name):
    return bool(REF_ROW.search(name) or RIVAL_ROW.search(name) or re.search(
        r"\bseparate\b|\bcomparison build\b|\brebuild\b|not (?:shipped|published|ours|in this repo)", name, re.I))


def own_build(name):
    return bool(OURS_ROW.search(name) and not other_build(name))


def qc_npu_device(name):
    return bool(re.search(r"\bQCS[- ]?6490\b", name, re.I)
                and not re.search(r"\b(?:CPU|GPU|Adreno)\b|\bHTP v(?!68\b)\d+", name, re.I))


def public_gpu_name(text):
    return re.sub(r"(?<!NVIDIA )\bH200\b", "NVIDIA H200", text, flags=re.I)


def drafter_hardware(text):
    # Device counts can be followed by a plural noun ("four NVIDIA H200 GPUs").
    hardware = device_with_count(text)
    return hardware[0] if hardware else ""




class Extractor:
    def __init__(self, repos, targets):
        self.left_out = collections.defaultdict(collections.Counter)
        self.card_name = ""
        self.about_card = ""
        self.coreml_contexts = {}
        self.image_manifests = {}
        self.ling_exl3_reference = {}
        self.energy_note = ""
        self.decision_setup = ""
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
        if re.fullmatch(r"(?:mean )?wql delta", header, re.I):
            self.reject(target, "comparison deltas", header)
            return []
        if re.fullmatch(r"Mean WQL \(FP32 / NPU\)", header, re.I):
            pair = re.fullmatch(rf"{DECIMAL}\s*/\s*({DECIMAL})", cell)
            return [("Mean WQL (NPU)", pair[1], "", False, "header")] if pair else []
        if header == "Mean WQL (Live NPU)":
            value = re.fullmatch(rf"({DECIMAL})(?: \([+-]{DECIMAL}\))?", cell)
            return [("Mean WQL (Live NPU)", value[1], "", False, "header")] if value else []
        if header == "Throughput":
            rates = re.fullmatch(rf"({DECIMAL}) forecasts/s(?: \(({DECIMAL}) series/s\))?", cell)
            if rates:
                result = [("Forecast throughput", rates[1], "forecasts/s", False, "inline")]
                if rates[2]:
                    result.append(("Series throughput", rates[2], "series/s", False, "inline"))
                return result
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
        if re.match(r"^(?:KL|Top-1)(?:\b|$)", header, re.I):
            if m := LOGIT_SCORE.fullmatch(cell):
                return [(header, m[1].replace(",", ""), m[2] or header_unit(header), False, "header")]
        cell = re.sub(r"^(\d+\.\d+) \[\d+\.\d+, \d+\.\d+\]$", r"\1", cell.strip())  # the interval behind a score
        values = parse_cell(cell, header)
        if not values and re.search(r"\d", cell):
            self.reject(target, "no value read from the cell", f"{header} = {cell[:40]}")
        elif not RANGE_RE.fullmatch(cell) and not re.fullmatch(r"\d+ of \d+", cell.strip()) and len(values) < len(re.findall(r"(?<![\w.,/-])\d[\d,]*(?:\.\d+)?|(?<=\d/)\d+\.\d+", re.sub(r"\([^()]*\)|(?<=\d)/\d+\b(?!\.)", " ", cell))):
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
                      r"Tenstorrent-Tensix|tt-model|DEEPX|QC)$", "", base)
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
            tb = {**tb, "header": [""] + list(tb["header"]), "rows": [(n, [""] + list(raw)) for n, raw in tb["rows"]]}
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
        # A DX-M1 card scores the same texts twice; only the sentence above the table tells the two apart.
        self.scored_rows = ""
        if target == "deepx-dx-m1" and header[0] == "Set":
            m = re.search(r"As the card runs it(?: \(--prefill\))?|Every row token by token", own_caption)
            self.scored_rows = m[0] if m else ""
        self.row_reference = ""
        self.quality_setup = next((p for p in [own_caption, *(strip_md(p) for p in reversed(tb["prose"]))]
                                   if re.match(r"^(?:All metrics are measured |Measured (?:at|on|with|against) |Tests with vLLM )", p, re.I)
                                   and re.search(r"\b(?:KL|logits?|agreement|GPU|chunks?|embeddings?|reference)\b", p, re.I)), "")
        self.section_reference = find_ref(*(strip_md(p) for p in reversed(tb["prose"]) if re.match(
            r"(?:the )?reference\b|(?:Mean )?KL\b|All files (?:here |in this table )?were evaluated|"
            r"Measured .*(?:against|The (?:BF16|FP32|FP8) reference)", p, re.I)))
        self.model_turns = sec_last == "Texts inside a model turn" or any(
            "WikiText-2 and held-out text are in model turns." in p for p in tb["prose"])
        self.svg_text = bool(re.search(r"\bKL\b.*\bheld-out SVG text\b", own_caption, re.I))
        if re.fullmatch(r"rebuilds?", header[0], re.I):
            self.reject(target, "separate comparison build", f"{repo} {sec_last}")
            return
        if target == "tenstorrent-tensix" and (
                "(CPU Emulation)" in sec_last or header == ["Chips", "Run on ttsim"]):
            self.reject(target, "simulated rather than measured on target", f"{repo} {sec_last}")
            return
        if any(re.match(r"community (?:results|benchmarks|measurements)\b", h, re.I) for _, h in heads):
            self.reject(target, "measured by other people", f"{repo} {sec_last}")
            return
        if re.search(r"\blowest to highest\b", f"{sec_last} {own_caption} {header[0]}", re.I):
            self.reject(target, "range over several wordings", f"{repo} {sec_last}")
            return
        if header == ["Name", "Shape", "Contents"]:
            self.reject(target, "tensor descriptions", f"{repo} {sec_last}")
            return
        if ((header[0] == "Comparison" and re.search(r"(?:difference|subtract).*\bKL\b", own_caption, re.I))
                or (header[1:] == ["WikiText-2 change", "Held-out change"] and "KL changed" in own_caption)):
            for column in header[1:]:
                self.reject(target, "comparison deltas", column)
            return
        if sec_last == "Answers" and header[:4] == ["File", "Short questions", "Tool calls", "Long texts"] and re.search(
                r"\bprompts have a checkable result\b", own_caption):
            header = ["All checked answers" if h == "All" else h for h in header]
        if target == "mlx" and header[0] == "K":
            if MeasuredTable(self, tb, header, repo, target, fname, rev, section, self.intro).mlx_draft_acceptance():
                return
        if repo == "Xylolabs/Pine-1" and MeasuredTable(self, tb, header, repo, target, fname, rev, section, self.intro).pine_benchmarks():
            return
        if target == "basalt" and header == ["Text", "Scored tokens"] and sec_last == "Texts":
            return  # The token counts are samples for the accuracy table.
        if target == "coreml" or header[0] in ("Metric", "Prompt", "Prompt mode", "Prompt tokens", "Start", "Main model", "Set",
                                               "Mode", "Text", "Measure", "File", "Placement", "Evaluation", "Configuration",
                                               "Hardware", "Run", "Regime"):
            measured = MeasuredTable(self, tb, header, repo, target, fname, rev, section, self.intro)
            if target == "coreml" and (measured.coreml_language_model() or measured.coreml_length_buckets() or measured.coreml_packages()):
                return
            if target in ("nvfp4", "exl3") and measured.generation_checks():
                return
            if target in ("tenstorrent-tensix", "strata") and measured.tensix_regimes():
                return
            if target in ("tenstorrent-tensix", "strata", "deepx-dx-m1") and measured.prompt_timings():
                return
            if target in ("gguf", "nvfp4") and measured.drafter_runs():
                return
            if target == "gguf" and measured.decision_benchmarks():
                return
            if target == "qc-npu" and measured.live_silicon():
                return
        image_fidelity = (target == "gguf" and header[:2] == ["Quant", "Part"]
                          and {"LPIPS", "PSNR"} <= {h.rstrip(" ↓↑") for h in header})
        self.image_protocol = own_caption if image_fidelity else ""
        self.long_text = "32K text" if sec_last == "Long text" and re.search(r"\b32,768 tokens\b", own_caption) else ""
        self.top1_chat = bool(re.search(r"\bTop-?1 is [^.]*\b(?:on chat|in the chat test)\b", own_caption, re.I))
        self.table_rate_note = ""
        if re.match(r"^Tokens/s were measured one request at a time", own_caption, re.I):
            self.table_rate_note = "One request at a time, llama.cpp prompt checks"
        if target in ("tenstorrent-tensix", "strata"):
            for caption in [own_caption, *(strip_md(p).lstrip("-* ") for p in tb["after"].splitlines())]:
                if caption.startswith("Method:") and "batch 1" in caption and "plain decode" in caption:
                    self.table_rate_note = caption
                    break
                if not re.match(r"(?:Measured on |Blackhole |TT-QuietBox |Multi-chip runs used |On a TT-QuietBox )", caption, re.I):
                    continue
                if re.search(r"\bplain decode without MTP\b|\bbatch(?: size)?[ =]+1\b.*\b(?:decode|tg\d+|MTP off)\b", caption, re.I):
                    self.table_rate_note = re.sub(r"\s*\(TT-QuietBox 2, ", " (", caption)
                    break
        if re.match(r"^Single stream on ", own_caption, re.I):
            self.table_rate_note = own_caption
        if target == "strata" and re.search(r"\bwith one user and MTP off\b.*\bfour-chip power", own_caption):
            self.table_rate_note = re.sub(r"^On a TT-QuietBox 2", "On four Blackhole chips", own_caption)
        if target == "strata" and "Speed and power are for" in own_caption and "with MTP off" in own_caption:
            self.table_rate_note = next(p for p in sentences(own_caption) if "Speed and power are for" in p)
        if target == "basalt" and re.match(r"^Verified with basalt serve\b", own_caption) and device_with_count(own_caption):
            self.table_rate_note = own_caption
        if image_fidelity:
            header = [("Component" if h == "Part" else "Error vs BF16"
                       if re.fullmatch(r"Relative L2[ ↓]*", h) else "Text check" if re.fullmatch(r"OCR[ ↑]*", h)
                       else h.rstrip(" ↓↑")) for h in header]
        if {"Mean KL", "Top-1"} <= set(header):
            tb, skipped = split_parallel_rows(tb, header)
            for _, build in skipped:
                self.reject(target, "cell read only in part", f"Parallel build row = {build}")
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
        if not has_ours and not image_fidelity and re.search(r"third[- ]party|rival|competitor|other quantizers|community|published by", sec_last, re.I):
            self.reject(target, "third-party comparison table", f"{repo} {sec_last}")
            return
        # dataset carry-over (e.g. "Chat KL | Top-1"); "-": the column covers several texts, so the caption must not name one either
        plain_top1 = sum(1 for h, cc in zip(header, colcls) if cc and cc[0] in ("top1", "ppl") and not column_dataset(h))
        after_mean, seen = False, set()
        col_ds, last = [], ""
        for h, cc in zip(header, colcls):
            ds = column_dataset(h)
            if ds:
                last, after_mean = ds, False
                seen.add(ds)
            elif cc and cc[0] in ("top1", "ppl") and len(seen) > 1 and (after_mean or plain_top1 == 1):
                ds = "-"
            elif cc and cc[0] in ("top1", "top5", "ppl") and last:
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
                if (target == "deepx-dx-m1" and header == ["Metric", "Value"] and "First token:" in own_caption
                        and mlabel == "First token with --prefill" and re.fullmatch(
                            rf"{DECIMAL} ms \(without: {DECIMAL} ms(?:; [^()]+)?\)", cells[1])):
                    continue  # The two modes were read separately above.
                reference_measure = (repo == "Xylolabs/timesfm-3.0-pytorch-QC" and mlabel in
                                     ("Static FP32 cosine vs PyTorch", "Mean WQL (PyTorch FP32)"))
                if not mlabel or REF_LABEL.match(mlabel) or RIVAL_ROW.search(mlabel) or reference_measure:
                    self.reject(target, "reference or third-party row", f"{repo} {mlabel}")
                    continue
                for ci in range(1, ncol):
                    h = header[ci]
                    if ci in condition_cols or re.search(r"^(rows|tokens|n|samples|items|count|notes?|ratio|source|status)$|ratio|delta|\bgap\b|\bdiff", h, re.I):
                        continue
                    if REFERENCE_COLUMN.search(h) or (h and (REF_ROW.search(h) or RIVAL_ROW.search(h)) and not OURS_ROW.search(h)):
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
                    vrepo = self.variant_repo(repo, target, tb["header"][ci], variant)
                    if vrepo is None:
                        continue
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
            if target == "deepx-dx-m1" and header[0] == "Stack" and re.match(r"^Token by token, \d{4}-\d{2}-\d{2} test", lab0):
                conditions = joined(conditions, lab0)
            lab0_core = re.sub(r"^\*?xylolabs\s+", "", lab0, flags=re.I)
            if target == "tenstorrent-tensix" and re.match(r"^pre-pack grid\b", lab0_core, re.I):
                self.reject(target, "separate comparison build", f"{repo} {lab0[:50]}")
                continue
            if image_fidelity and not own_build(lab0):
                component, size = cells[1:3]
                named_file = (lab0_core.upper(), component, size) in self.image_files
                if not named_file:
                    self.reject(target, "unattributed image build", f"{repo} {lab0[:50]}")
                    continue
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
                fm = re.search(r"([\w./-]+\.(?:gguf|dxnn|basalt|strata|safetensors))", sec_last)
                variant = fm.group(1) if fm else ""
            # A named GGUF file supplies the artifact format even if its quant is called NVFP4.
            gguf_stem = repo.rsplit("/", 1)[-1].removesuffix("-GGUF")
            local_gguf = target in ("gguf", "gsq-rco") and own_build(lab0) and any(
                re.match(r"^(?:file|files)$", header[i], re.I) and re.search(
                    rf"(?<![\w.-]){re.escape(gguf_stem)}-[\w.-]+\.gguf\b", cells[i], re.I)
                for i in range(ncol)
            )
            # cross-format rows (another Xylolabs format inside this card)
            if target in FORMAT_WORDS and not local_gguf:
                others = [t for t, rx in FORMAT_WORDS.items() if t != target and re.search(rx, variant, re.I)]
                own = re.search(FORMAT_WORDS[target], variant, re.I)
                if others and not own and not re.search(r"huggingface\.co/Xylolabs/", rawrow) \
                        and self.variant_repo(repo, target, rawrow, variant) == repo:
                    self.reject(target, "cross-format row (measured on its own card)", f"{repo} {variant[:50]}")
                    continue
            identity = " ".join(raw[i] for i in range(min(ncol, len(raw))) if i == 0 or PROVIDER_HDR.match(header[i])
                                or re.match(r"^(?:quant(?:ization)?|pack|build|variant|file|checkpoint)\b", header[i], re.I))
            vrepo = repo if local_gguf else self.variant_repo(repo, target, identity, variant)
            if target == "basalt" and vrepo and self.targets.get(vrepo) != target and vrepo not in identity:
                if (re.fullmatch(r"Xylolabs NVFP4", lab0.rstrip("* "), re.I)
                        and (re.search(r"W4A(?:16|4) (?:decode|prefill)|W4A16 \(decode\)|W4A4 \(prompt\)",
                                       own_caption + " " + variant)
                             or (self.scored_text_tokens and header[0] == "Pack" and "Own answers KL" in header))):
                    vrepo = repo  # NVFP4 is the precision of this Basalt build.
                else:
                    self.reject(target, "ambiguous comparison artifact", f"{repo} {variant[:50]}")
                    continue
            if vrepo is None:
                self.reject(target, "sibling row without a published repo", f"{repo} {variant[:50]}")
                continue
            hint = " ".join(cells[i] + " " + {"n": "samples"}.get(header[i].lower(), header[i].lower())
                            for i in range(ncol) if re.match(r"^(rows|n|samples|questions|items|tokens)$", header[i], re.I))
            self.row_reference = next((cells[i] for i, name in enumerate(header) if name.casefold() == "reference"), "")
            self.row_hw = " · ".join(f"{header[i]} {cells[i]}" if re.match(r"^chips?\b", header[i], re.I) else cells[i]
                                    for i in range(ncol) if re.match(r"^(hardware|device|accelerator|gpus?|topology|platform|system|chips?|runs on)\b", header[i], re.I)
                                    or header[i] == "Target" and target in ACCELERATOR_NAMES)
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
                if REFERENCE_COLUMN.search(h) or ((REF_ROW.search(h) or RIVAL_ROW.search(h) or is_compare_header(h))
                                                  and not OURS_ROW.search(h)):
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
                    cell_conditions = conditions
                    if self.calibration_overlap and ("†" in cells[ci] or (
                            ds_hint == "chat" and any("†" in c and column_dataset(name) == "chat" for name, c in zip(header, cells)))):
                        cell_conditions = joined(cell_conditions, self.calibration_overlap)
                    self.emit(repo, vrepo, target, fname, rev, lineno, section, sec_last, cell_conditions, variant, lab, val, unit,
                              ds_hint, hint, h, src, split_name)

    def emit(self, repo, vrepo, target, fname, rev, lineno, section, sec_last, conditions, variant, label, val, unit,
             ds_hint, hint, col_header, src, split_name=""):
        if repo == "Xylolabs/gemma-4-E4B-it-DEEPX" and re.search(r"\b2026-12-18 test\b", f"{variant} {conditions}"):
            self.reject(target, "older runtime benchmark", f"{repo} {label}")
            return
        if re.match(r"(earlier|older) series\b", variant, re.I) or re.match(r"(earlier|older) series\b", label, re.I) \
                or re.search(r"\bprevious release$|^previous (?:\w+ )?release\b", label, re.I) \
                or re.search(r"\bearlier series\b", variant, re.I):  # "1.56 s (previous release: 9.37 s)"
            self.reject(target, "older series", f"{repo} {(variant or label)[:40]}")
            return
        label = re.sub(r"\s+", " ", label).strip()
        if unit in ("ms", "s") and header_unit(label) in ("ms", "s") and unit != header_unit(label):
            label = re.sub(r"\((?:ms|s)\)", f"({unit})", label, flags=re.I)
        if unit == "ms" and re.search(r"\bper (?:output )?tok(?:en)?\b", label, re.I):
            unit = "ms/tok"
        if label.startswith("Latency / throughput"):  # "121.32 tokens per second (1055.0 ms)"
            label = "Latency" if unit in ("ms", "s") else "Throughput"
        if label == "wer_pct" and not unit:
            label, unit = ("LibriSpeech WER" if "LibriSpeech" in conditions else "Word error rate"), "%"
        if re.fullmatch(r"[a-z]{2}-[a-z]{2}", label) and re.search(r"chrf", getattr(self, "own_caption", "") + " " + sec_last + " " + self.about_card, re.I):
            label = f"chrF++ {label}"
        cls = classify(label, unit)
        if unit == "tok/s" and (
                re.search(r"Embedding[^/]*-DEEPX$|Dexter-1-0\.8B-QC$", repo, re.I)
                and re.search(r"^Throughput \(\d+ tokens\)|^Backbone ", label, re.I)):
            cls = ("throughput", "performance")
            setup = self.own_caption or next((p for p in self.intro if p.startswith("Measured on ")), "")
            conditions = joined(conditions, setup)
        if unit == "tok/s" and re.match(r"Xylolabs/flung-8b-", repo, re.I) and cls and cls[0] == "decode_tok_s":
            conditions = joined(conditions, "Block diffusion: the model writes its answer block by block", self.own_caption)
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
            if unit not in ("ms", "s", "ms/tok", "s/img", "s/step"):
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
        if target == "qc-npu" and repo.startswith("Xylolabs/timesfm-3.0-pytorch-") and self.forecast_device:
            device = sentences(self.forecast_device)[0]
            conditions = joined(conditions, device, "Accuracy is measured on " + self.forecast_quality
                                if kind == "accuracy" and self.forecast_quality else "")
        if kind == "accuracy":
            vds = {name for rx, name in DATASETS if re.search(rx, variant, re.I)}
            mixed = len(vds) > 1 or bool(re.search(r"\bmixed (?:texts?|corpus|splits?)\b|\bcombined (?:texts?|splits?)\b|\ball (?:three )?(?:texts|splits)\b", variant, re.I))
            several = ds_hint == "-"
            dataset = column_dataset(label) or ("" if several else ds_hint) or ("mixed" if mixed else find_dataset(variant))
            if metric not in ("kl", "top1", "top5", "ppl", "decision_kl") and not find_dataset(label):
                dataset = ""
            pm = re.search(r"\b(\d+)-prompt\b", label + " " + variant)
            if re.search(r"\bmean\b|\baverage\b|\bavg\b", label, re.I) and not column_dataset(label):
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
            if self.long_text and metric in ("kl", "top1"):
                dataset = self.long_text
                conditions = joined(conditions, self.own_caption)
            if self.top1_chat and metric == "top1" and not column_dataset(label) and not dataset:
                dataset = "chat"
            if metric in ("kl", "top1"):
                if self.svg_text or re.search(r"\bheld-out SVG\b", label, re.I):
                    dataset = "held-out SVG text"
                if dataset in ("WikiText-2", "held-out text") and (self.model_turns or "in model turns" in label):
                    conditions = joined(conditions, "Text inside a model turn")
            if find_dataset(split_name) and metric in ("kl", "top1", "top5", "ppl", "pcc", "cosine"):
                dataset = find_dataset(split_name)
            if metric in ("mmlu", "mmlu_retention") and not dataset.startswith("MMLU"):
                dataset = "MMLU"
            if metric not in ("wer", "cer", "answer_check", "retrieval", "mmlu"):
                ref = find_ref(label, col_header, self.row_reference, self.own_caption, sec_last)
                if ref in ("", "upstream weights") and metric in ("kl", "top1", "top5", "decision_kl", "ppl", "pcc", "cosine", "fidelity"):
                    intro_ref = find_ref(*(p for p in self.intro if re.match(
                        r"(?:the )?reference\b|KL\b|we used.*FP8|Measured .*against", p, re.I)))
                    ref = self.section_reference or intro_ref or self.file_reference or ref
                if not ref and target == "exl3" and repo.startswith("Xylolabs/Ling-3.3-flash-") and re.search(
                        r"KL divergence from the original in inclusionAI's code", self.own_caption):
                    ref = self.ling_exl3_reference.get((repo, rev), "")
                if "Logit Accuracy vs Native MXFP4 Reference" == sec_last and metric in ("kl", "top1", "top5", "pcc"):
                    ref = "native MXFP4"
                if target == "mlx" and self.mlx_accuracy_setup and metric in ("kl", "top1"):
                    ref = find_ref(self.mlx_accuracy_setup) or ref
                    conditions = joined(conditions, self.mlx_accuracy_setup)
            if re.fullmatch(r"Mean (?:option )?probability gap", label, re.I) and "BF16" in self.own_caption:
                ref = "BF16"
            if not ref and metric == "cosine" and re.search(r"\bcosine compares token embeddings with Tencent FP32\b", self.own_caption):
                ref = "FP32"
            if not dataset and metric == "top5" and ds_hint not in ("", "-"):
                dataset = ds_hint
            samples = find_samples(label, col_header, hint)
            if metric == "kl" and not samples:
                samples = self.scored_text_tokens.get(label.removesuffix(" KL").casefold(), "")
            if repo == "Xylolabs/Ling-3.0-tiny-DEEPX" and sec_last == "In the simulator":
                conditions = joined(conditions, "dx-open-compiler simulator", self.own_caption)
            if dataset == "chat" and "calibration overlap with the chat" in self.own_caption:
                warning = next((s for s in sentences(self.own_caption) if "calibration overlap with the chat" in s), "")
                conditions = joined(conditions, warning)
            if metric == "ppl" and re.search(r"\blower perplexity is better\b", self.own_caption, re.I):
                conditions = joined(conditions, self.perplexity_note)
            if self.quality_setup and metric in ("kl", "top1", "top5", "ppl", "pcc", "cosine", "fidelity"):
                conditions = joined(conditions, self.quality_setup)
            if self.row_reference and metric in ("kl", "top1", "top5", "pcc", "cosine"):
                conditions = joined(conditions, self.row_reference)
            if self.image_protocol:
                conditions = joined(conditions, self.image_protocol)
                if label == "Text check" and "/" in val:
                    samples = f"{val.rsplit('/', 1)[-1]} images"
                elif re.search(r"\b32 images\b", self.image_protocol):
                    samples = "32 images"
            if self.nvfp4_validation and metric in ("kl", "top1"):
                device = device_with_count(self.nvfp4_validation)
                conditions = joined(conditions, self.nvfp4_validation, device[0] if device else "")
                ref = ref if ref not in ("", "upstream weights") else "FP8"
            if self.table_rate_note.startswith("Single stream on ") and metric == "cosine" and label == "EV6 Cosine":
                conditions = joined(conditions, self.table_rate_note)
                ref = "FP32" if self.fp32_ev6 else ref
            if self.clef_protocol:
                decision = bool(metric == "decision_kl" or re.search(
                    r"decision|prob(?:ability)? (?:gap|error|mae)|same top option|option KL|Real JointSchemaHead",
                    f"{label} {sec_last}", re.I))
                protocol = self.clef_protocol[decision]
                conditions = joined(conditions, protocol)
                device = device_with_count(protocol)
                if device:
                    conditions = joined(conditions, device[0]) if device[0].lower() not in conditions.lower() else conditions
                compared_decisions = decision and (metric == "fidelity" or re.search(r"\bagree|\bmatches\b|\bparity\b", label, re.I))
                if protocol and (metric in ("kl", "top1", "decision_kl") or compared_decisions):
                    ref = ref if ref not in ("", "upstream weights") else "BF16"
                if decision and not dataset and protocol:
                    split = "multimodal " if label.startswith("MM ") else "text " if label.startswith("Text ") else ""
                    dataset = f"JointSchemaHead {split}decisions"
                    if split and re.search(r"\b114 typed .* plus 5 multimodal image-state records", protocol):
                        samples = "114 questions" if split == "text " else "5 image-state records"
            if not samples:
                pm = PRODUCT_RE.search(getattr(self, "own_caption", ""))
                if pm and (not dataset or len({n for rx, n in DATASETS if re.search(rx, self.own_caption, re.I)}) <= 1):
                    samples = f"{pm.group(1)} × {pm.group(2)} {SAMPLE_UNITS.get(pm.group(3).lower(), pm.group(3).lower())}"
        else:
            if contradictory_device(target, self.row_hw):
                self.reject(target, "measurement on another device", f"{repo} {self.row_hw}")
                return
            hw = hardware_for(target, self.row_hw, variant, label, self.after)
            if self.table_rate_note:
                conditions = joined(conditions, self.table_rate_note)
                if target == "basalt" and (device := device_with_count(self.table_rate_note)):
                    hw = device[0]
                if metric == "decode_tok_s" and label.lower() == "tokens/s":
                    label = "Decode (tokens/s)"
                if target == "strata" and ("four-chip power" in self.table_rate_note or
                        ("Speed and power are for" in self.table_rate_note and any(
                            "on four Tenstorrent Blackhole chips" in p for p in self.intro))):
                    hw = "4× Tenstorrent Blackhole p300c"
            if unit in ("decisions/s", "forecasts/s", "series/s"):
                conditions = joined(conditions, self.own_caption)
        self.record(repo, vrepo, target, fname, rev, lineno, section, conditions, variant,
                    label, metric, kind, val, unit, ref, dataset, samples, hw)

    def record(self, repo, vrepo, target, fname, rev, lineno, section, conditions, variant,
               label, metric, kind, val, unit, ref, dataset, samples, hw):
        conditions = joined(conditions, getattr(self, "scored_rows", ""))
        self.records.append({
            "repo": vrepo, "card": repo, "target": self.targets.get(vrepo, target), "kind": kind, "section": section, "variant": variant,
            "label": label, "metric": metric, "value": val, "unit": unit, "reference": ref, "dataset": dataset,
            "samples": samples, "hardware": hw, "conditions": conditions,
            "file": fname, "revision": rev, "line": lineno,
        })


    def card(self, repo, target, fname, rev, text):
        self.card_name = repo
        self.about_card = " ".join(re.findall(r"[^.\n]*chrF\+\+ as the six-direction mean[^.\n]*", text))
        cleaned = clean_doc(text)
        intro = re.split(r"^#{2,6}\s", cleaned, maxsplit=1, flags=re.M)[0]
        self.intro = [strip_md(p) for p in intro.split("\n\n") if p.strip() and not p.lstrip().startswith(("#", "|", "!", "<"))]
        reference_notes = [strip_md(p).lstrip("-* ") for p in cleaned.splitlines() if p.strip() and not p.lstrip().startswith("|")]
        refs = {find_ref(p) for p in reference_notes if re.match(
            r"^(?:(?:The )?(?:BF16 |FP32 |FP8 )?reference is|Reference(?: weights| logits|:)|"
            r"Upstream (?:BF16|FP32|FP8) reference|All metrics are measured against|"
            r"All files in this table were evaluated against|Metrics report .*KL divergence and top-1 agreement against)", p, re.I)}
        refs.difference_update(("", "upstream weights"))
        self.file_reference = next(iter(refs)) if len(refs) == 1 else ""
        self.mlx_accuracy_setup = next((p for p in reference_notes if p.startswith("MLX KL and top-1 rows:")), "")
        if repo.startswith("Xylolabs/Ling-3.3-flash-EXL3-") and fname == "BENCHMARKS.md":
            self.ling_exl3_reference[(repo, rev)] = self.file_reference or find_ref(*self.intro)
        self.perplexity_note = next((strip_md(line) for line in cleaned.splitlines() if "Only the second half of each window counts" in line), "")
        self.energy_note = next((strip_md(line) for line in cleaned.splitlines() if line.startswith("Energy is the chip's own estimate")), "")
        self.decision_setup = ""
        self.forecast_device = next((p for p in self.intro if "All measurements were collected on a QCS6490" in p), "")
        self.forecast_quality = next((p.partition("Accuracy is measured on ")[2] for p in self.intro
                                      if "Accuracy is measured on " in p and "horizon=" in p), "")
        self.nvfp4_validation = ""
        if repo == "Xylolabs/Ling-3.3-flash-NVFP4" and fname == "BENCHMARKS.md":
            self.nvfp4_validation = next((strip_md(line) for line in cleaned.splitlines()
                                         if "An NVIDIA H200 has no 4-bit arithmetic" in line), "")
        self.fp32_ev6 = "Cosine in both tables is against the FP32 graph." in cleaned
        self.calibration_overlap = next((strip_md(line).removeprefix("† ").strip() for line in cleaned.splitlines()
                                         if line.startswith("† ") and "calibration text" in line), "")
        tables = list(iter_tables(cleaned))
        self.scored_text_tokens = {
            strip_md(cells[0]).casefold(): strip_md(cells[1]) + " tokens"
            for tb in tables if target == "basalt" and tb["heads"] and tb["heads"][-1][1] == "Texts"
            and [strip_md(h) for h in tb["header"]] == ["Text", "Scored tokens"]
            for _, cells in tb["rows"] if len(cells) == 2 and re.fullmatch(DECIMAL, strip_md(cells[1]))
        }
        self.image_files = self.image_manifests.setdefault((repo, rev), set())
        stem = repo.rsplit("/", 1)[-1].removesuffix("-GGUF")
        for tb in tables if target == "gguf" else ():
            if [strip_md(h) for h in tb["header"]] != ["File", "Part", "Size"]:
                continue
            for _, cells in tb["rows"]:
                if len(cells) != 3:
                    continue
                file, component, size = map(strip_md, cells)
                quant = re.fullmatch(rf"{re.escape(stem)}(?:-TE)?-(I?Q[\w.-]+)\.gguf", file, re.I)
                if quant and component in ("DiT", "Text encoder"):
                    self.image_files.add((quant[1].upper(), component, size))
        self.clef_protocol = ()
        if re.match(r"^Xylolabs/clef-2-", repo, re.I):
            paragraphs = [re.sub(r"^\d+\.\s+", "", strip_md(p).lstrip("- ")) for p in cleaned.splitlines() if p.strip()]
            evaluation = next((p for p in paragraphs if re.match(r"(?:Measured on|All checkpoints were evaluated on)", p, re.I)
                               and "H200" in p and "BF16" in p), "")
            backbone = next((p for p in paragraphs if p.startswith(("All text KL rows use ", "Backbone token-level KL ",
                                                                  "Backbone 3-split KL "))), "")
            decisions = next((p for p in paragraphs if p.startswith(("Decisions use ", "Decision head evaluation:",
                                                                   "Real JointSchemaHead decision evaluation"))), "")
            self.clef_protocol = (joined(backbone, evaluation), joined(decisions, evaluation))
        for tb in tables:
            self.table(tb, repo, target, fname, rev)
        if fname == "BENCHMARKS.md" and repo.startswith("Xylolabs/Hy4.1-flash-"):
            self.hy41_checks(cleaned, repo, target, fname, rev)

    def hy41_checks(self, text, repo, target, fname, rev):
        """The updated Hy4.1 cards print their package's aggregate checks in prose."""
        in_checks = False
        for lineno, raw in enumerate(text.splitlines(), 1):
            if raw.startswith("## "):
                in_checks = raw == "## Checks"
            if not in_checks:
                continue
            line = strip_md(raw)
            count = re.match(r"^(\d+) of (\d+) checks passed in (oMLX [^:]+):", line)
            if count:
                self.record(repo, repo, target, fname, rev, lineno, "Checks", count[3], "",
                            "Checks passed", "answer_check", "accuracy", f"{count[1]}/{count[2]}",
                            "", "", "", f"{count[2]} checks", "")
            if (repo.endswith("-NVFP4") and line.startswith("On December 25, 2026 the weights were loaded from this repo again")
                    and "Both got all eleven tasks right." in line and "DFly2.1 draft model" in line):
                for mode in ("Plain", "DFly2.1"):
                    self.record(repo, repo, target, fname, rev, lineno, "Checks",
                                "vLLM on one NVIDIA H200, 2026-12-25", mode, "Checks passed", "answer_check",
                                "accuracy", "11/11", "", "", "", "11 checks", "")


def variant_norm(v):
    v = re.sub(r"\([^)]*\)", " ", v)
    v = re.sub(r"xylolabs/?", " ", v, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", v.lower())


def decimals(v):
    return len(v.split(".")[1]) if "." in v else 0


def matches_summary(row, details):
    """Compare at the precision printed in the summary, including a mean of named rounds."""
    if any(other["unit"] == row["unit"] and other["value"] == row["value"] for other in details):
        return True
    value = row["value"]
    numeric = r"[+-]?\d+(?:\.\d+)?"
    if not re.fullmatch(numeric, value):
        return False
    values = [float(r["value"]) for r in details if r["unit"] == row["unit"] and re.fullmatch(numeric, r["value"])]
    tolerance = 0.5 * 10 ** (-decimals(value)) + 1e-12
    if any(abs(float(value) - v) <= tolerance for v in values):
        return True
    rounds = {r["conditions"].rsplit(" · ", 1)[-1] for r in details}
    return (row["metric"].startswith("energy_") and len(values) == 2 and rounds == {"round 1", "round 2"}
            and abs(float(value) - sum(values) / 2) <= tolerance)


def dedupe(records):
    """Drop numbers that a card repeats in a second table, file or sibling card."""
    records = sorted(records, key=lambda r: (r["repo"], 0 if r["card"] == r["repo"] else 1, r["card"],
                                             0 if r["file"] == "BENCHMARKS.md" else 1,
                                             0 if r["section"] == "Accuracy, all columns" else 1, r["line"]))
    out = []
    by_variant = collections.defaultdict(list)   # rule A
    by_value = {}                                 # rules B and C
    by_value_any = {}                             # rule B when one side names no dataset
    # A repeated number can belong to different devices, prompt lengths, or rounds.
    # Summaries with a known detailed equivalent can use its more precise source.
    detailed = collections.defaultdict(list)
    for row in records:
        if row.get("structured") and row["summary"] and not row["abbreviated"]:
            detailed[row["repo"], row["summary"]].append(row)
    measurements = set()
    for r in records:
        if r.get("structured"):
            if r["abbreviated"] and matches_summary(r, detailed[r["repo"], r["summary"]]):
                continue
            k = tuple(r[c] for c in ("repo", "metric", "label", "variant", "dataset", "unit", "value", "hardware", "conditions"))
            if k not in measurements:
                out.append(r)
                measurements.add(k)
            continue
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


def cached_card_dir(cache, repo, revision):
    return os.path.join(cache, repo.replace("/", "__"), revision)


def target_of(repo):
    """Same suffix rules as the model zoo (modelzoo.xylolabs.com)."""
    name = repo.split("/", 1)[1]
    if name.startswith("NVIDIA-"):
        name = name[len("NVIDIA-"):]
    rules = [
        (r"-GSQ-RCO(-GGUF)?$", "gsq-rco"), (r"-GGUF$", "gguf"), (r"-MLX(-(\d+bit|bf16))?$", "mlx"),
        (r"-Sushi-STQ-.+$", "sushi-stq"), (r"-Sushi$", "sushi"), (r"-Strata-tt-model$", "tenstorrent-tensix"), (r"-Strata$", "strata"),
        (r"-Basalt$", "basalt"), (r"-NVFP4(-W4A4)?$", "nvfp4"), (r"-INT4$", "int4"), (r"-EXL3-[\d.]+bpw$", "exl3"), (r"-CoreML$", "coreml"), (r"-Tenstorrent-Tensix$", "tenstorrent-tensix"),
        (r"-tt-model$", "tenstorrent-tensix"), (r"-DEEPX$", "deepx-dx-m1"),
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
        d = cached_card_dir(cache, m["id"], m["sha"])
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


# A vLLM accuracy warning withholds scores. A compatibility-only notice about startup
# still allows measurements that the card made in a supported runtime.
VLLM_NOTICE = re.compile(r"^>\s*\*\*This (?:build|file|repo(?:sitory)?)\b(?!\s+does not start\b)[^*\n]*\bvLLM\b[^*\n]*\*\*", re.M)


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
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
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
            p = os.path.join(cached_card_dir(a.cache, m["id"], m["sha"]), fname)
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
