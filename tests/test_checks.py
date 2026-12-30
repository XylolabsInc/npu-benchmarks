# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline tests: python3 -m unittest discover -s tests"""
from decimal import ROUND_HALF_UP, Decimal
import contextlib
import csv
import email.message
import io
import pathlib
import sys
import unittest
import urllib.error
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import blackhole_pick as bh  # noqa: E402
import build_model_card_data as build  # noqa: E402
import check_deepx_builds as deepx_labels  # noqa: E402
import check_doc_tables as tables  # noqa: E402
import check_model_card_data as cards  # noqa: E402
import check_readme_counts as counts  # noqa: E402


def http_error(code, retry_after=None):
    h = email.message.Message()
    if retry_after is not None:
        h["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError("https://huggingface.co/api/x", code, "error", h, None)


def half_up(value):
    return str(Decimal(value).quantize(Decimal("0.1"), ROUND_HALF_UP))


class DeepxBuildLabels(unittest.TestCase):
    def test_catalog_rejects_missing_and_invalid_benchmark_labels(self):
        header = "category,build_status,build_source\n"
        for row in ("llm-decode,,source", "vlm-decoder,unrecognized,source",
                    "omni-prefill,earlier series, ", "tts-e2e,published pack,source"):
            with self.subTest(row=row), mock.patch.object(pathlib.Path, "open", side_effect=[
                io.StringIO(header + row + "\n"),
                io.StringIO("npu,repo,decode_tok_s\n"),
            ]):
                errors, _, _ = deepx_labels.check()
                self.assertEqual(len(errors), 1)
        with mock.patch.object(pathlib.Path, "open", return_value=io.StringIO("category,build_source\n")):
            errors, _, _ = deepx_labels.check()
            self.assertEqual(errors, ["Missing DX-M1 build label columns"])


class CardTables(unittest.TestCase):
    def rows(self, separator, body="| AIME 2026 | 83.3% |"):
        return [r for t in build.iter_tables(f"## Benchmarks\n\n| Benchmark | Ours |\n{separator}\n{body}\n") for _, r in t["rows"]]

    def test_every_valid_separator_starts_a_table(self):
        for sep in ("|---|---:|", "|-|-:|", "| - | :-: |", "|:-|-|", "--- | ---", "|--|--|"):
            self.assertEqual(len(self.rows(sep)), 1, sep)

    def test_each_benchmark_keeps_its_own_name(self):
        names = lambda cell, header: [(a, b) for a, b, *_ in build.parse_cell(cell, header)]
        self.assertEqual(names("79.8% / 70.2% / 55.1%", "CLIcK / KMMLU-Pro / KoBALT"), [("CLIcK", "79.8"), ("KMMLU-Pro", "70.2"), ("KoBALT", "55.1")])
        self.assertEqual(names("83.6% / 64.8%", "MMLU-Pro / SuperGPQA"), [("MMLU-Pro", "83.6"), ("SuperGPQA", "64.8")])
        self.assertEqual(names("82.2/71.4", "CLIcK / KMMLU-Pro"), [("CLIcK", "82.2"), ("KMMLU-Pro", "71.4")])
        # a column that belongs to the dataset named first still gets its name
        self.assertEqual(names("0.012 / 95.1%", "WikiText-2 KL / top-1")[1][0], "WikiText-2 top-1")
        ex = build.Extractor(["Xylolabs/M"], {"Xylolabs/M": "bf16"})
        ex.card("Xylolabs/M", "bf16", "README.md", "0" * 40, "# M\n\n## Benchmarks\n\n| Benchmark (%) | M |\n|-|-:|\n| CLIcK / KMMLU-Pro | 82.2/71.4 |\n")
        self.assertEqual([(r["label"], r["value"], r["unit"], r["dataset"]) for r in ex.records], [("CLIcK", "82.2", "%", ""), ("KMMLU-Pro", "71.4", "%", "KMMLU-Pro")])
        for text, want in (("KMMLU-Pro 2026", "KMMLU-Pro"), ("KMMLU", "KMMLU"), ("MMLU-Pro", "MMLU-Pro"), ("MMLU", "MMLU")):
            self.assertEqual(build.find_dataset(text), want)
        self.assertEqual([build.classify(x, "%")[0] for x in ("KMMLU-Pro", "MMLU-Pro")], ["eval_score", "mmlu"])

    def test_short_benchmark_names_are_read(self):
        ex = build.Extractor(["Xylolabs/M"], {"Xylolabs/M": "bf16"})
        ex.card("Xylolabs/M", "bf16", "README.md", "0" * 40, "# M\n\n## Benchmarks\n\n| Benchmark (%) | M |\n|-|-:|\n"
                "| MATH-500 / HLE | 84.3/16.8 |\n| LCB v6 / HumanEval+ | 58.9/91.8 |\n| IFEval EN / IFBench | 88.4/47.7 |\n"
                "| AutomationBench 1.0 / BFCL | 41.7/80.6 |\n| MMMU-Pro | 69.7 |\n| HAE-RAE | 66.4 |\n")
        self.assertEqual([(r["label"], r["value"], r["metric"]) for r in ex.records],
                         [("MATH-500", "84.3", "eval_score"), ("HLE", "16.8", "eval_score"), ("LCB v6", "58.9", "eval_score"),
                          ("HumanEval+", "91.8", "eval_score"), ("IFEval EN", "88.4", "eval_score"), ("IFBench", "47.7", "eval_score"),
                          ("AutomationBench 1.0", "41.7", "eval_score"), ("BFCL", "80.6", "eval_score"), ("MMMU-Pro", "69.7", "eval_score"), ("HAE-RAE", "66.4", "eval_score")])

    def read_table(self, head, table, repo="Xylolabs/M-GGUF", target="gguf"):
        ex = build.Extractor([repo], {repo: target})
        ex.card(repo, target, "BENCHMARKS.md", "0" * 40, f"# M\n\n{head}\n\n{table}")
        return [(r["metric"], r["label"], r["value"], r["unit"]) for r in ex.records], ex.left_out

    def test_both_scores_of_an_answer_check_are_read(self):
        for cell in ("24/33 + 6/7", "24/33, 6/7", "24/33 + 6/7 (1 lost)"):
            got, _ = self.read_table("## Accuracy", f"| Quant | WikiText-2 KL / top-1 | Answers |\n|---|---:|---:|\n| Xylolabs Q4_K_M | 0.02 / 95.1% | {cell} |\n")
            self.assertEqual([g[1:3] for g in got], [("WikiText-2 KL", "0.02"), ("WikiText-2 top-1", "95.1"), ("Answers", "24/33 + 6/7")])
        got, left = self.read_table("## Accuracy", "| Quant | Correct |\n|---|---:|\n| Xylolabs Q8_0 | 35 of 35 |\n")
        self.assertEqual(([g[2] for g in got], dict(left)), (["35/35"], {}))
        got, _ = self.read_table("## Accuracy", "| quant | wiki_kl | wiki_top1 | answers_of_7 |\n|---|---:|---:|---:|\n| Q8_0 | 0.0018 | 98.363 | 4 |\n")
        self.assertEqual([g[1:3] for g in got], [("WikiText-2 KL", "0.0018"), ("WikiText-2 top-1", "98.363"), ("Answers", "4/7")])

    def test_builds_side_by_side_per_picture_are_read(self):
        table = "| Per picture | `vision/`, dx-open-runtime v0.5.0 | `vision-shared/`, v0.6.0 |\n|---|---:|---:|\n| Wall time (ms) | 2,870 (2,858-2,883) | 1,590 (1,582-1,595) |\n| Graphs / calls | 114 / 2,036 | 66 / 1,172 |\n"
        got, _ = self.read_table("## Speed", table, "Xylolabs/M-DEEPX", "deepx-dx-m1")
        self.assertEqual(got, [("latency", "Wall time (ms)", "2870", "ms"), ("latency", "Wall time (ms)", "1590", "ms")])

    def test_tables_in_the_start_section_are_no_results(self):
        table = "| Quant | Decode (tok/s) |\n|---|---:|\n| Xylolabs Q4_K_M | 90.0 |\n"
        for heading in ("How to run", "Slowstart for humans", "Quickstart with agents"):
            self.assertEqual(self.read_table(f"## {heading}", table)[0], [])
        self.assertEqual(len(self.read_table("## Speed", table)[0]), 1)

    def test_exl3_cards_give_only_their_own_format(self):
        table = "| File | Size | KL, own answers |\n|---|---:|---:|\n| Xylolabs GGUF Q4_K_M | 133.5 GB | 0.0136 |\n| Honkware EXL3 4.0 bpw | 115.4 GB | 0.0177 |\n" \
            "| **Xylolabs EXL3 4.0 bpw** | 114.7 GB | 0.0150 |\n| **Xylolabs EXL3 3.0 bpw** | 96.2 GB | 0.0458 |\n"
        repos = ["Xylolabs/M-EXL3-4.0bpw", "Xylolabs/M-EXL3-3.0bpw"]
        ex = build.Extractor(repos, {r: "exl3" for r in repos})
        ex.card(repos[0], "exl3", "BENCHMARKS.md", "0" * 40, f"# M\n\n## Accuracy\n\n{table}")
        self.assertEqual([(r["repo"], r["value"]) for r in ex.records], [(repos[0], "0.0150"), (repos[1], "0.0458")])

    def test_scores_on_own_replies_carry_no_corpus(self):
        ex = build.Extractor(["Xylolabs/M-GGUF"], {"Xylolabs/M-GGUF": "gguf"})
        ex.card("Xylolabs/M-GGUF", "gguf", "README.md", "0" * 40,
                "# M\n\n## Accuracy\n\nKL on two sets of the model's own replies, on WikiText-2 and on held-out Korean and code text.\n\n"
                "| Quant | KL, replies A | Continuation KL | KL, WikiText-2 |\n|---|---:|---:|---:|\n| Q4_K_M | 0.0460 | 0.0029 | 0.1323 |\n")
        self.assertEqual([(r["value"], r["dataset"]) for r in ex.records], [("0.0460", ""), ("0.0029", ""), ("0.1323", "WikiText-2")])

    def test_this_repo_is_not_part_of_the_variant(self):
        ex = build.Extractor(["Xylolabs/M-MLX-8bit"], {"Xylolabs/M-MLX-8bit": "mlx"})
        ex.card("Xylolabs/M-MLX-8bit", "mlx", "README.md", "0" * 40, "# M\n\n## Accuracy\n\n| Quant | KL |\n|---|---:|\n| 8-bit, this repo | 0.0098 |\n")
        self.assertEqual([(r["variant"], r["value"]) for r in ex.records], [("8-bit", "0.0098")])

    def test_cells_with_kl_and_top1_are_read_as_two_scores(self):
        got, _ = self.read_table("## Accuracy\n\nEach cell shows KL and top-1 agreement with BF16.",
                                 "| Quant | Size | Own answers | English | WikiText-2 |\n|---|---:|---:|---:|---:|\n| **Xylolabs NVFP4** | 17.14 GB | 0.02561 / 96.60% | 0.02574 / 96.62% | 0.04690 / 93.36% |\n",
                                 "Xylolabs/M-NVFP4", "nvfp4")
        self.assertEqual([(g[0], g[1], g[2]) for g in got], [
            ("kl", "Own answers KL", "0.02561"), ("top1", "Own answers top-1", "96.60"), ("kl", "Own answers in English KL", "0.02574"),
            ("top1", "Own answers in English top-1", "96.62"), ("kl", "WikiText-2 KL", "0.04690"), ("top1", "WikiText-2 top-1", "93.36")])

    def test_the_heading_can_name_the_score_and_a_cell_its_interval(self):
        table = "| Build | Answers | Mean |\n|---|---:|---:|\n| Xylolabs NVFP4 | {} | {} |\n"
        kl, _ = self.read_table("## KL divergence", table.format("0.0219 [0.0203, 0.0234]", "0.0263 [0.0249, 0.0279]"), "Xylolabs/M-NVFP4", "nvfp4")
        self.assertEqual([(g[0], g[2]) for g in kl], [("kl", "0.0219"), ("kl", "0.0263")])
        top, _ = self.read_table("## Top-1 agreement (%)", table.format("96.47 [96.17, 96.76]", "94.75 [94.41, 95.08]"), "Xylolabs/M-NVFP4", "nvfp4")
        self.assertEqual([(g[0], g[2]) for g in top], [("top1", "96.47"), ("top1", "94.75")])

    def test_kl_and_top1_keep_the_value_before_the_uncertainty(self):
        rows, left = self.read_table(
            "## Accuracy\n\nReference weights are BF16.",
            "| Quant | KL, held-out | Top-1, held-out |\n|---|---:|---:|\n"
            "| Xylolabs Q4_K_M | 0.0123 ± 0.0004 | 95.7% [95.3, 96.1] |\n",
        )
        self.assertEqual(rows, [("kl", "KL, held-out", "0.0123", ""), ("top1", "Top-1, held-out", "95.7", "%")])
        self.assertFalse(left)

    def test_accuracy_reference_can_be_in_the_method(self):
        repo = "Xylolabs/M-NVFP4"
        ex = build.Extractor([repo], {repo: "nvfp4"})
        ex.card(
            repo, "nvfp4", "BENCHMARKS.md", "0" * 40,
            "## Evaluation Setup\n\nMetrics report next-token KL divergence and top-1 agreement against the BF16 reference.\n\n"
            "## Accuracy\n\n| Quant | KL, held-out |\n|---|---:|\n| Xylolabs NVFP4 | 0.0123 |\n",
        )
        self.assertEqual([r["reference"] for r in ex.records], ["BF16"])
        self.assertEqual(build.find_ref("They used the same released MXFP8 reference dequantized to BF16."),
                         "MXFP8 dequantized to BF16")

    def test_language_columns_use_the_kl_reference_and_model_turns(self):
        repo = "Xylolabs/M-NVFP4"
        ex = build.Extractor([repo], {repo: "nvfp4"})
        ex.card(
            repo, "nvfp4", "BENCHMARKS.md", "0" * 40,
            "KL divergence and top-1 agreement with BF16.\n\n"
            "## Own answers\n\nThe BF16 model's own replies were scored.\n\n"
            "| Quant | KL | English | Korean | Top-1 |\n|---|---:|---:|---:|---:|\n"
            "| Xylolabs NVFP4 | 0.0581 | 0.0615 | 0.0552 | 95.16% |\n\n"
            "## Texts inside a model turn\n\n"
            "| Quant | WikiText-2 KL | WikiText-2 top-1 |\n|---|---:|---:|\n"
            "| Xylolabs NVFP4 | 0.0428 | 92.77% |\n",
        )
        self.assertEqual([(r["label"], r["value"], r["reference"]) for r in ex.records[1:3]], [
            ("Own answers in English KL", "0.0615", "BF16"), ("Own answers in Korean KL", "0.0552", "BF16"),
        ])
        self.assertEqual(ex.records[-1]["dataset"], "WikiText-2")
        self.assertIn("Text inside a model turn", ex.records[-1]["conditions"])

    def test_replaced_files_and_nested_tables_are_left_out(self):
        repo = "Xylolabs/M-GGUF"
        ex = build.Extractor([repo], {repo: "gguf"})
        table = "| Quant | KL, held-out | Top-1, held-out |\n|---|---:|---:|\n"
        text = (
            "# M\n\n## Accuracy\n\nReference weights are BF16.\n\n"
            + table + "| Xylolabs Q4_K_M | 0.0123 | 95.7% |\n\n"
            "## Replaced files\n\n" + table + "| Xylolabs Q4_K_M | 0.02 → 0.0123 | 90.0% → 95.7% |\n\n"
            "### Accuracy\n\nReference weights are FP32.\n\n"
            + table + "| Xylolabs Q4_K_M | 0.02 | 90.0% |\n\n"
            "## Speed\n\n| Quant | Decode (tok/s) |\n|---|---:|\n| Xylolabs Q4_K_M | 20 |\n"
        )
        ex.card(repo, "gguf", "BENCHMARKS.md", "0" * 40, text)
        self.assertEqual([(r["value"], r["reference"], r["line"]) for r in ex.records],
                         [("0.0123", "BF16", 9), ("95.7", "BF16", 9), ("20", "", 29)])
        self.assertFalse(ex.left_out)

    def test_core_ml_rows_name_the_unit_they_ran_on(self):
        ex = build.Extractor(["Xylolabs/M-CoreML"], {"Xylolabs/M-CoreML": "coreml"})
        ex.card("Xylolabs/M-CoreML", "coreml", "BENCHMARKS.md", "0" * 40, "# M\n\n## Speed\n\n| Build | Runs on | Time per page |\n|---|---|---:|\n"
                "| Core ML int8 (this package) | Neural Engine | 49.0 ms |\n| Core ML int8 (this package) | GPU | 66.8 ms |\n")
        self.assertEqual([(r["value"], r["hardware"]) for r in ex.records], [("49.0", "Apple Neural Engine"), ("66.8", "Apple GPU")])

    def test_dx_m1_rows_say_which_way_the_text_was_scored(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        table = "| Set | DX-M1 KL |\n| --- | ---: |\n| WikiText-2 | %s |\n\n"
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Accuracy\n\n"
                "As the card runs it (`--prefill`): each window splits into a prompt and the rows after it.\n\n" + table % "0.0323"
                + "On the same rows without `--prefill`: 0.0369. Every row token by token (4,088 rows):\n\n" + table % "0.0346")
        self.assertEqual([(r["value"], r["conditions"].split(" · ")[-1]) for r in ex.records],
                         [("0.0323", "As the card runs it (--prefill)"), ("0.0346", "Every row token by token")])

    def test_core_ml_repos_are_their_own_format(self):
        self.assertEqual(build.target_of("Xylolabs/rtdetr_v2_r18vd-CoreML"), "coreml")
        self.assertEqual(build.target_of("Xylolabs/M-BF16"), "bf16")

    def test_rows_of_files_outside_the_repo_are_skipped(self):
        got, _ = self.read_table("## Accuracy", "| Quant | KL |\n|---|---:|\n| Q4_K_M | 0.0098 |\n| Standard Q4_K_M, not in this repo | 0.6097 |\n")
        self.assertEqual([g[2] for g in got], ["0.0098"])

    def test_error_rates_are_read(self):
        got, _ = self.read_table("## Speech", "| Quant | Word error rate | Japanese character error rate |\n|---|---:|---:|\n| Xylolabs Q8_0 | 7.21% | 6.50% |\n")
        self.assertEqual([(g[0], g[2]) for g in got], [("wer", "7.21"), ("cer", "6.50")])

    def test_perplexity_and_bundle_speeds_are_read(self):
        got, _ = self.read_table("## Plain text in vLLM\n\nPerplexity over 16 windows of 512 tokens per text.",
                                 "| Weights | WikiText-2 | Held-out text |\n|---|---:|---:|\n| **Xylolabs NVFP4** | 7.82 | 10.93 |\n| BF16 | 7.7 | 10.8 |\n", "Xylolabs/M-NVFP4", "nvfp4")
        self.assertEqual([(g[0], g[2]) for g in got], [("ppl", "7.82"), ("ppl", "10.93")])
        got, _ = self.read_table("## Performance", "| Profile | ISL | TTFT | pp | tg | W |\n|---|---:|---:|---:|---:|---:|\n| p150 | 512 | 146.6 | 3,492.8 | 51.16 | 80.1 |\n", "Xylolabs/M-tt-model", "tenstorrent-tensix")
        self.assertEqual([(g[0], g[2], g[3]) for g in got][:3], [("ttft", "146.6", "ms"), ("prefill_tok_s", "3492.8", "tok/s"), ("decode_tok_s", "51.16", "tok/s")])

    def test_frame_rate_with_latency_in_brackets(self):
        got, _ = self.read_table("## Driving", "| Model | QCS6490 DragonWing |\n|---|---:|\n| Impala | 10.2 FPS (98.29 ms) |\n", "Xylolabs/M-QC", "qc-npu")
        self.assertEqual([(g[0], g[2]) for g in got], [("fps", "10.2"), ("latency", "98.29")])
        got, _ = self.read_table("## Speed", "| Folder | Mode | ms | Hz | W |\n|---|---|---:|---:|---:|\n| `bfp8/` | eager | 223.62 | 4.47 | 33.0 |\n", "Xylolabs/M-Tenstorrent-Tensix", "tenstorrent-tensix")
        self.assertEqual([(g[0], g[2], g[3]) for g in got][:2], [("latency", "223.62", "ms"), ("rate_hz", "4.47", "Hz")])

    def test_quality_cells_of_the_mla100_cards_are_read(self):
        table = "| File | Size | Quality |\n|---|---:|---|\n| `m_w8a16.mxqpack` | 1.46 GB | %s |\n"
        got, _ = self.read_table("## Benchmarks", table % "Wiki KL 0.0313 (96.1% top-1), Chat KL 0.0444 (95.2% top-1), 30/33 QA", "Xylolabs/M-Mobilint-ARIES", "mobilint-aries")
        self.assertEqual([g[0:3] for g in got], [("kl", "WikiText-2 KL", "0.0313"), ("top1", "WikiText-2 top-1", "96.1"), ("kl", "Chat KL", "0.0444"),
                                                 ("top1", "Chat top-1", "95.2"), ("answer_check", "QA answers", "30/33")])
        got, _ = self.read_table("## Benchmarks", table % "KL 0.0009 (0.0011 live), top-1 98.68%, MMLU 69.3%", "Xylolabs/M-Mobilint-ARIES", "mobilint-aries")
        self.assertEqual([g[1:3] for g in got], [("KL", "0.0009"), ("KL on the card", "0.0011"), ("top-1", "98.68"), ("MMLU", "69.3")])

    def test_libero_success_rates_are_read(self):
        got, _ = self.read_table("## Closed-loop LIBERO evaluation", "| Precision | Spatial | LIBERO-10 | Combined (200) |\n|---|---:|---:|---:|\n"
                                 "| BF16 | 84.0% | 80.0% | 173/200 (86.5%) |\n| `bfloat4_b` (GPTQ) | 78.0% | 68.0% | 157/200 (78.5%) |\n", "Xylolabs/M-Tenstorrent-Tensix", "tenstorrent-tensix")
        self.assertEqual([(g[0], g[2]) for g in got], [("eval_score", "78.0"), ("eval_score", "68.0"), ("eval_score", "78.5")])

    def test_a_count_is_found_with_its_column(self):
        lines = ["| quant | answers_of_7 |", "|---|---:|", "| Q8_0 | 4 |"]
        self.assertTrue(cards.counted(lines, 3, "4/7"))
        self.assertFalse(cards.counted(lines, 3, "5/7"))
        self.assertFalse(cards.counted(lines, 3, "4/33"))
        self.assertTrue(cards.contains("| Q8_0 | 33/33, 7/7 |", "33/33 + 7/7"))

    def test_plain_text_perplexity_of_gemma_chat_models_is_left_out(self):
        head, table = "## Plain text in vLLM\n\nPerplexity over 16 windows.", "| Weights | WikiText-2 | Held-out text |\n|---|---:|---:|\n| **Xylolabs NVFP4** | 45926.31 | 4960.59 |\n"
        self.assertEqual(self.read_table(head, table, "Xylolabs/gemma-4-E2B-it-NVFP4", "nvfp4")[0], [])
        self.assertEqual(len(self.read_table(head, table, "Xylolabs/gemma-4-E2B-NVFP4", "nvfp4")[0]), 2)

    def test_measurements_by_other_people_are_not_ours(self):
        table = "| Quant | Hardware | Prefill | Decode |\n|---|---|---:|---:|\n| `Xylolabs IQ3_XXS` | Strix Halo | 234 tok/s | 16.9 tok/s |\n"
        self.assertEqual(self.read_table("## Community results\n\nMeasured by users on their own machines.", table)[0], [])
        self.assertEqual(len(self.read_table("## Speed", table)[0]), 2)

    def test_ranges_over_wordings_are_no_results(self):
        table = "| Benchmark | Pine-1 |\n|---|---:|\n| HAE-RAE | 68.6 to 69.4 |\n"
        self.assertEqual(self.read_table("## Benchmarks", table.replace("Benchmark", "Three wordings, lowest to highest (%)"), "Xylolabs/Pine-1", "bf16")[0], [])

    def test_kl_columns_named_by_their_text_are_read(self):
        table = "| Quant | WikiText-2 | Chat | Held-out | Mean | Median (mean of the three) | Top-1 |\n|---|---:|---:|---:|---:|---:|---:|\n| **Xylolabs Q4_K_M** | 0.0386 | 0.2583 | 0.0354 | 0.1108 | 0.0080 | 91.41% |\n"
        got, _ = self.read_table("KL divergence and top-1 agreement over 80 WikiText-2, 40 chat and 40 held-out windows.", table)
        self.assertEqual([g[0:3] for g in got], [("kl", "WikiText-2 KL", "0.0386"), ("kl", "Chat KL", "0.2583"), ("kl", "Held-out KL", "0.0354"),
                                                 ("kl", "Mean KL", "0.1108"), ("kl", "Median KL (mean of the three)", "0.0080"), ("top1", "Top-1", "91.41")])
        self.assertEqual(self.read_table("Accepted tokens per draft of 7.", "| Quant | Chat | KL |\n|---|---:|---:|\n| Xylolabs Q4_K_M | 1.89 | 0.0158 |\n")[0], [("kl", "KL", "0.0158", "")])

    def test_every_left_out_name_is_recorded(self):
        ex = build.Extractor(["Xylolabs/M"], {"Xylolabs/M": "bf16"})
        ex.card("Xylolabs/M", "bf16", "README.md", "0" * 40, "# M\n\n## Benchmarks\n\n| Benchmark (%) | M |\n|-|-:|\n"
                "| MATH-500 / NewBench 7 | 84.3/16.8 |\n| OtherBench | [1.2, 3.4] |\n")
        self.assertEqual([r["value"] for r in ex.records], ["84.3"])
        self.assertIn(("cell read only in part", "MATH-# / NewBench #"), ex.left_out)
        self.assertIn(("no value read from the cell", "OtherBench"), ex.left_out)
        self.assertEqual(set(build.read_left_out_names().values()), {"ok", "open"})

    def test_chinese_character_shares_are_no_benchmark_scores(self):
        def read(card):
            ex = build.Extractor(["Xylolabs/M"], {"Xylolabs/M": "bf16"})
            ex.card("Xylolabs/M", "bf16", "README.md", "0" * 40, card)
            return [(r["metric"], r["label"], r["value"]) for r in ex.records]

        name = "replies with Chinese characters (lower is better)"
        table = "| Benchmark | M |\n|---|---:|\n| KoBALT-700 | 0.3% |\n| KMMLU-Pro 2026 | 4.9% |\n"
        for title in ("Chinese characters in Korean output (lower is better)", "Korean Output Purity (CJK Leak Rate ↓)"):
            self.assertEqual(read(f"# M\n\n## {title}\n\n{table}"), [
                ("chinese_char_replies", f"KoBALT-700: {name}", "0.3"), ("chinese_char_replies", f"KMMLU-Pro 2026: {name}", "4.9")])
        self.assertEqual([m for m, _, _ in read(f"# M\n\n## Korean benchmarks\n\n{table}")], ["eval_score", "eval_score"])
        nested = ("# M\n\n## Chinese characters in Korean output (lower is better)\n\n### Held-out Korean sets\n\n"
                  "| Benchmark | Metric | M | M CJK Leak ↓ |\n|---|---|---:|---:|\n| OfficeQA (N=120) | Accuracy | 99.2% | 0.0% |\n")
        self.assertEqual([v for m, _, v in read(nested) if m == "chinese_char_replies"], ["0.0"])
        self.assertEqual(build.chinese_char_label("Pine-1 CJK Leak ↓"), f"Pine-1: {name}")

    def test_rebuilds_do_not_become_published_file_results(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Re-measured on 2026-12-22\n\n"
                "| DXNN | FPS | EV6 Cosine |\n|---|---:|---:|\n| Springbock IQR-300 | 95.11 | 0.997110 |\n\n"
                "| Rebuild | FPS | EV6 Cosine |\n|---|---:|---:|\n| Cheddar IQR-300 | 90.98 | 0.989617 |\n")
        self.assertEqual([r["value"] for r in ex.records], ["95.11", "0.997110"])

    def test_current_speed_is_read_and_older_series_is_not(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Speed\n\n"
                "| Pack | TPOT (ms) | Tokens per second |\n|---|---:|---:|\n| W8 | 35.47 | 28.20 |\n| Previous release (INT8) | 37.69 | 26.53 |\n\n"
                "## Older series: DEEPX's runtime and Q4_K_M\n\n"
                "| Stack | TPOT (ms) | Decode (tokens per second) |\n|---|---:|---:|\n| `dx_open_llm` (Rust) | 40.28 | 24.83 |\n")
        self.assertEqual([(r["variant"], r["metric"], r["value"], r["unit"]) for r in ex.records],
                         [("W8", "tpot", "35.47", "ms"), ("W8", "decode_tok_s", "28.20", "tok/s")])

    def test_prompt_modes_are_read_and_an_earlier_series_is_not(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Speed\n\n"
                "Current series.\n\n| Prompt read by | TTFT (ms) | Decode (tokens/s) |\n|---|---:|---:|\n| Prompt graphs | 1,635.7 | 11.45 |\n\n"
                "Earlier series, 2026-12-21: older firmware.\n\n| Stack | Decode (tokens/s) |\n|---|---:|\n| Decode graphs (probe) | 11.73 |\n\n"
                "| Metric | Main build |\n|---|---:|\n| Card memory with prompt graphs | swap after first token, 3.2 s |\n")
        self.assertEqual([(r["variant"], r["metric"], r["value"]) for r in ex.records],
                         [("Prompt graphs", "ttft", "1635.7"), ("Prompt graphs", "decode_tok_s", "11.45")])

    def test_speed_with_time_per_token_in_brackets(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "README.md", "0" * 40, "# M\n\n## Benchmarks\n\n"
                "| Metric | Main build | `t5/` |\n|---|---:|---:|\n| Decode | 23.9 tokens/s (41.8 ms) | 24.5 tokens/s (40.8 ms) |\n")
        self.assertEqual([(r["variant"], r["metric"], r["value"], r["unit"]) for r in ex.records],
                         [("Main build", "decode_tok_s", "23.9", "tok/s"), ("Main build", "tpot", "41.8", "ms"),
                          ("t5/", "decode_tok_s", "24.5", "tok/s"), ("t5/", "tpot", "40.8", "ms")])
        self.assertNotIn("TPOT", [v[0] for v in build.parse_cell("85.1 tok/s (1,504.8 ms)", "Throughput")])  # a whole prompt

    def test_deepx_published_figures_are_not_ours(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Comparison with DEEPX's published figures\n\n"
                "| Stack | TTFT (ms) | Decode (tokens per second) |\n|---|---:|---:|\n| `dx_open_llm` | 267.7 | 24.92 |\n"
                "| DEEPX DX-M1 LLM Software v0.4.3 (alpha) | 286 | 22.2 |\n")
        self.assertEqual([r["value"] for r in ex.records], ["267.7", "24.92"])

    def test_deepx_dated_speed_ranges(self):
        repo = "Xylolabs/M-DEEPX"
        ex = build.Extractor([repo], {repo: "deepx-dx-m1"})
        ex.card(repo, "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Speed\n\n"
                "| Stack | TTFT | TPOT (ms) | Tokens per second |\n|---|---:|---:|---:|\n"
                "| Token by token, 2026-12-27 test (driver 3.2.3) | 12.13 to 12.25 s | 107.5 to 108.2 | 9.2 to 9.3 |\n"
                "| Token by token, 2026-12-18 test (driver 3.2.2) | 10.4 s | 111.11 | 9.00 |\n")
        self.assertEqual([(r["metric"], r["value"], r["unit"]) for r in ex.records[:3]], [
            ("ttft", "12.13-12.25", "s"), ("tpot", "107.5-108.2", "ms"), ("decode_tok_s", "9.2-9.3", "tok/s"),
        ])
        self.assertIn("2026-12-18 test (driver 3.2.2)", ex.records[-1]["conditions"])
        self.assertFalse(ex.left_out)

    def test_deepx_fused_text_pack_and_scored_rows(self):
        repo = "Xylolabs/M-DEEPX"
        ex = build.Extractor([repo], {repo: "deepx-dx-m1"})
        ex.card(repo, "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Fused two-plane text decode\n\n"
                "| Text pack | TTFT (ms) | TPOT (ms) | Tokens/s |\n|---|---:|---:|---:|\n"
                "| Previous pack | 428.6 | 78.40 | 12.76 |\n| Fused two-plane | 424.7 | 69.46 | 14.40 |\n"
                "| DEEPX v0.4.3 alpha (PC) | 747.0 | 64.70 | 15.40 |\n\n### Simulator accuracy\n\n"
                "| Dataset | Scored rows | Previous mean KL | Fused mean KL |\n|---|---:|---:|---:|\n"
                "| WikiText-2 test | 4,088 | 0.07891 | 0.03384 |\n")
        self.assertEqual([r["value"] for r in ex.records], ["424.7", "69.46", "14.40", "0.03384"])
        self.assertEqual(ex.records[-1]["samples"], "4,088 rows")

    def test_top1_after_a_mean_column_has_no_dataset(self):
        ex = build.Extractor(["Xylolabs/M-GGUF"], {"Xylolabs/M-GGUF": "gguf"})
        ex.card("Xylolabs/M-GGUF", "gguf", "BENCHMARKS.md", "0" * 40, "# M\n\n## Accuracy\n\n"
                "KL and top-1 over WikiText-2, chat and held-out text.\n\n"
                "| Quant | Chat KL | Top-1 | Held-out | Mean, 2 loops | Top-1, 2 loops |\n|---|---:|---:|---:|---:|---:|\n| Xylolabs Q8_0 | 0.0013 | 98.1% | 0.0014 | 0.0012 | 98.38% |\n")
        self.assertEqual([(r["value"], r["dataset"]) for r in ex.records if r["metric"] == "top1"], [("98.1", "chat"), ("98.38", "")])

    def test_one_top1_for_several_texts_has_no_dataset(self):
        for cols in ("WikiText-2 KL | Chat KL | Held-out KL | Mean KL", "Wiki KL | Held KL | Mean | Chat KL"):
            ex = build.Extractor(["Xylolabs/M-GGUF"], {"Xylolabs/M-GGUF": "gguf"})
            ex.card("Xylolabs/M-GGUF", "gguf", "BENCHMARKS.md", "0" * 40, "# M\n\n## Accuracy\n\nThe importance matrix was computed on code and chat.\n\n"
                    f"| Quant | {cols} | Top-1 |\n|---|---:|---:|---:|---:|---:|\n| Xylolabs Q8_0 | 0.0013 | 0.0014 | 0.0012 | 0.0013 | 97.46% |\n")
            self.assertEqual([(r["value"], r["dataset"]) for r in ex.records if r["metric"] == "top1"], [("97.46", "")])

    def test_table_without_row_names_and_earlier_series_heading(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Speed\n\n### Current series\n\n"
                "| TTFT (ms) | TPOT (ms) | Tokens per second |\n|---:|---:|---:|\n| 1,328.8 | 47.01 | 21.27 |\n\n### Earlier series\n\n"
                "| Stack | TTFT (ms) |\n|---|---:|\n| This release | 828 |\n\n## Summary\n\n"
                "| Metric | Value |\n|---|---:|\n| Earlier series, decode | 45.81 tok/s |\n| Decode | 46.69 tok/s |\n")
        self.assertEqual([(r["variant"], r["metric"], r["value"]) for r in ex.records],
                         [("", "ttft", "1328.8"), ("", "tpot", "47.01"), ("", "decode_tok_s", "21.27"), ("", "decode_tok_s", "46.69")])

    def test_plain_text_in_an_accuracy_table_is_no_speed(self):
        ex = build.Extractor(["Xylolabs/M-Tenstorrent-Tensix"], {"Xylolabs/M-Tenstorrent-Tensix": "tenstorrent-tensix"})
        ex.card("Xylolabs/M-Tenstorrent-Tensix", "tenstorrent-tensix", "BENCHMARKS.md", "0" * 40, "# M\n\n## Accuracy\n\nMean KL to the original.\n\n"
                "| Version | English, plain | Top-1 |\n|---|---:|---:|\n| this version | 0.0919 | 91.67% |\n\n"
                "## Speed\n\n| Version | Plain (tok/s) |\n|---|---:|\n| this version | 45.2 |\n")
        self.assertEqual([(r["metric"], r["value"]) for r in ex.records], [("top1", "91.67"), ("decode_tok_s", "45.2")])

    def test_previous_release_is_not_the_current_one(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Benchmarks\n\n| Metric | Value |\n|---|---:|\n"
                "| Time per pair | 1.56 s (previous release: 9.37 s) |\n| NPU memory | 3.38 GiB (previous release: 3.35 GiB) |\n"
                "| Previous INT8 release, same rows: KL WikiText-2 / chat | 0.0194 / 0.0157 |\n\n"
                "| Stack | Tokens per second |\n|---|---:|\n| This release, earlier series of 2026-12-15 | 24.9 |\n\n"
                "## Previous release (2026-12-18)\n\n### Timing\n\n| Mode | Decode (tok/s) |\n|---|---:|\n| INT8 KV | 9.69 |\n")
        self.assertEqual([(r["metric"], r["value"]) for r in ex.records], [("latency", "1.56"), ("memory", "3.38")])

    def test_gemma_card_omits_the_december_18_runtime_benchmark(self):
        repo = "Xylolabs/gemma-4-E4B-it-DEEPX"
        ex = build.Extractor([repo], {repo: "deepx-dx-m1"})
        ex.card(repo, "deepx-dx-m1", "BENCHMARKS.md", "0" * 40,
                "# Gemma 4 E4B\n\n## Speed\n\n"
                "| Stack | TTFT | TPOT (ms) | Tokens per second | Resident NPU DRAM |\n"
                "|---|---|---:|---:|---:|\n"
                "| Token by token, 2026-12-27 test (six runs) | 12.13 to 12.25 s | 107.5 to 108.2 | 9.2 to 9.3 | 3.27 GiB |\n"
                "| Token by token, 2026-12-18 test | 10.4 s | 111.11 | 9.00 | 3.27 GiB |\n")
        conditions = " ".join(record["conditions"] for record in ex.records)
        self.assertIn("2026-12-27", conditions)
        self.assertNotIn("2026-12-18", conditions)

    def test_comparison_rounding_is_decimal_half_up(self):
        self.assertEqual([half_up(v) for v in ("4.25", "11.45", "30.15", "7.85")], ["4.3", "11.5", "30.2", "7.9"])

    def test_comparison_table_matches_published_packs(self):
        import csv
        import re
        root = pathlib.Path(__file__).resolve().parent.parent
        with open(root / "data" / "published-packs.csv", newline="", encoding="utf-8") as f:
            packs = {r["repo"]: r["decode_tok_s"] for r in csv.DictReader(f)}
        text = (root / "docs" / "npu-comparison.md").read_text(encoding="utf-8")
        cells = re.findall(r"\[([\d.]+)\]\(https://huggingface\.co/(Xylolabs/[\w.-]+)\)", text)
        self.assertGreater(len(cells), 50)
        self.assertEqual([c for c in cells if c[0] != half_up(packs[c[1]])], [])

    def test_blackhole_pick_follows_the_kl_rule(self):
        def run(variant, speed, chips="1", mode="traced"):
            return {"model": "M", "variant": variant, "chips": chips, "mode": mode, "tg128_d0_tok_s": speed}
        runs = [run("bfp4-packed", "90"), run("bfp8", "60"), run("bfp8-packed", "70", mode="eager"), run("bfp4-packed", "99", "4")]
        kl = {("m", "bfp4-packed"): ("0.07", "0.06"), ("m", "bfp8-packed"): ("0.001", "0.06")}
        picked, mark = bh.pick(runs, kl, "M", 1)
        self.assertEqual((picked["tg128_d0_tok_s"], mark), ("60", ""))
        four = [run("bfp4-packed", "99", "4"), run("bfp4-mlp-packed", "80", "4"), run("bfp4-mlp-packed", "85", "4")]
        worse = {**kl, ("m", "bfp4-mlp-packed"): ("0.065", "0.06")}
        self.assertEqual(bh.pick(four, worse, "M", 4), (four[2], bh.NONE_PASSES))
        self.assertEqual(bh.pick(runs, kl, "M", 2), (None, ""))
        no_reference = {("m", "bfp4-packed"): ("0.07", "")}
        self.assertEqual(bh.pick(runs, no_reference, "M", 1), (runs[0], bh.NO_REFERENCE))
        # a comparison that is not usable must not move the faster build up
        unusable = {k: (*v, "unusable") for k, v in kl.items()}
        self.assertEqual(bh.pick(runs, unusable, "M", 1), (runs[1], bh.NO_REFERENCE))

    def test_comparison_page_blackhole_column_follows_the_kl_rule(self):
        with open(ROOT / "data" / "tenstorrent-blackhole-llm.csv", newline="", encoding="utf-8") as f:
            runs = list(csv.DictReader(f))
        kl = bh.load_kl()
        lines = (ROOT / "docs" / "npu-comparison.md").read_text(encoding="utf-8").split("\n")
        start = next(i for i, line in enumerate(lines) if line.startswith("| Model | Blackhole p300c (1 chip) | Mobilint"))
        checked = 0
        for line in lines[start + 2:]:
            if not line.startswith("|"):
                break
            model, cell = [c.strip() for c in line.strip("|").split("|")][:2]
            picked, mark = bh.pick(runs, kl, model, 1)
            self.assertEqual(cell, (half_up(picked['tg128_d0_tok_s']) if picked else "-") + mark, model)
            checked += 1
        self.assertGreater(checked, 40)

    def test_a_row_that_starts_with_a_dash_is_no_separator(self):
        for line in ("| - | 83.3% |", "| -5 | 1 |", "- item"):
            self.assertEqual(self.rows(line), [], line)


class ReviewedCardTables(unittest.TestCase):
    def read(self, text, *, repo="Xylolabs/M-GGUF", siblings=(), file="BENCHMARKS.md", dedupe=False):
        repos = (repo, *siblings)
        targets = {name: build.target_of(name) for name in repos}
        reader = build.Extractor(repos, targets)
        reader.card(repo, targets[repo], file, "0" * 40, text)
        return build.dedupe(reader.records) if dedupe else reader.records

    def fields(self, rows, *names):
        return [tuple(row[n] for n in names) for row in rows]

    def test_parallel_quant_rows_pair_each_build_with_its_values(self):
        rows = self.read(
            "# Accuracy\n\nLower KL means a closer match to BF16 GGUF on eight chat excerpts.\n\n"
            "| Quant | Size (GB) | Mean KL | Top-1 |\n|---|---:|---:|---:|\n"
            "| `IQ1_S`<br>`IQ1_M` | 7.156<br>7.726 | 3.3072<br>2.0431 | 35.1%<br>52.5% |\n"
            "| `IQ2_XXS`<br>`IQ2_XS` | 8.530<br>9.526 | 0.9704 | 67.0%<br>73.6% |\n",
        )
        self.assertEqual(self.fields(rows, "variant", "metric", "value", "line"), [
            ("IQ1_S", "kl", "3.3072", 7), ("IQ1_S", "top1", "35.1", 7),
            ("IQ1_M", "kl", "2.0431", 7), ("IQ1_M", "top1", "52.5", 7),
        ])

    def test_caption_labels_both_scores_in_bare_text_columns(self):
        for caption, headers in [
            ("Each score gives KL from BF16 (lower is better) and Top-1 (the share of matching token picks).",
             "All answers | English answers | Korean answers"),
            ("KL from BF16 covers the original model's English and Korean answers. Top-1, shown after KL in each cell, is how often both pick the same token.",
             "Own answers | English | Korean"),
        ]:
            with self.subTest(headers=headers):
                rows = self.read(
                    f"## Accuracy\n\n{caption}\n\n| Weights | {headers} | Held-out |\n|---|---:|---:|---:|---:|\n"
                    "| **Xylolabs NVFP4** | 0.0256 / 96.6% | 0.0257 / 96.6% | 0.0255 / 96.6% | 0.0336 / 94.5% |\n"
                    "| RedHatAI NVFP4 | 0.0879 / 93.9% | 0.0831 / 94.1% | 0.0920 / 93.7% | 0.1175 / 89.2% |\n",
                    repo="Xylolabs/M-NVFP4", file="README.md",
                )
                self.assertEqual(self.fields(rows, "value", "unit", "reference"), [
                    (v, u, "BF16") for v, u in (("0.0256", ""), ("96.6", "%"), ("0.0257", ""), ("96.6", "%"),
                                                ("0.0255", ""), ("96.6", "%"), ("0.0336", ""), ("94.5", "%"))
                ])
                self.assertEqual(rows[2]["label"], "Own answers in English KL")
                self.assertEqual(rows[-1]["dataset"], "held-out text")

    def test_perplexity_caption_and_comparison_table(self):
        rows = self.read(
            "# Benchmarks\n\nEach difference subtracts the other file's KL divergence from this file's.\n\n"
            "| Comparison | chat | WikiText-2 | held-out | 32K tokens |\n|---|---:|---:|---:|---:|\n"
            "| MLX 3-bit minus MLX 4-bit | +0.0406 | +0.0606 | +0.0353 | +0.0555 |\n\n"
            "Lower perplexity is better.\n\n"
            "| Quant | chat | WikiText-2 | held-out | 32K tokens |\n|---|---:|---:|---:|---:|\n"
            "| FP8 reference | 5.970 | 2.120 | 4.824 | 2.783 |\n"
            "| **Xylolabs MLX 3-bit** | 6.018 | 2.195 | 4.862 | 2.808 |\n",
            repo="Xylolabs/M-MLX-3bit",
        )
        self.assertEqual(self.fields(rows, "metric", "dataset", "value"), [
            ("ppl", "chat", "6.018"), ("ppl", "WikiText-2", "2.195"),
            ("ppl", "held-out text", "4.862"), ("ppl", "32K text", "2.808"),
        ])

    def test_sts_cells_keep_the_score_and_the_device(self):
        rows = self.read(
            "# Benchmarks\n\nThe original ran in PyTorch with FP32.\n\n## Accuracy\n\n"
            "Sentence pairs: Spearman correlation x 100 on KorSTS (test, 1,376 pairs), KLUE-STS (validation, 519) "
            "and STS benchmark (test, 1,379). Retrieval: nDCG@10 x 100 on Ko-StrategyQA (dev, 592 queries, 9,251 passages).\n\n"
            "| Test set | FP32 | This package, int8, Neural Engine | This package, int8, GPU | Separate FP16 build, GPU |\n"
            "|---|---:|---:|---:|---:|\n"
            "| KorSTS | 78.93 | 78.88, -0.05 [-0.11, +0.01] | 78.88, -0.05 [-0.11, +0.01] | 78.93, +0.00 [-0.01, +0.01] |\n"
            "| KLUE-STS | 82.11 | 82.19, +0.08 [-0.03, +0.20] | 82.19, +0.08 [-0.03, +0.20] | 82.10, -0.00 [-0.02, +0.02] |\n"
            "| Ko-StrategyQA | 75.08 | 75.01, -0.07 [-0.32, +0.19] | 75.15, +0.07 [-0.17, +0.32] | 75.00, -0.08 [-0.24, +0.02] |\n",
            repo="Xylolabs/M-CoreML", dedupe=True,
        )
        self.assertEqual(self.fields(rows, "metric", "dataset", "value", "samples", "reference"), [
            ("fidelity", "KorSTS", "78.88", "1,376 pairs", "FP32"),
            ("fidelity", "KorSTS", "78.88", "1,376 pairs", "FP32"),
            ("fidelity", "KLUE-STS", "82.19", "519 pairs", "FP32"),
            ("fidelity", "KLUE-STS", "82.19", "519 pairs", "FP32"),
            ("retrieval", "Ko-StrategyQA", "75.01", "592 queries", "FP32"),
            ("retrieval", "Ko-StrategyQA", "75.15", "592 queries", "FP32"),
        ])
        self.assertIn("Apple Neural Engine", rows[0]["conditions"])
        self.assertIn("Apple GPU", rows[1]["conditions"])

    def test_retrieval_index_and_separate_difference_columns(self):
        rows = self.read(
            "# Benchmarks\n\nEvery Core ML number was measured on an Apple M4. The original ran in PyTorch with FP32.\n\n## Accuracy\n\n"
            "The table shows nDCG@10 x 100.\n\n"
            "| Build | Runs on | Ko-StrategyQA | Difference to FP32 | SciFact | Difference to FP32 |\n"
            "|---|---|---:|---:|---:|---:|\n"
            "| Original, FP32 | GPU server | 82.42 | | 71.59 | |\n"
            "| This package, int8 | Neural Engine | 82.41 | -0.01 [-0.11, +0.12] | 71.86 | +0.26 [-0.03, +0.66] |\n"
            "| FP16 build, same windows | GPU | 82.42 | +0.00 [+0.00, +0.00] | 71.60 | +0.01 [-0.03, +0.02] |\n\n"
            "arhiocy can't embed the passages, so its queries search an index made by the original.\n\n"
            "| Test set | This package | arhiocy |\n|---|---:|---:|\n"
            "| SciFact, index of the original | 64.17, +0.02 [-0.06, +0.14] | 64.22, +0.07 [-0.13, +0.33] |\n",
            repo="Xylolabs/M-CoreML",
        )
        self.assertEqual(self.fields(rows, "dataset", "value", "reference"), [
            ("Ko-StrategyQA", "82.41", "FP32"), ("SciFact", "71.86", "FP32"), ("SciFact", "64.17", "FP32"),
        ])
        self.assertIn("Index made by the original FP32 model", rows[-1]["conditions"])

    def test_embedding_errors_use_the_population_in_the_caption(self):
        rows = self.read(
            "## Accuracy\n\nThose 80 passages were cut without keeping the end token. A larger count with `s128`, "
            "1,000 passages of both retrieval sets cut at 128 tokens, compared with FP32; wrong means a cosine below 0.9:\n\n"
            "| End token | Runs on | Wrong | Lowest cosine |\n|---|---|---:|---:|\n"
            "| cut off | CPU | 2 | 0.39 |\n",
            repo="Xylolabs/M-CoreML",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "samples", "reference"),
                         [("fidelity", "2", "1,000 passages", "FP32"), ("cosine", "0.39", "1,000 passages", "FP32")])

    def test_query_and_passage_times_keep_their_own_units_and_rounds(self):
        rows = self.read(
            "## Energy and time\n\n40 queries and 40 passages, one at a time, two rounds of 40 s per row in opposite order. "
            "Energy is given for each round, time as the mean.\n\n"
            "| Build | Runs on | Energy per query | Time | Energy per passage | Time |\n|---|---|---:|---:|---:|---:|\n"
            "| This package, int8 | Neural Engine | 33 and 33 mJ | 4.8 ms | 219 and 219 mJ | 33.5 ms |\n"
            "| ozymandias211, int8 | Neural Engine | 325 and 329 mJ | 50.9 ms | 343 and 327 mJ | 50.9 ms |\n",
            repo="Xylolabs/M-CoreML", dedupe=True,
        )
        self.assertEqual(self.fields(rows, "label", "value", "unit"), [
            ("Energy per query", "33", "mJ/query"), ("Energy per query", "33", "mJ/query"),
            ("Time per query", "4.8", "ms"), ("Energy per passage", "219", "mJ/passage"),
            ("Energy per passage", "219", "mJ/passage"), ("Time per passage", "33.5", "ms"),
        ])
        self.assertTrue(rows[0]["conditions"].endswith("round 1"))
        self.assertTrue(rows[1]["conditions"].endswith("round 2"))

    def test_mixed_energy_and_time_cells_and_their_transposed_summary(self):
        rows = self.read(
            "## Energy by length\n\n40 pairs of that length on the Neural Engine, both packages on the same pairs, two rounds:\n\n"
            "| Tokens in the pair | Share of the 17,840 pairs | This package | ozymandias211, int8 | Ratio |\n"
            "|---|---:|---:|---:|---:|\n"
            "| 1 to 64 | 1% | 41 and 39 mJ, 4.8 ms | 320 and 322 mJ, 50.6 ms | 0.13 and 0.12 |\n"
            "| 65 to 128 | 12% | 66 and 62 mJ, 6.7 ms | 299 and 311 mJ, 50.6 ms | 0.22 and 0.20 |\n\n"
            "Neural Engine by pair length (40 pairs for each length):\n\n"
            "| Tokens in the pair | up to 64 | 65 to 128 |\n|---|---:|---:|\n"
            "| Time | 5 ms | 7 ms |\n| Energy | 40 mJ | 64 mJ |\n",
            repo="Xylolabs/M-CoreML", dedupe=True,
        )
        self.assertEqual(self.fields(rows, "variant", "value", "unit"), [
            ("1 to 64 tokens", "41", "mJ/pair"), ("1 to 64 tokens", "39", "mJ/pair"), ("1 to 64 tokens", "4.8", "ms"),
            ("65 to 128 tokens", "66", "mJ/pair"), ("65 to 128 tokens", "62", "mJ/pair"), ("65 to 128 tokens", "6.7", "ms"),
        ])

    def test_token_bucket_summary_must_agree_with_the_detailed_values(self):
        rows = self.read(
            "## Energy and time\n\nBy length on the Neural Engine, 40 texts per window:\n\n"
            "| Tokens | Energy | Time |\n|---|---:|---:|\n| 33 to 64 | 17 and 16 mJ | 2.0 ms |\n\n"
            "Time and energy grow with the length of the text. On the Neural Engine:\n\n"
            "| Tokens | 33 to 64 |\n|---|---:|\n| Time | 9 ms |\n| Energy | 16 mJ |\n",
            repo="Xylolabs/M-CoreML", dedupe=True,
        )
        self.assertEqual(self.fields(rows, "value", "unit"), [("17", "mJ/text"), ("16", "mJ/text"), ("2.0", "ms"), ("9", "ms")])

    def test_reranking_per_pair_time_is_an_input_latency(self):
        rows = self.read(
            "## Accuracy and speed\n\nApple M4, macOS 27.3, one pair at a time; nDCG@10 over 20 passages per query. "
            "Time and energy are means over 40 pairs of 54 to 512 tokens.\n\n"
            "| Build | Runs on | Ko-StrategyQA | SciFact | Time per pair | Energy per pair |\n|---|---|---:|---:|---:|---:|\n"
            "| This package, int8 | Neural Engine | 82.41 | 71.86 | 28 ms | 179 mJ |\n",
            repo="Xylolabs/M-CoreML", file="README.md",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"),
                         [("retrieval", "82.41", ""), ("retrieval", "71.86", ""), ("latency", "28", "ms"),
                          ("energy_j_per_input", "179", "mJ/pair")])
        self.assertIn("40 pairs of 54 to 512 tokens", rows[2]["conditions"])

    def test_vision_ap_and_energy_above_idle(self):
        rows = self.read(
            "## Accuracy\n\nCOCO val2017, all 5,000 images. The original runs in PyTorch with FP32, "
            "the Core ML builds on the Neural Engine, scored with pycocotools.\n\n"
            "| Build | Box AP | AP50 | Difference in AP, 95% interval |\n|---|---:|---:|---:|\n"
            "| Original, PyTorch FP32 | 47.9 | 64.7 | |\n"
            "| Core ML int8 (this package) | 47.8 | 64.6 | -0.07 [-0.18, +0.06] |\n\n"
            "## Speed and energy\n\n40 photos from COCO val2017, one at a time.\n\n"
            "| Build | Runs on | Time per image | Energy per image | Energy above idle | CPU time per image |\n"
            "|---|---|---:|---:|---:|---:|\n"
            "| Core ML int8 (this package) | Neural Engine | 25.4 ms | 137 mJ | 113 mJ | 3.9 ms |\n",
            repo="Xylolabs/M-CoreML",
        )
        self.assertEqual(self.fields(rows, "label", "value", "unit"), [
            ("Box AP", "47.8", ""), ("AP50", "64.6", ""), ("Time per image", "25.4", "ms"),
            ("Energy per image", "137", "mJ/img"), ("Energy above idle per image", "113", "mJ/img"),
            ("CPU time per image", "3.9", "ms"),
        ])
        self.assertEqual((rows[0]["dataset"], rows[0]["samples"], rows[0]["reference"]), ("COCO", "5,000 images", "FP32"))

    def test_page_energy_range_keeps_the_units(self):
        rows = self.read(
            "## Speed and energy\n\nThe pages come from OmniDocBench, one page at a time.\n\n"
            "| Pages | Image encoder | Time per page | Energy per page |\n|---|---|---:|---:|\n"
            "| 40, normal image tokens | MLX | 5.08 s | 82 to 85 J |\n"
            "| 40, normal image tokens | this package | 4.83 s | 63 J |\n"
            "| 44 dense, four times the tokens | this package | 13.45 s | 198 to 199 J |\n",
            repo="Xylolabs/M-CoreML",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("latency", "4.83", "s"), ("energy_j_per_input", "63", "J/page"),
            ("latency", "13.45", "s"), ("energy_j_per_input", "198-199", "J/page"),
        ])
        self.assertTrue(cards.contains("| 44 dense | 198 to 199 J |", "198-199"))

    def test_named_coreml_builds_speeds_and_first_word(self):
        repo = "Xylolabs/Qwen3-0.6B-CoreML"
        small = "Xylolabs/Qwen3-0.6B-ctx1024-CoreML"
        rows = self.read(
            "# Benchmarks\n\nEvery number was measured on one Mac mini with Apple M4. The original ran in PyTorch with FP32.\n\n"
            "## Accuracy and speed\n\nKL divergence (1,024 rows per language). Prefill and answer are tokens per second in the Core ML test program, "
            "the median of 5 calls at each of several fill levels.\n\n"
            "| Build | Context | Prefill, tokens/s | Answer, tokens/s | KL, WikiText-2 | KL, Korean Wikipedia |\n"
            "|---|---:|---:|---:|---:|---:|\n"
            "| **Qwen3-0.6B-ctx1024-CoreML**, 8-bit tables | 1,024 | 1,998 | 42.7 | 0.0008 | 0.0011 |\n"
            "| **Qwen3-0.6B-CoreML**, 8-bit tables | 2,048 | 1,295 | 29.0 | 0.0008 | 0.0011 |\n"
            "| anemll, 8-bit tables | 512 | 3,432 | 67.2 | 0.0016 | 0.0025 |\n\n"
            "## First word\n\nTime from sending a chat request to `xylo-npu serve` until the first text arrives, model loaded, median of 5 runs.\n\n"
            "| Prompt | Qwen3-0.6B-CoreML | Qwen3-0.6B-ctx1024-CoreML |\n|---:|---:|---:|\n"
            "| 25 tokens | 79 ms | 46 ms |\n| 49 tokens | 78 ms | 46 ms |\n",
            repo=repo, siblings=(small,), dedupe=True,
        )
        speeds = [r for r in rows if r["unit"] == "tok/s"]
        self.assertEqual(self.fields(speeds, "repo", "metric", "value"), [
            (repo, "prefill_tok_s", "1295"), (repo, "decode_tok_s", "29.0"),
            (small, "prefill_tok_s", "1998"), (small, "decode_tok_s", "42.7"),
        ])
        self.assertIn("Context 2,048 tokens", speeds[1]["conditions"])
        self.assertIn("5 calls", speeds[1]["conditions"])
        self.assertEqual(self.fields([r for r in rows if r["metric"] == "kl"], "dataset", "reference", "samples"),
                         [("WikiText-2", "FP32", "1,024 rows"), ("Korean Wikipedia", "FP32", "1,024 rows")] * 2)
        first = [r for r in rows if r["metric"] == "ttft"]
        self.assertEqual(self.fields(first, "repo", "value"), [(repo, "79"), (repo, "78"), (small, "46"), (small, "46")])
        self.assertIn("Prompt: 25 tokens", first[0]["conditions"])
        self.assertIn("Prompt: 49 tokens", first[1]["conditions"])

    def test_coreml_speed_keeps_both_context_fill_levels(self):
        repo = "Xylolabs/Qwen3-0.6B-CoreML"
        rows = self.read(
            "# Benchmarks\n\n## Accuracy and speed\n\n"
            "Prefill and answer are tokens per second, the median of 5 calls at each fill level.\n\n"
            "| Build | Context | Prefill, tokens/s | Answer, tokens/s |\n|---|---:|---:|---:|\n"
            "| Qwen3-0.6B-CoreML, 8-bit tables | 2,048 | 2,849 to 1,557 | 56.3 to 44.6 |\n\n"
            "- The first number is for up to 512 tokens, the second for more than 1,536.\n",
            repo=repo, dedupe=True,
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("prefill_tok_s", "2849", "tok/s"), ("prefill_tok_s", "1557", "tok/s"),
            ("decode_tok_s", "56.3", "tok/s"), ("decode_tok_s", "44.6", "tok/s"),
        ])
        for row, fill in zip(rows, ("up to 512", "more than 1,536") * 2):
            self.assertIn(fill + " tokens in use", row["conditions"])
            self.assertIn("Context 2,048 tokens", row["conditions"])

    def test_pine_scores_keep_the_printed_units_and_settings(self):
        rows = self.read(
            "# Pine-1 benchmarks\n\nBF16, greedy decoding with MTP off, unless a row says otherwise.\n\n"
            "## Comparison\n\nOutput limits: 65,536 tokens for AIME and GPQA; 16,384 for the rest.\n\n"
            "No model saw a picture on CSAT.\n\n"
            "| Category | Benchmark | Pine-1 | Raon-1-mini |\n|---|---|---:|---:|\n"
            "| Reasoning | GPQA Diamond | 84.6% (82.3 to 87.4, 5 runs) | 90.0% |\n"
            "| Instruction | IFBench (Inst / Prompt) | 47.7% / 44.7% | 50.0% / 49.0% |\n"
            "| Korean | 2027 CSAT (358 text questions, /352.5) | 315.5 | 320.0 |\n",
            repo="Xylolabs/Pine-1",
        )
        self.assertEqual(self.fields(rows, "variant", "label", "value", "unit"), [
            ("Pine-1", "GPQA Diamond", "84.6", "%"),
            ("Pine-1", "IFBench (Inst)", "47.7", "%"), ("Pine-1", "IFBench (Prompt)", "44.7", "%"),
            ("Pine-1", "2027 CSAT (358 text questions, /352.5)", "315.5", "points"),
        ])
        self.assertIn("BF16, greedy decoding with MTP off", rows[0]["conditions"])
        self.assertIn("65,536 output tokens at most", rows[0]["conditions"])
        self.assertEqual(rows[-1]["samples"], "358 questions")

    def test_pine_summary_uses_the_percent_note_and_the_maximum_for_csat(self):
        rows = self.read(
            "## Benchmarks\n\nPercent, higher is better, best in bold.\n\n"
            "| Benchmark | Pine-1 | Raon-1-mini |\n|-|-:|-:|\n"
            "| HLE, text | 16.8 | 17.0 |\n| 2027 CSAT (of 352.5) | 315.5 | 320.0 |\n",
            repo="Xylolabs/Pine-1", file="README.md",
        )
        self.assertEqual(self.fields(rows, "label", "value", "unit"),
                         [("HLE, text", "16.8", "%"), ("2027 CSAT (of 352.5)", "315.5", "points")])

    def test_coreml_summary_keeps_context_and_top1_corpus(self):
        repo = "Xylolabs/Qwen3-0.6B-CoreML"
        rows = self.read(
            "## Two sizes\n\n| Package | Context | First word, 25-token prompt | First word, 199-token prompt | Answer |\n"
            "|---|---:|---:|---:|---:|\n| Qwen3-0.6B-CoreML | 2,048 tokens | 79 ms | 227 ms | 29 tokens/s |\n\n"
            "## Accuracy\n\n| Text | KL divergence from the original | Same most likely token |\n|---|---:|---:|\n"
            "| Korean Wikipedia | 0.0011 | 98.5% |\n\nMeasured on the Neural Engine against the original in FP32, lower KL is better.\n",
            repo=repo, file="README.md",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"),
                         [("ttft", "79", "ms"), ("ttft", "227", "ms"), ("decode_tok_s", "29", "tok/s"),
                          ("kl", "0.0011", ""), ("top1", "98.5", "%")])
        self.assertIn("Context 2,048 tokens", rows[2]["conditions"])
        self.assertEqual((rows[-1]["dataset"], rows[-1]["reference"]), ("Korean Wikipedia", "FP32"))

    def test_prompt_length_conditions_and_server_start(self):
        rows = self.read(
            "# Benchmarks\n\nMeasured on TT-QuietBox 2 (4x Tenstorrent Blackhole `p300c`), batch 1, plain traced decode (MTP off).\n\n"
            "## Prompt Length\n\nOne request per length to the running server:\n\n"
            "| Prompt tokens | TTFT | Decode |\n|---:|---:|---:|\n| 4 | 0.34 s | 18.01 tok/s |\n| 22 | 0.49 s | 18.01 tok/s |\n\n"
            "## Start\n\n| Start | Kernels built | Until the server listens |\n|---|---:|---:|\n"
            "| First, store packed, empty kernel cache | 812 | 34 min 49 s |\n| Second | 0 | 170 s |\n",
            repo="Xylolabs/M-Strata-tt-model", dedupe=True,
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("ttft", "0.34", "s"), ("decode_tok_s", "18.01", "tok/s"), ("ttft", "0.49", "s"),
            ("decode_tok_s", "18.01", "tok/s"), ("latency", "2089", "s"), ("latency", "170", "s"),
        ])
        self.assertIn("Prompt 22 tokens", rows[3]["conditions"])
        self.assertEqual(rows[3]["hardware"], "4× Tenstorrent Blackhole p300c")
        self.assertTrue(cards.value_on_line(["| First | 812 | 34 min 49 s |"], 1, rows[-2]))

    def test_prompt_length_reads_ttft_without_a_decode_column(self):
        rows = self.read(
            "Measured on TT-QuietBox 2 (4x Tenstorrent Blackhole p300c).\n\n"
            "## Prompt Length\n\nTime to the first token, one request per length to the running server.\n\n"
            "| Prompt tokens | TTFT |\n|---:|---:|\n| 5 | 1.66 s |\n| 1,223 | 22.93 s |\n",
            repo="Xylolabs/M-Strata",
        )
        self.assertEqual(self.fields(rows, "variant", "metric", "value", "unit"), [
            ("Prompt 5 tokens", "ttft", "1.66", "s"), ("Prompt 1,223 tokens", "ttft", "22.93", "s"),
        ])
        self.assertIn("one request per length", rows[1]["conditions"])

    def test_prefill_modes_keep_the_median_and_drop_the_range(self):
        rows = self.read(
            "## Speed\n\n### Prompt graphs (`--prefill`)\n\n"
            "| Prompt | TTFT | Range | Resident NPU DRAM |\n|---|---:|---:|---:|\n"
            "| Token by token | 10,475.5 ms | 10,444.0 to 10,507.0 ms | 3,177,979,904 B |\n"
            "| `--prefill`, 16 tokens at a time | 1,582.9 ms | 1,582.2 to 1,583.6 ms | 3,196,301,312 B |\n"
            "| DEEPX v0.4.3 alpha | 1,113 ms | - | - |\n\n"
            "Medians of 2 runs per mode, 128 prompt tokens, 128 greedy output tokens. TTFT starts after the model is loaded.\n",
            repo="Xylolabs/M-DEEPX",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [("ttft", "10475.5", "ms"), ("ttft", "1582.9", "ms")])
        self.assertIn("128 prompt tokens", rows[1]["conditions"])

    def test_prompt_mode_summary_uses_the_printed_first_token_time(self):
        rows = self.read(
            "## Speed\n\nMedians of four runs on a DX-M1 with 128 prompt tokens and 128 output tokens.\n\n"
            "| Prompt mode | Time to first token | Text NPU memory |\n|---|---:|---:|\n"
            "| Token by token | 12,139.1 ms | 3.27 GiB |\n| `--prefill` (16 tokens at a time) | 1,026.8 ms | 3.28 GiB |\n",
            repo="Xylolabs/M-DEEPX", file="README.md",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("ttft", "12139.1", "ms"), ("memory", "3.27", "GiB"), ("ttft", "1026.8", "ms"), ("memory", "3.28", "GiB"),
        ])

    def test_drafter_rates_keep_mode_workload_and_requests(self):
        rows = self.read(
            "## With inclusionAI's drafter\n\nThe speed runs used four NVIDIA H200 GPUs and 5 drafted tokens, "
            "with 1,000 output tokens per request and 2 runs per value.\n\n"
            "| Mode | Text | Requests | Tokens/s without | Tokens/s with | Gain | First token without (s) | First token with (s) | Tokens per round |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
            "| sampled | mixed | 16 | 930.1 | 1,586.7 | 1.71x | 0.573 | 0.741 | 3.97 |\n",
            repo="Xylolabs/M-NVFP4",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("throughput", "930.1", "tok/s"), ("ttft", "0.573", "s"),
            ("spec_decode_tok_s", "1586.7", "tok/s"), ("ttft", "0.741", "s"), ("spec_acceptance", "3.97", "tok/round"),
        ])
        self.assertIn("16 concurrent requests", rows[0]["conditions"])
        self.assertIn("sampled", rows[0]["conditions"])
        self.assertEqual(rows[0]["hardware"], "4× NVIDIA H200")
        self.assertNotIn("5 drafted tokens", rows[0]["conditions"])
        self.assertIn("5 drafted tokens", rows[2]["conditions"])

    def test_drafter_corpus_columns_are_tokens_per_round(self):
        rows = self.read(
            "## Drafter\n\nTokens per round, the main model's own token included, with the same settings.\n\n"
            "| Main model | Prompts per text | GSM8K | HumanEval | MT-Bench |\n|---|---:|---:|---:|---:|\n"
            "| Published by inclusionAI | not stated | 4.616 | 4.671 | 3.334 |\n"
            "| IQ2_S | 4 | 4.686 | 3.524 | 3.025 |\n",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("spec_acceptance", v, "tok/round") for v in ("4.686", "3.524", "3.025")
        ])
        self.assertIn("GSM8K, 4 prompts", rows[0]["conditions"])

    def test_drafter_summary_inherits_its_units_from_the_caption(self):
        rows = self.read(
            "## With inclusionAI's drafter\n\nThe table gives output tokens per second on four NVIDIA H200 GPUs with 5 drafted tokens.\n\n"
            "| Text | Requests | Without | With | Gain |\n|---|---:|---:|---:|---:|\n| mixed | 16 | 930.1 | 1,586.7 | 1.71x |\n",
            repo="Xylolabs/M-NVFP4", file="README.md",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"),
                         [("throughput", "930.1", "tok/s"), ("spec_decode_tok_s", "1586.7", "tok/s")])
        self.assertIn("16 concurrent requests", rows[1]["conditions"])

    def test_decision_error_and_trial_throughput_read_only_our_file(self):
        rows = self.read(
            "# Benchmarks\n\nThe reference is the answers of antdigital-ai's BF16 weights, computed in FP32.\n\n"
            "## Accuracy\n\nThe set contains 200 prompts per task and language. Each measure gives English and Chinese equal weight.\n\n"
            "| Measure | 5.18 GB | antdigital-ai Q4_K_M | Difference in percentage points | Paired 95% interval |\n"
            "|---|---:|---:|---:|---:|\n| Single-choice probability error | 1.61% | 2.37% | -0.753 | [-1.089, -0.428] |\n\n"
            "## Throughput and peak memory\n\n200 timed requests, one at a time, with model loading outside the timed interval.\n\n"
            "| Placement | File | Trial prompts/s | Median prompts/s | Median peak RSS (MiB) | Median peak VRAM (MiB) |\n"
            "|---|---|---:|---:|---:|---:|\n"
            "| H200 GPU | Xylolabs | 9.72, 9.60, 9.81 | 9.72 | 5,299 | 5,950 |\n"
            "| H200 GPU | antdigital-ai Q4_K_M | 9.64, 3.05, 9.85 | 9.64 | 5,298 | 5,950 |\n",
            repo="Xylolabs/LingDT-Decision-Fast-1.1-GGUF",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("fidelity", "1.61", "%"), ("throughput", "9.72", "prompts/s"), ("throughput", "9.60", "prompts/s"),
            ("throughput", "9.81", "prompts/s"), ("throughput", "9.72", "prompts/s"), ("memory", "5299", "MiB"), ("memory", "5950", "MiB"),
        ])
        self.assertEqual((rows[0]["reference"], rows[0]["samples"]), ("BF16", "400 prompts"))

    def test_silicon_pass_counts_and_distinct_decode_statistics(self):
        rows = self.read(
            "## Throughput (pp128 / tg32, ctx_len=1024)\n\n"
            "| Configuration | Target | QNN Binaries | Cold Load | Prefill (pp128) | Decode (tg32) | Host RSS | Peak Temp |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|\n"
            "| W4A16 | QCS6490 DragonWing | 395.6 MB | 1.02 s | 239.31 tokens/s (534.9 ms) | "
            "13.38 tokens/s (median 74.72 ms per token, mean 75.29 ms per token) | 219 MB | 45.7 °C |\n\n"
            "## Accuracy and Live Silicon Parity\n\nLive HTP v68 silicon evaluation ran greedy decoding (max_new_tokens=160):\n\n"
            "| Evaluation | Pass / Total | At Token Limit | Notes |\n|---|---:|---:|---|\n"
            "| 96-question benchmark (live HTP v68 silicon) | 71 / 96 (74.0%) | 0 | Persistent session |\n"
            "| 96-question benchmark (PyTorch BF16) | 73 / 96 (76.0%) | 0 | Same prompt template |\n",
            repo="Xylolabs/M-QC",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"), [
            ("latency", "1.02", "s"), ("prefill_tok_s", "239.31", "tok/s"), ("prefill_time", "534.9", "ms"),
            ("decode_tok_s", "13.38", "tok/s"), ("tpot", "74.72", "ms/tok"), ("tpot", "75.29", "ms/tok"),
            ("memory", "219", "MB"), ("answer_check", "71/96", ""), ("fidelity", "0", ""),
        ])
        self.assertIn("ctx_len=1024", rows[3]["conditions"])
        self.assertEqual(self.fields(rows[4:6], "label"), [("TPOT (median)",), ("TPOT (mean)",)])

    def test_silicon_summary_reads_own_pass_count_and_peak_rss(self):
        rows = self.read(
            "## Benchmarks\n\nMeasured on QCS6490 DragonWing (Hexagon HTP v68, burst mode, ctx_len=1024, taskset -c 4).\n\n"
            "| Hardware | Precision | QNN Binaries | pp128 (tokens/s) | tg32 (tokens/s) | Accuracy (96q) | RSS / Peak Temp |\n"
            "|---|---|---:|---:|---:|---:|---:|\n"
            "| QCS6490 DragonWing | W4A16 + UINT8 KV + W8 head | 395.6 MB | 239.31 | 13.38 | 71/96 (BF16 73/96) | 219 MB / 45.7 °C |\n",
            repo="Xylolabs/M-QC", file="README.md",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "unit"),
                         [("prefill_tok_s", "239.31", "tok/s"), ("decode_tok_s", "13.38", "tok/s"),
                          ("answer_check", "71/96", ""), ("memory", "219", "MB")])

    def test_image_fidelity_keeps_the_component_and_text_check(self):
        rows = self.read(
            "## Files\n\n| File | Part | Size |\n|---|---|---:|\n"
            "| M-Q4_K_M.gguf | DiT | 4.13 GB |\n| M-TE-Q4_K_M.gguf | Text encoder | 11.82 GB |\n\n"
            "## Accuracy\n\nOn 16 prompts, relative L2 compares DiT predictions to BF16 per step, "
            "LPIPS and PSNR compare final images, and OCR counts images with the full quoted text.\n\n"
            "| Quant | Part | Size | Relative L2 ↓ | LPIPS ↓ | PSNR ↑ | OCR ↑ |\n|---|---|---:|---:|---:|---:|---:|\n"
            "| Q4_K_M | DiT | 4.13 GB | 0.0842 | 0.1434 | 20.01 dB | 17/18 |\n"
            "| Q4_K_M | Text encoder | 11.82 GB | 0.0319 | 0.0739 | 24.45 dB | 17/18 |\n"
            "| Abiray Q4_K_M | Text encoder | 11.98 GB | 0.0420 | 0.0945 | 21.69 dB | 13/18 |\n"
            "| Q4_K_M | DiT | 4.16 GB | 0.1100 | 0.2222 | 18.60 dB | 14/18 |\n",
        )
        self.assertEqual(self.fields(rows, "variant", "value"), [
            (f"Q4_K_M · {part}", v) for part, values in (
                ("DiT", ("0.0842", "0.1434", "20.01", "17/18")),
                ("Text encoder", ("0.0319", "0.0739", "24.45", "17/18")),
            ) for v in values
        ])

    def test_probability_gap_is_a_score_and_wql_delta_is_a_difference(self):
        rows = self.read(
            "## Accuracy\n\nLower token KL means a closer match to upstream BF16.\n\n"
            "| MLX checkpoint | Mean option probability gap |\n|---|---:|\n| Xylolabs 3-bit | 0.00244 |\n",
            repo="Xylolabs/M-MLX-3bit",
        )
        rows += self.read(
            "## Accuracy\n\n"
            "On 32 unseen series, WQL delta is the change in weighted quantile loss versus FP32.\n\n"
            "| Quant | WQL delta |\n|---|---:|\n| MLX 8-bit | -0.000065 |\n",
            repo="Xylolabs/M-MLX-8bit",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "reference", "samples"),
                         [("fidelity", "0.00244", "BF16", "")])

    def test_metadata_tables_do_not_emit_measurements(self):
        rows = self.read(
            "## Build Configuration\n\n| Field | Value |\n|---|---|\n| Calibration set | 191 sequences |\n\n"
            "## Inputs and outputs\n\n| Name | Shape | Contents |\n|---|---|---|\n"
            "| hide | B x 1 x 1 x N, FP16 | 0 for tokens, -10000 for padding |\n\n"
            "## Memory budget\n\n| GPU | -ngl | GPU KV ≤ | GPU buffer budget |\n|---|---:|---:|---:|\n"
            "| 24 GB | 5 | 0.04 GB | 6.47 GB |\n",
        )
        self.assertEqual(rows, [])

    def test_startup_incompatibility_does_not_withhold_pytorch_scores(self):
        self.assertFalse(build.VLLM_NOTICE.search("> **This repo does not start in current vLLM.** Cloudflare runs clef-2 with Python."))
        self.assertTrue(build.VLLM_NOTICE.search("> **This build can lose much accuracy in vLLM.** A corrected build is coming."))


    def test_qualcomm_table_requires_the_tested_chip(self):
        rows = self.read(
            "## Speed\n\n"
            "| Configuration | Target | QNN Binaries | Cold Load | Decode (tg32) |\n"
            "|---|---|---:|---:|---:|\n"
            "| W4A16 | QCS8550 | 310 MB | 0.8 s | 46.00 tok/s |\n"
            "| W4A16 | QCS6490 CPU | 310 MB | 1.5 s | 3.50 tok/s |\n"
            "| W4A16 | QCS6490 Adreno GPU | 310 MB | 1.1 s | 22 tok/s |\n"
            "| W4A16 | QCS6490 DragonWing (HTP v68) | 395.6 MB | 1.02 s | 13.38 tok/s |\n",
            repo="Xylolabs/M-QC",
        )
        self.assertEqual(self.fields(rows, "metric", "value", "hardware"), [
            ("latency", "1.02", "QCS6490 DragonWing"),
            ("decode_tok_s", "13.38", "QCS6490 DragonWing"),
        ])

    def test_unlabeled_comparison_size_is_not_ownership(self):
        rows = self.read(
            "## Accuracy\n\n| Measure | 5.18 GB | Other build | Difference | Paired 95% interval |\n"
            "|---|---:|---:|---:|---:|\n| Single-choice probability error | 1.61% | 2.37% | -0.753 | [-1.089, -0.428] |\n",
        )
        self.assertEqual(rows, [])

    def test_another_format_is_not_a_coreml_package(self):
        rows = self.read(
            "## Accuracy and speed\n\nPrefill and answer are tokens per second.\n\n"
            "| Build | Context | Prefill, tokens/s | Answer, tokens/s |\n|---|---:|---:|---:|\n"
            "| M-QC | 512 | 200 | 27 |\n| Other-CoreML | 1,024 | 800 | 21 |\n",
            repo="Xylolabs/M-CoreML", siblings=("Xylolabs/M-QC", "Xylolabs/Other-CoreML"),
        )
        self.assertEqual(rows, [])

    def test_reference_perplexity_and_split_identity(self):
        rows = self.read(
            "## Logit Accuracy vs Native MXFP4 Reference\n\n"
            "| Split | Tokens | Mean KL | PPL (Blackhole) | PPL (Ref) | Active Logit PCC |\n"
            "|---|---:|---:|---:|---:|---:|\n| chat | 1,020 | 0.287529 | 11.426 | 8.871 | 0.8556 |\n",
            repo="Xylolabs/M-Strata-tt-model",
        )
        self.assertEqual(self.fields(rows, "metric", "dataset", "value", "reference"), [
            ("kl", "chat", "0.287529", "native MXFP4"), ("ppl", "chat", "11.426", ""),
            ("pcc", "chat", "0.8556", "native MXFP4"),
        ])
        self.assertEqual(build.find_ref("Against BF16 GGUF dequantized from the FP8 original."), "BF16")

    def test_run_rate_uses_tokens_per_second_and_one_request(self):
        rows = self.read(
            "## Start test\n\nDecode speed for one request on four NVIDIA H200 GPUs:\n\n"
            "| Run | Decode tokens/s |\n|---:|---:|\n| 1 | 98.2 |\n| 2 | 98.2 |\n",
            repo="Xylolabs/M-NVFP4", dedupe=True,
        )
        self.assertEqual(self.fields(rows, "value", "unit", "hardware", "conditions"),
                         [("98.2", "tok/s", "4× NVIDIA H200", "Single request, plain decode")] * 2)

    def test_shared_mlx_drafter_measurement_belongs_to_the_tested_main_model(self):
        table = (
            "## MTP Speculative Decoding Acceptance (oMLX)\n\n"
            "Measured on `M-MLX-4bit` in `oMLX` on NVIDIA H200.\n\n"
            "| K | Acceptance | Mean len | Parity vs MTP-off |\n"
            "|---:|---:|---:|---:|\n| 1 | 77.50% (310/400) | 1.775 | 12/16 |\n"
        )
        self.assertEqual(self.read(table, repo="Xylolabs/M-MLX-6bit"), [])
        rows = self.read(table, repo="Xylolabs/M-MLX-4bit")
        self.assertEqual(self.fields(rows, "label", "value"), [
            ("Acceptance", "77.50"), ("Tokens per round", "1.775"), ("Parity vs MTP-off", "12/16"),
        ])

    def test_cpu_emulation_is_not_blackhole_performance(self):
        rows = self.read(
            "## MTP Speculative Decoding Acceptance (CPU Emulation)\n\n"
            "| Drafter | K | Acceptance |\n|---|---:|---:|\n| bfp4-packed/ | 1 | 68.76% |\n",
            repo="Xylolabs/M-Tenstorrent-Tensix",
        )
        self.assertEqual(rows, [])

    def test_all_checked_answers_survive_the_card_rewrite(self):
        rows = self.read(
            "## Answers\n\n299 of the 1,200 prompts have a checkable result.\n\n"
            "| File | Short questions | Tool calls | Long texts | All |\n"
            "|---|---:|---:|---:|---:|\n| Q6_K | 152 of 160 | 40 of 40 | 3 of 3 | 277 of 299 |\n",
            repo="Xylolabs/M-GGUF",
        )
        self.assertIn(("All checked answers", "277/299"), self.fields(rows, "label", "value"))

    def test_full_scores_take_precedence_over_rounded_summary(self):
        header = "| Quant | Wiki KL / top-1 | {} |\n|---|---:|---:|\n"
        rows = self.read(
            "## Accuracy\n\n" + header.format("Answers") + "| Xylolabs Q8_0 | 0.001249 / 98.17% | 4/6 |\n\n"
            "## Accuracy, all columns\n\n"
            "| Quant | Wiki KL / top-1 | Strict answers | Key answers |\n|---|---:|---:|---:|\n"
            "| Xylolabs Q8_0 | 0.001249 / 98.172% | 4/6 | 4/6 |\n",
            dedupe=True,
        )
        self.assertIn(("Wiki top-1", "98.172"), self.fields(rows, "label", "value"))
        self.assertIn(("Strict answers", "4/6"), self.fields(rows, "label", "value"))
        self.assertIn(("Key answers", "4/6"), self.fields(rows, "label", "value"))
        self.assertNotIn("98.17", [r["value"] for r in rows])


class Fetch(unittest.TestCase):
    def test_offline_fetch_uses_cache_paths_for_pins_and_main(self):
        repo, pinned, latest = "Xylolabs/M", "a" * 40, "b" * 40
        revisions = {repo: latest}
        with mock.patch("builtins.open", mock.mock_open(read_data=b"card")) as read:
            self.assertEqual(cards.cached_fetch("cache", revisions, repo, pinned, "README.md"), (b"card", None))
            read.assert_called_with(str(pathlib.Path("cache", "Xylolabs__M", pinned, "README.md")), "rb")
            self.assertEqual(cards.cached_fetch("cache", revisions, repo, "main", "README.md"), (b"card", None))
            read.assert_called_with(str(pathlib.Path("cache", "Xylolabs__M", latest, "README.md")), "rb")
        with mock.patch("builtins.open", side_effect=FileNotFoundError):
            self.assertEqual(cards.cached_fetch("cache", revisions, repo, pinned, "README.md")[1][0], 404)

    def run_fetch(self, outcomes):
        waits, left = [], list(outcomes)

        def get(*_):
            o = left.pop(0)
            if isinstance(o, Exception):
                raise o
            return o

        return cards.fetch("org/repo", "a" * 40, "README.md", None, get=get, sleep=waits.append), waits

    def test_rate_limit_is_retried_after_the_time_the_server_asks_for(self):
        (body, err), waits = self.run_fetch([http_error(429, 7), http_error(503), b"card"])
        self.assertEqual((body, err), (b"card", None))
        self.assertEqual(waits[0], 7)
        self.assertGreaterEqual(waits[1], 4)

    def test_missing_card_is_not_retried(self):
        (body, err), waits = self.run_fetch([http_error(404)])
        self.assertIsNone(body)
        self.assertEqual((err[0], waits), (404, []))

    def test_gives_up_after_the_last_try(self):
        (body, err), waits = self.run_fetch([http_error(429)] * cards.TRIES)
        self.assertIsNone(body)
        self.assertEqual((err[0], len(waits)), (429, cards.TRIES - 1))


class Verdict(unittest.TestCase):
    def status(self, *a):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cards.verdict(*a)
        return code, out.getvalue()

    def test_exit_codes(self):
        self.assertEqual(self.status([], [])[0], 0)
        self.assertEqual(self.status(["row"], [])[0], 1)
        code, text = self.status([], ["card"])
        self.assertEqual(code, 3)
        self.assertNotIn("FAIL", text)
        self.assertEqual(self.status(["row"], ["card"])[0], 1)


class CsvShape(unittest.TestCase):
    def test_every_row_has_as_many_fields_as_the_header(self):
        for path in sorted((ROOT / "data").glob("*.csv")):
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            bad = [i for i, r in enumerate(rows, 1) if len(r) != len(rows[0])]
            self.assertEqual(bad, [], path.name)


class ChartTolerance(unittest.TestCase):
    def test_one_level_passes_and_two_do_not(self):
        try:
            import numpy as np
            import check_charts
        except ModuleNotFoundError:
            self.skipTest("needs the chart wheels")
        a = np.zeros((2, 2, 3), np.uint8)
        b = a.copy()
        b[0, 0, 0] = 1
        self.assertTrue(check_charts.one_level_apart(a, b))
        b[0, 0, 0] = 2
        self.assertFalse(check_charts.one_level_apart(a, b))
        self.assertFalse(check_charts.one_level_apart(a, a[:1]))


class DocTables(unittest.TestCase):
    ROW = {"model": "M-1B", "variant": "bfp8", "pp512_tok_s": "419.68", "tg128_d0_tok_s": "87.11",
           "tg128_d4096_tok_s": "", "decode_power_w": ""}
    PAGE = "| Model | Variant | pp512 (tok/s) | tg128 d0 (tok/s) |\n| --- | --- | ---: | ---: |\n| M-1B | `bfp8` | %s | %s |"

    def test_blackhole_page_matches_the_csv(self):
        self.assertEqual(tables.problems(), [])

    def test_blackhole_batch_tables_match_the_csv(self):
        self.assertEqual(tables.batch_problems(), [])

    def test_stale_and_repeated_rows_are_reported(self):
        self.assertEqual(tables.problems(self.PAGE % ("419.7", "87.11"), [self.ROW]), [])
        self.assertEqual(len(tables.problems(self.PAGE % ("341.5", "75.48"), [self.ROW])), 1)
        self.assertEqual(len(tables.problems(self.PAGE % ("419.7", "87.11"), [self.ROW, dict(self.ROW)])), 1)

    def test_speech_tables_hold_the_newest_rows(self):
        self.assertEqual(tables.speech_problems(), [])
        old = {"task": "asr", "model": "M", "variant": "v", "mode": "eager", "primary_value": "0.05",
               "power_w": "40.1", "date": "2026-12-12"}
        new = dict(old, primary_value="0.04", date="2026-12-19")
        page = "| Model | Variant | RTF | Chip power (W) | Date |\n|---|---|---|---|---|\n| M | `v` | %s | 40.1 | %s |"
        self.assertEqual(tables.speech_problems(page % ("0.04", "2026-12-19"), [old, new]), [])
        # A stale row is reported twice: the page's row, and the newest row the page lacks.
        self.assertEqual(len(tables.speech_problems(page % ("0.05", "2026-12-12"), [old, new])), 2)


class ReadmeCounts(unittest.TestCase):
    def test_platform_table_matches_the_csvs(self):
        self.assertEqual(counts.problems(), [])


if __name__ == "__main__":
    unittest.main()
