# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline tests: python3 -m unittest discover -s tests"""
import contextlib
import csv
import email.message
import io
import pathlib
import sys
import unittest
import urllib.error

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import blackhole_pick as bh  # noqa: E402
import build_model_card_data as build  # noqa: E402
import check_doc_tables as tables  # noqa: E402
import check_model_card_data as cards  # noqa: E402
import check_readme_counts as counts  # noqa: E402


def http_error(code, retry_after=None):
    h = email.message.Message()
    if retry_after is not None:
        h["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError("https://huggingface.co/api/x", code, "error", h, None)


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

    def test_core_ml_rows_name_the_unit_they_ran_on(self):
        ex = build.Extractor(["Xylolabs/M-CoreML"], {"Xylolabs/M-CoreML": "coreml"})
        ex.card("Xylolabs/M-CoreML", "coreml", "BENCHMARKS.md", "0" * 40, "# M\n\n## Speed\n\n| Build | Runs on | Time per page |\n|---|---|---:|\n"
                "| Core ML int8 (this package) | Neural Engine | 49.0 ms |\n| Core ML int8 (this package) | GPU | 66.8 ms |\n")
        self.assertEqual([(r["value"], r["hardware"]) for r in ex.records], [("49.0", "Apple Neural Engine"), ("66.8", "Apple GPU")])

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

    def test_rebuilds_are_not_shown_as_published_files(self):
        ex = build.Extractor(["Xylolabs/M-DEEPX"], {"Xylolabs/M-DEEPX": "deepx-dx-m1"})
        ex.card("Xylolabs/M-DEEPX", "deepx-dx-m1", "BENCHMARKS.md", "0" * 40, "# M\n\n## Re-measured on 2026-12-22\n\n"
                "| DXNN | FPS | EV6 Cosine |\n|---|---:|---:|\n| Springbock IQR-300 | 95.11 | 0.997110 |\n\n"
                "| Rebuild | FPS | EV6 Cosine |\n|---|---:|---:|\n| Cheddar IQR-300 | 90.98 | 0.989617 |\n")
        got = {r["value"]: r["variant"].endswith("(rebuild, not the published file)") for r in ex.records}
        self.assertEqual(got, {"95.11": False, "0.997110": False, "90.98": True, "0.989617": True})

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

    def test_comparison_table_matches_published_packs(self):
        import csv
        import re
        root = pathlib.Path(__file__).resolve().parent.parent
        with open(root / "data" / "published-packs.csv", newline="", encoding="utf-8") as f:
            packs = {r["repo"]: float(r["decode_tok_s"]) for r in csv.DictReader(f)}
        text = (root / "docs" / "npu-comparison.md").read_text(encoding="utf-8")
        cells = re.findall(r"\[([\d.]+)\]\(https://huggingface\.co/(Xylolabs/[\w.-]+)\)", text)
        self.assertGreater(len(cells), 50)
        self.assertEqual([c for c in cells if c[0] != f"{packs[c[1]]:.1f}"], [])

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
            self.assertEqual(cell, (f"{float(picked['tg128_d0_tok_s']):.1f}" if picked else "-") + mark, model)
            checked += 1
        self.assertGreater(checked, 40)

    def test_a_row_that_starts_with_a_dash_is_no_separator(self):
        for line in ("| - | 83.3% |", "| -5 | 1 |", "- item"):
            self.assertEqual(self.rows(line), [], line)


class Fetch(unittest.TestCase):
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
