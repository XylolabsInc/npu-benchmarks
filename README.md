<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu-benchmarks</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/Xylolabs/collections"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Measured speed, power and accuracy of AI models on NPUs: Tenstorrent Blackhole, DEEPX DX-M1, Mobilint MLA100, QCS6490 DragonWing and Apple Neural Engine, with GPU and CPU runs to compare. The numbers are CSV files, and the reports and charts are made from them.

[Hugging Face collections](https://huggingface.co/Xylolabs/collections) · [Xylolabs](https://xylolabs.com)

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/npu-benchmarks by following its docs/agent-quickstart.md
```

## Slowstart for humans

The measurements are plain CSV files in [`data/`](data/), so you can read them here or in a spreadsheet without installing anything. The [table below](#platforms-and-data) links each platform's report and CSV.

To draw the charts yourself on Ubuntu or Debian (Python 3.12 or newer, no NPU):

```sh
sudo apt update && sudo apt install -y git python3-venv
git clone --branch v0.4.0 --depth 1 https://github.com/XylolabsInc/npu-benchmarks.git
cd npu-benchmarks
python3 -m venv .venv && . .venv/bin/activate
pip install -r scripts/requirements-charts.txt
python scripts/render_charts.py --out my-charts   # takes a few minutes
ls my-charts | wc -l
```

```text
28
```

`my-charts/` now holds 28 PNG files, each chart in a light and a dark version. [methodology.md](docs/methodology.md) says how the numbers were measured.

## Platforms and data

x86 PCIe NPU host (DX-M1 and MLA100): AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic).

| Platform | Hardware | Dataset | Report | CSV |
| --- | --- | --- | --- | --- |
| Tenstorrent Blackhole | 4 x Blackhole p300c (128 GB GDDR6) | 695 LLM/VLM rows (1c/2c/4c) + 106 ASR/TTS/vision/VLA/classifier rows + 8 multi-user rows | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [llm](data/tenstorrent-blackhole-llm.csv), [tasks](data/tenstorrent-blackhole-tasks.csv), [batch](data/tenstorrent-blackhole-batch.csv) |
| DEEPX DX-M1 | DX-M1 (4 GB LPDDR5, PCIe 3.0 x4 8 GT/s, fw 2.7.6 or 2.8.1, `dxm1-open` 3.0.0 to 3.2.3) | 137 open-stack rows (`dxcc` + `dx-com` LLMs, VLMs, ASR, TTS, vision) + 16 openpilot rows | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | [open-runtime](data/deepx-dx-m1-open-runtime.csv), [deepx-dx-m1](data/deepx-dx-m1.csv) |
| Mobilint MLA100 (ARIES) | MLA100 (PCIe 4.0 x8 16 GT/s, 16 GiB LPDDR4X, fw `1.2.8` or `1.2.9`) | 135 open-stack rows across 34 `-Mobilint-ARIES` repos (`aries-open-runtime` + `mxcc`, incl. 43 openpilot rows) | [mobilint-mla100.md](docs/mobilint-mla100.md) | [mobilint-mla100](data/mobilint-mla100.csv) |
| Qualcomm (QCS6490 DragonWing) | Hexagon HTP v68 NPU + Kryo CPU | 160 rows across 54 `-QC` repos, unpublished builds and Kryo CPU baselines | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490](data/qualcomm-qcs6490.csv) |
| Apple Neural Engine (M4) | Mac mini, Apple M4 | 13 Core ML package rows | [apple-neural-engine.md](docs/apple-neural-engine.md) | [apple-neural-engine](data/apple-neural-engine.csv) |
| Cross-hardware | NVIDIA H200, GB10, Apple Silicon, Arc B390, Snapdragon, Pi 5 | 211 LLM rows + speech tables | [cross-hardware.md](docs/cross-hardware.md), [npu-comparison.md](docs/npu-comparison.md) | [cross-hardware-llm](data/cross-hardware-llm.csv) |

## Model card numbers

The card tables have 7,523 performance rows and 18,613 accuracy rows.

[model-card-performance.csv](data/model-card-performance.csv) and [model-card-accuracy.csv](data/model-card-accuracy.csv) copy the numbers from the tables in the public [Xylolabs Hugging Face](https://huggingface.co/Xylolabs) cards (`README.md` and `BENCHMARKS.md`). The first file has speed, TTFT, power and energy; the second has KL, top-1, perplexity, MMLU, cosine, WER, answer checks and, as `chinese_char_replies`, the share of Korean replies with Chinese characters (lower is better). A row gives the repo, the build or file, the reference (BF16 or FP32), the dataset and sample count when the card states them, the SHA-256 of the card file (`card_sha256`), and a `source` link to the card line at the revision the build read. Third-party quants, reference models, per-prompt outputs and file sizes are left out, and so are accuracy values from cards that open with a notice about their output in vLLM.

```sh
python3 scripts/build_model_card_data.py   # re-read the cards and rewrite both files
python3 scripts/check_model_card_data.py   # confirm every value is on its cited line
```

## Charts

Generated from `data/*.csv` with [scripts/render_charts.py](scripts/render_charts.py). The other charts live in [docs/npu-comparison.md](docs/npu-comparison.md), [docs/cross-hardware.md](docs/cross-hardware.md), [docs/deepx-dx-m1.md](docs/deepx-dx-m1.md), and [docs/mobilint-mla100.md](docs/mobilint-mla100.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/cross-hardware-same-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/cross-hardware-same-model-light.png">
  <img alt="Same-model LLM decode throughput across hardware" src="assets/charts/cross-hardware-same-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/npu-only-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/npu-only-llm-by-model-light.png">
  <img alt="NPU-only LLM and VLM decode throughput by model" src="assets/charts/npu-only-llm-by-model-light.png" width="100%">
</picture>

## Our stacks vs the vendor stacks

[docs/stock-vs-ours.md](docs/stock-vs-ours.md) runs the same models on the same cards with parts of the vendor's compiler, runtime and driver replaced by ours. On DX-M1 the same-file tests record 1.43x to 1.77x the DEEPX decode rate across three models. Our compiler alone gives 1.09x and 1.10x on two LLMs, compiler and runtime together 1.08x to 1.15x on ResNet-50 and MobileNetV2; on five detectors our builds range from 0.88x to 1.10x. On QCS6490 DragonWing, Qualcomm AI Hub's Whisper-large-v3-turbo encoder delivers 1.15x our throughput on the same board. Our encoder tracks FP32 more closely. Tenstorrent has no vendor-stack run yet; its rows compare TT-NN's ops with our kernels inside our runner.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/stock-vs-ours-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/stock-vs-ours-summary-light.png">
  <img alt="Ratio of our stack to the vendor stack on the same card, per model" src="assets/charts/stock-vs-ours-summary-light.png" width="100%">
</picture>

Across 19 published packs, 12 have lower TPOT, 5 have lower TTFT, and 3 have both against DEEPX v0.4.3 alpha. [DX-M1 model timings](docs/deepx-dx-m1.md)

## Snapshot (batch 1, MTP off)

Full tables (power, TTFT, KL, vision, speech, openpilot, and GR00T MuJoCo simulation) live in `docs/`.

| Platform | Model | Config | Decode (tok/s) | Notes |
| --- | --- | --- | ---: | --- |
| Blackhole p300c (1c) | Llama-3.2-1B-Instruct | `bfp4-packed`, `--kernels` | 279.54† | `tg128 d0`, 65.6 W (0.205 J/tok at a sustained 320.48 tok/s) |
| Blackhole p300c (4c TP4) | Llama-3.1-8B-Instruct | `bfp4-packed`, `--kernels` | 114.31 | `tg128 d0`, 245.8 W (2.019 J/tok at a sustained 121.75 tok/s) |
| Mobilint MLA100 | MiniCPM5-1B | W8A16 Global8, `mxcc` | 51.94 | `tg128`, 857 MiB DDR, Wiki KL 0.0029 |
| Mobilint MLA100 | Qwen3.5-0.8B | W8A16 Global8, `mxcc` | 52.31 | `tg128`, 735 MiB DDR, Wiki KL 0.0017 |
| DEEPX DX-M1 | Qwen3.5-0.8B | DXNN v9, `dxcc` | 45.48 | TTFT 243.4 ms, Wiki KL 0.0201 |
| DEEPX DX-M1 | Gemma-4-E2B-it | DXNN v9, fused two-plane decode | 14.40 | TTFT 424.7 ms, WikiText-2 KL 0.03384 (simulator) |
| DEEPX DX-M1 | Gemma-4-E4B-it | DXNN v9, W6, three-core FFN | 9.67 | TTFT 915.1 ms with `--prefill` |
| QCS6490 DragonWing | MiniCPM5-1B | `W4A16`, HTP v68 | 22.04 | `tg32` (`pp128` 611.27), 176 MB RSS |
| QCS6490 DragonWing | Gemma-4-E2B-it | `W4A16` + INT8 PLE, HTP v68 | 7.52 | `tg32` (`pp128` 218.46), 488 MB RSS |

Blackhole rows show the fastest traced build whose KL divergence to BF16 is no worse than that of GGUF Q4_K_M ([blackhole-kl.csv](data/blackhole-kl.csv)). † The card gives no Q4_K_M value.

## Related repositories

- Tenstorrent: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), [tt-strata](https://github.com/XylolabsInc/tt-strata), [oTensix](https://github.com/XylolabsInc/oTensix), [tensix-video](https://github.com/XylolabsInc/tensix-video)
- DEEPX: [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot), [HF DEEPX](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5)
- Mobilint: [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite), [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler)
- Qualcomm: [HF QC NPU](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87)

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
Apple and Core ML are trademarks of Apple Inc.
