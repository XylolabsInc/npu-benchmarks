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

This repo measures inference speed, power, and accuracy on NPUs, with GPU and CPU baselines.

On Mobilint MLA100, Qwen3.5-0.8B built with our compiler (W8A16) decodes at [52.31 tokens/s](docs/mobilint-mla100.md#mxcc-compiled-2026-edge-llms-qwen35-minicpm5-and-kanana-2-global8-m64) with 128 generated tokens.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038) · [Xylolabs](https://xylolabs.com)

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/npu-benchmarks for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names.
4. Run the smoke test. It should end with:
   OK
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you download anything large.
```

Then ask for what you need, for example:

- "Which of these NPUs runs Qwen3-4B fastest, and at how many joules per token? Cite the CSV rows."
- "Plot decode speed against power for the models I name."

Nothing here needs an NPU or root. The chart check takes a few minutes, and the optional card check downloads about 1,400 files from Hugging Face. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

No NPU is involved. The scripts read `data/*.csv` and the public Hugging Face cards. Check the host:

```sh
uname -sm                     # Linux x86_64 or Darwin arm64 (both tried)
python3 -c 'import sys; print(sys.version_info >= (3, 12))'  # True (the pinned numpy 2.5.5 needs 3.12+)
uv --version                  # any uv; verified with 0.9.8
df -Pk . | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'  # disk-ok
curl -sI https://huggingface.co | head -n 1  # HTTP/2 200 (only the card check needs the Hub)
```

Clone the `v0.3.0` tag and install the pinned chart wheels:

```sh
git clone --branch v0.3.0 --depth 1 https://github.com/XylolabsInc/npu-benchmarks.git
cd npu-benchmarks
uv venv .venv
uv pip install --python .venv/bin/python -r scripts/requirements-charts.txt
```

Smoke test, offline, about a second. It checks that every CSV row is complete and that the tables in the README and on the Blackhole page agree with the CSVs:

```sh
python3 -m unittest discover -s tests 2>&1 | tail -n 1
# OK
```

Chart check, offline, one to three minutes. `check_charts.py` redraws all 28 charts from `data/*.csv` into a temporary directory and compares them with `assets/charts`. On Linux x86_64:

```sh
.venv/bin/python scripts/check_charts.py; echo "exit $?"
# 28 of 28 charts byte-identical to a fresh render
# exit 0
```

The PNGs carry no timestamp or version text. On an Apple Silicon Mac, two charts come out one color level different in about 100 pixels; the check accepts that and exits 0.

Card check, online. It fetches about 1,400 card files, takes about a minute and a half and exits 1 if any row fails. Rate limits and network errors are retried; if some cards still can't be downloaded, it lists them as `NOT CHECKED` and exits 3. Each row pins its card by SHA-256 as well as by revision, so a revision that a later release squashed away is matched on `main` by the file's hash:

```sh
python3 scripts/check_model_card_data.py | grep -E '^(OK|FAIL|NOT CHECKED)'
# OK: every value appears in its source card
```

Common failures:

- `ModuleNotFoundError: No module named 'numpy'` (or `'matplotlib'`) → run the chart scripts with `.venv/bin/python`.
- `check_charts.py` exits 1 with `pixels differ (stale, re-render and commit)` → on Linux x86_64, the data changed after the last render; run `.venv/bin/python scripts/render_charts.py` there and commit the PNGs. Don't commit renders from a Mac.
- `check_charts.py` exits 3 with `bytes differ, pixels match (different encoder build)` → the venv has other matplotlib, Pillow or zlib builds; reinstall from `scripts/requirements-charts.txt`.
- `NOT CHECKED: <N> rows` and exit 3 → Hugging Face refused or dropped some downloads; run it again later, or with a token, which has a higher rate limit.
- `changed since the pin (revision <sha> squashed away); rebuild with build_model_card_data.py` → the card changed after the CSVs were built; rebuild both CSVs and commit them.
- `SKIP: <N> rows on <M> gated or private card files` → expected without a token, and the check still passes. To include them, save a token for an account with access in a file and pass `--token-file PATH` or set `HF_TOKEN_PATH`; both scripts also read `~/.cache/huggingface/token`.

Outputs:

- `assets/charts/*.png`: 28 light and dark charts, overwritten by `render_charts.py` (`--out DIR` writes elsewhere). `check_charts.py` renders into a temporary directory and deletes it.
- `data/model-card-accuracy.csv` and `data/model-card-performance.csv`: overwritten by `build_model_card_data.py`, which caches the cards in `/tmp/npu-benchmarks-cards` (`--cache DIR`).
- The card checker writes no files. On Linux, matplotlib keeps its font cache in `~/.cache/matplotlib` unless `MPLCONFIGDIR` is set.

### Slow start (for humans)

The measurements are plain CSV files in `data/`, and the reports in `docs/` cite them. Nothing needs to be built, and no script here needs an NPU.

1. Clone the repository.
2. To redraw the charts, install `scripts/requirements-charts.txt` in a virtual environment and run `scripts/render_charts.py`. It rebuilds every PNG in `assets/charts/` from `data/*.csv`, and `scripts/check_charts.py` tells you whether the committed ones are current.
3. To audit the copied card numbers, run `python3 scripts/check_model_card_data.py`. It downloads each Hugging Face card a row cites and looks for the value on the cited line.

[methodology.md](docs/methodology.md) describes how the numbers were measured, and the table below links each platform's report and CSV.

## Platforms and data

x86 PCIe NPU host (DX-M1 and MLA100): AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic).

| Platform | Hardware | Dataset | Report | CSV |
| --- | --- | --- | --- | --- |
| Tenstorrent Blackhole | 4 x Blackhole p300c (128 GB GDDR6) | 691 LLM/VLM rows (1c/2c/4c, up to 422B) + 106 ASR/TTS/vision/VLA/classifier rows | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [llm](data/tenstorrent-blackhole-llm.csv), [tasks](data/tenstorrent-blackhole-tasks.csv) |
| DEEPX DX-M1 | DX-M1 (4 GB LPDDR5, PCIe 3.0 x4 8 GT/s, fw 2.7.6, `dxm1-open 3.2.2`) | 147 open-stack rows across 45 `-DEEPX` repos (`dxcc` + `dx-com` LLMs, VLMs, ASR, TTS, vision) + 16 openpilot rows | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | [open-runtime](data/deepx-dx-m1-open-runtime.csv), [deepx-dx-m1](data/deepx-dx-m1.csv) |
| Mobilint MLA100 (ARIES) | MLA100 (PCIe 4.0 x8 16 GT/s, 8 local + 2 global cores, 16 GiB LPDDR4X, fw `1.2.8`) | 113 open-stack rows across 30 `-Mobilint-ARIES` repos (`aries-open-runtime` + `mxcc`, incl. 43 openpilot rows) | [mobilint-mla100.md](docs/mobilint-mla100.md) | [mobilint-mla100](data/mobilint-mla100.csv) |
| Qualcomm (QCS6490 DragonWing) | Hexagon HTP v68 NPU + Kryo CPU | 160 rows across 100 `-QC` repos + Kryo CPU baselines | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490](data/qualcomm-qcs6490.csv) |
| Cross-hardware | NVIDIA H200, GB10, Apple Silicon, Arc B390, Snapdragon, Pi 5 | 211 LLM rows + speech tables | [cross-hardware.md](docs/cross-hardware.md), [npu-comparison.md](docs/npu-comparison.md) | [cross-hardware-llm](data/cross-hardware-llm.csv) |

## Model card numbers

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

[docs/stock-vs-ours.md](docs/stock-vs-ours.md) runs the same models on the same cards with the vendor's compiler, runtime and driver and then with ours. On DEEPX DX-M1 our runtime decodes LLMs 1.43x to 1.77x faster on the same DXNN files, and our compiler adds 1.08x to 1.15x on ResNet-50, MobileNetV2 and two LLMs; on five detectors our builds range from 0.88x to 1.10x. On QCS6490 DragonWing, Qualcomm AI Hub's Whisper-large-v3-turbo encoder is 1.15x faster than ours on the same board, while ours tracks FP32 more closely. Tenstorrent has no vendor-stack run yet; its rows compare TT-NN's ops with our kernels inside our runner.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/stock-vs-ours-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/stock-vs-ours-summary-light.png">
  <img alt="Ratio of our stack to the vendor stack on the same card, per model" src="assets/charts/stock-vs-ours-summary-light.png" width="100%">
</picture>

## Snapshot (batch 1, MTP off)

Full tables (power, TTFT, KL, vision, speech, openpilot, and GR00T MuJoCo simulation) live in `docs/`.

| Platform | Model | Config | Decode (tok/s) | Notes |
| --- | --- | --- | ---: | --- |
| Blackhole p300c (1c) | Llama-3.2-1B-Instruct | `bfp4-packed`, `--kernels` | 279.54 | `tg128 d0`, 65.6 W (0.205 J/tok) |
| Blackhole p300c (4c TP4) | Qwen3.6-35B-A3B | `bfp4-packed`, `--kernels` | 97.86 | `tg128 d0`, 167.2 W (1.712 J/tok) |
| Mobilint MLA100 | MiniCPM5-1B | W8A16 Global8, `mxcc` | 51.94 | `tg128`, 857 MiB DDR, Wiki KL 0.0029 |
| Mobilint MLA100 | Qwen3.5-0.8B | W8A16 Global8, `mxcc` | 52.31 | `tg128`, 735 MiB DDR, Wiki KL 0.0017 |
| DEEPX DX-M1 | Qwen2.5-0.5B-Instruct | INT8 DXNN v9, `dxcc` | 61.75 | TTFT 144.0 ms, Wiki KL 0.0160 |
| DEEPX DX-M1 | Gemma-4-E2B-it | INT8 DXNN v9, `dxcc` | 15.77 | TTFT 378.0 ms, ViT + Audio on NPU |
| QCS6490 DragonWing | MiniCPM5-1B | `W4A16`, HTP v68 | 22.04 | `tg32` (`pp128` 611.27), 176 MB RSS |
| QCS6490 DragonWing | Gemma-4-E2B-it | `W4A16` + INT8 PLE, HTP v68 | 7.52 | `tg32` (`pp128` 218.46), 488 MB RSS |

## Related repositories

- Tenstorrent: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), [tt-strata](https://github.com/XylolabsInc/tt-strata), [oTensix](https://github.com/XylolabsInc/oTensix), [tensix-video](https://github.com/XylolabsInc/tensix-video)
- DEEPX: [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot), [HF DEEPX](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5)
- Mobilint: [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite), [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler)
- Qualcomm: [HF QC NPU](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87)

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
