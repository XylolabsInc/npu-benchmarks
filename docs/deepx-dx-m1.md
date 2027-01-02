<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DEEPX DX-M1

Measurements on DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s, firmware 2.7.6 or 2.8.1, `dxm1-open` `3.0.0` to `3.2.3`, 3 NPU cores, 3.92 GiB usable LPDDR5) use our open compiler ([xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler)), open runtime ([xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime)), and open Linux driver ([dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)). Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Every compiled DXNN v9 graph executes in one NPU partition (`NPU 1 / CPU 0`).

[DEEPX NPU HF collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5) · [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime) · [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) · [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler) · [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot) · [Open-runtime CSV](../data/deepx-dx-m1-open-runtime.csv) · [openpilot catalog CSV](../data/deepx-dx-m1.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/dx-m1-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/dx-m1-runtime-comparison-light.png">
  <img alt="Open and vendor stacks on DX-M1, including Gemma 4 decode and first-token comparisons" src="../assets/charts/dx-m1-runtime-comparison-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/edge-npu-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/edge-npu-summary-light.png">
  <img alt="Edge NPU benchmarks for DEEPX DX-M1 and QCS6490 DragonWing" src="../assets/charts/edge-npu-summary-light.png" width="100%">
</picture>

Across 19 published packs, 12 have lower TPOT, 6 have lower TTFT, and 4 have both against DEEPX v0.4.3 alpha. [Comparison CSV](../data/stock-vs-ours.csv).

The open-runtime CSV labels language timings in `build_status`. Rows marked `published pack` cite the pack's benchmark card at a fixed revision in `build_source`. The comparison uses the published-pack rows.

## Text models

128 tokens in, 128 greedy tokens out, batch 1, NPU at 70 °C or below at the start of a run. The token embedding, normalization, RoPE, attention, KV cache and sampling run on the host CPU, and the speeds include that work; the projections and the LM head run on the NPU, except a few channels with very large values that some packs compute on the host. TTFT is the time to the first token; packs without prompt graphs read the prompt token by token and need about 10 s or more. A dash means that the card gives no value. KL is against PyTorch FP32, answers are correct items of 33. The last column is DEEPX's own published figure for its v0.4.3 alpha software, on another PC.

| Model | Build | NPU memory | Decode (tokens/s) | TPOT (ms) | TTFT (ms) | WikiText-2 KL | Chat KL | Answers | DEEPX v0.4.3 (tokens/s / TTFT ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | published pack | 0.57 GiB | 42.16 | 23.72 | 175.40 | 0.0117 | 0.0259 | - | 44.20 / 260.0 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | published pack | 1.12 GiB | 41.41 | 24.15 | 220.5 | 0.00902 | 0.02043 | 22/33 | 37.80 / 259.0 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) (`w6/`) | published pack | 0.89 GiB | 34.05 | 29.37 | 482.3 | 0.00809 | 0.04243 | 21/33 | 30.80 / 249.0 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) (main build) | published pack | 1.29 GiB | 27.97 | 35.75 | 269.1 | 0.00213 | 0.01488 | 23/33 | 30.80 / 249.0 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX/blob/553a6be3c1be8fde6127575f02b15aa552280903/BENCHMARKS.md#L13) | published pack | 1.11 GiB | 27.77 | 36.00 | 290.7 | 0.01501 | 0.05048 | 23/33 | 33.20 / 188.0 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX/blob/41d351b9a9d6d60d3d56a59b55d0567623a066ff/BENCHMARKS.md#L13) | published pack | 1.11 GiB | 27.65 | 36.16 | 288.1 | 0.02003 | 0.02484 | 22/33 | 33.20 / 187.0 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | published pack | 2.41 GiB | 24.92 | 40.13 | 267.7 | 0.047 | 0.036 | - | 22.20 / 286.0 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) (main build) | published pack | 2.55 GiB | 23.77 | 42.07 | 415.2 | 0.0444 | 0.0333 | 30/33 | 21.30 / 373.0 |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) | published pack | 2.269 GiB | 19.12 | 52.30 | 840.7 | 0.005708 | 0.004941 | 28/33 | - |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | published pack | 3.10 GiB | 17.88 | 55.94 | 537.0 | 0.00819 | 0.01364 | 25/33 | 16.30 / 527.0 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX/blob/efebcba29f718e73ea51eccafbb9438bbb67e903/BENCHMARKS.md#L13) | published pack | 2.77 GiB | 13.23 | 75.57 | 584.7 | 0.00902 | 0.00677 | 22/33 | 15.00 / 380.0 |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-3B-Instruct-DEEPX) | published pack | 2.90 GiB | 11.49 | 87.01 | 10,089.7 | 0.00167 | 0.01110 | 27/33 | - |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX/blob/c82723352f33d8b80e7357c99d07e77afb273bcc/BENCHMARKS.md#L13) | published pack | 3.24 GiB | 11.40 | 87.74 | 699.5 | 0.00132 | 0.00230 | 26/33 | 12.60 / 590.0 |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX) | published pack | 2.98 GiB | 11.23 | 89.1 | 9,760 | 0.0011 | 0.0036 | 27/33 | - |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) (`t6/`) | published pack | 2.91 GiB | 11.12 | 89.90 | 1,583.8 | 0.02956 | 0.02037 | 29/33 | 11.30 / 803 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) (main build) | published pack | 3.76 GiB | 7.94 | 125.90 | 1,434.4 | 0.00959 | 0.01233 | 29/33 | 11.30 / 803 |
| [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-Coder-3B-Instruct-DEEPX) | published pack | 2.90 GiB | 11.10 | 90.1 | - | 0.0248 | 0.0124 | 27/33 | - |
| [Nemotron-3-Nano-4B](https://huggingface.co/Xylolabs/Nemotron-3-Nano-4B-DEEPX) (`t6/`) | published pack | 2.53 GiB | 10.53 | 95.0 | 2,225 | 0.00894 | 0.00822 | 29/33 | - |
| [Phi-4-mini-instruct](https://huggingface.co/Xylolabs/Phi-4-mini-instruct-DEEPX) | published pack | 3.22 GiB | 10.12 | 98.9 | - | 0.0064 | 0.0056 | 24/33 | - |
| [Qwen3-4B-Thinking-2507](https://huggingface.co/Xylolabs/Qwen3-4B-Thinking-2507-DEEPX) | published pack | 3.35 GiB | 9.77 | 102.3 | - | 0.0382 | 0.0485 | - | - |
| [Phi-4-mini-reasoning](https://huggingface.co/Xylolabs/Phi-4-mini-reasoning-DEEPX) | published pack | 3.60 GiB | 9.76 | 102.42 | 11,088.3 | 0.05128 | 0.10610 | - | - |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Xylolabs/Qwen3-4B-Instruct-2507-DEEPX) | published pack | 3.35 GiB | 9.34 | 107.1 | - | 0.0247 | - | 31/33 | - |
| [Nemotron-3-Nano-4B](https://huggingface.co/Xylolabs/Nemotron-3-Nano-4B-DEEPX) (main build) | published pack | 3.36 GiB | 9.16 | 109.2 | 2,274 | 0.00295 | 0.00214 | 29/33 | - |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) | published pack | 3.421 GiB | 4.28 | 233.487 | 27,281.1 | 0.01291 | 0.00674 | 31/33 | - |

The runs differ in firmware, runtime version and number of runs; each card names its own. The `Qwen3-0.6B` row is the recalibrated pack of 1 January 2027; its KL is from the dxcc simulator, with 84 chats for the chat column. The rows of LFM2.5, MiniCPM5, Llama-3.2-3B and the main builds of Llama-3.2-1B and Qwen3-1.7B are from 28 December 2026 with `dx-open-runtime` v0.7.4, which runs two prompt graphs at a time. The KL of `MiniCPM5-1B` and `MiniCPM5-2B` is for tokens read one at a time; through the prompt graphs it is 0.00598 and 0.00445 on WikiText-2, 0.01456 and 0.01005 on chat. The main build of `Qwen3-4B` doesn't fit the card with its prompt graphs, so the runtime swaps the graphs after the first token (3.2 s).

## Vision-language models, text decoder

Speeds and TTFT in this section include work on the host CPU: token embedding, normalization, attention, KV cache and sampling.

The table measures text-only runs. For `Qwen3.5-0.8B`, TTFT is from `dx-open-runtime` v0.7.0 and decode speed is from v0.5.0. LFM3-VL-2B, Qwen3-VL-2B-Instruct and Qwen3.5-2B use the 27 December v0.7.2 retests ([data](../data/deepx-dx-m1-open-runtime.csv#L127-L129)).

| Model | Build | NPU memory | Decode (tokens/s) | TPOT (ms) | TTFT (ms) | WikiText-2 KL | Chat KL | Answers | DEEPX v0.4.3 (tokens/s / TTFT ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [PaddleOCR-VL-1.8](https://huggingface.co/Xylolabs/PaddleOCR-VL-1.8-DEEPX) | published pack | 0.34 GiB | 78.95 | 12.67 | 1,167 | 0.00856 | - | - | - |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | published pack | 1.42 GiB | 45.48 | 21.99 | 243.4 | 0.0201 | 0.0174 | 20/33 | 39.80 / 372.0 |
| [LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) | published pack | 2.62 GiB | 23.34 | 42.84 | 293.99 | 0.0323 | 0.0090 | 27/33 | 22.20 / 286.0 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) | published pack | 2.43 GiB | 22.42 | 44.61 | 615.33 | 0.0332 | 0.0325 | 30/33 | 21.90 / 349.0 |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) | published pack | 2.73 GiB | 21.15 | 47.29 | 743.52 | 0.0102 | 0.0077 | 21/33 | 20.20 / 462.0 |
| [granite-docling-v2-2b](https://huggingface.co/Xylolabs/granite-docling-v2-2b-DEEPX) | published pack | 1.62 GiB | 20.96 | 47.70 | 5,058 | 0.01234 | - | - | - |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) | published pack | 2.69 GiB | 14.40 | 69.46 | 424.7 | 0.03384 (sim) | 0.02126 (sim) | - | 15.40 / 747.0 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) | published pack | 2.78 GiB | 11.45 | 87.31 | 1,635.7 | 0.02729 | 0.05189 | 29/33 | 11.40 / 751 |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) | published pack | 2.98 GiB | 10.85 | 92.19 | 1,582.9 | 0.00998 | - | 29/33 | 10.60 / 1,113 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) | published pack | 3.34 GiB | 9.67 | 103.39 | 915.1 | 0.01729 | - | 31/33 | 9.40 / 1,093 |

Qwen3.5-4B's decode figure uses 32 output tokens. Its first-token time uses the 16-row prompt graphs. Gemma 4 E4B uses the three-core graphs of 27 December, medians of four runs with a test build of v0.7.3; one run with the release gave 917.9 ms and 102.99 ms per token. The graphs before that took 1,026.8 ms and 107.5 to 108.2 ms.

Gemma 4 E2B's fused two-plane pack ran at 69.46 ms per token and 424.7 ms TTFT on 26 December with `--prefill`. The split pack took 78.40 ms per token and 428.6 ms TTFT. Each result is the median of two timed runs per pack. On 27 December, two runs with v0.7.2 gave 69.68 ms per token and 425.5 ms TTFT. Both dates used 128 prompt tokens and 128 greedy output tokens, `dxm1-open` 3.2.3 and firmware 2.8.1.



## Vision and audio encoders

Wall times of the vision-language image encoders include work on the host CPU, such as norms, RoPE and attention.

Time for one picture or clip, median of the runs on each card; cosine of the output against PyTorch FP32.

| Model | Input | Graphs | NPU (ms) | Wall (ms) | Cosine |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | image, 448x448 | 51 | 57.1 | 435 to 452 | 0.9737 to 0.9925 |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) | image, 448x448 | 99 | 189.9 | 1,265 to 1,273 | 0.9623 to 0.9698 |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) | image, 448x448 | 99 | 189.9 | 1,269 to 1,275 | 0.9859 to 0.9877 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) | image, 448x448 | 105 | 202.3 | 1,316 to 1,323 | 0.9670 to 0.9844 |
| [Qwen3-VL-2B-Vision](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Vision-DEEPX) | image, 448x448 | 105 | 205 | 2,242 | 0.9939 |
| [LFM3-VL-2B-Vision](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DEEPX) | image, 384x384 | 59 | 186.7 | 879 | 0.9966 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) | image, 448x448 (`vision-shared/`) | 66 | 185 | 1,590 | 0.997 to 0.998 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) | audio, 53 and 185 tokens | 123 | 41.7 / 125.0 | 164 / 474 | 0.9919 / 0.9773 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) | image, 448x448 (`vision-shared/`) | 66 | 184 | 1,583 | 0.998 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) | audio, 53 and 185 tokens | 123 | 41.8 / 125.5 | 210 / 716 | 0.9913 / 0.9760 |

## Qwen3-VL 2B with image input

One run per image on an M.2 DX-M1 with firmware 2.8.1 and DXRT driver 2.7.0.
Vision time excludes model load and feature readback. Prompt time excludes
vision and model load, and counts the image embeddings as prompt tokens.
The reported decode rate measures greedy feedback after the prompt.

| Image | Vision wall (ms) | Prompt tokens | Prompt (tokens/s) | Decode steps | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 448×448 | 1,858.257 | 210 | 5.467 | 8 | 5.102 |
| 640×480 | 3,372.518 | 314 | 5.014 | 6 | 4.714 |

Both frames' features matched the simulator byte for byte. No board power
reading was available. [Phase measurements](../data/deepx-dx-m1-qwen3-vl.csv).

## Rerankers and embeddings

| Model | NPU memory | Speed | Agreement with FP32 |
| --- | ---: | --- | --- |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Xylolabs/Qwen3-Reranker-0.6B-DEEPX) | 0.56 GiB | first token 1,991.1 ms, then 21.42 ms per token | 16/16 decisions |
| [Qwen3-Reranker-4B](https://huggingface.co/Xylolabs/Qwen3-Reranker-4B-DEEPX) | 3.38 GiB | 1.56 s per pair; first token 1,755.1 ms, then 103.50 ms per token | 16/16 decisions |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-DEEPX) | 0.415 GiB | 299.5 tokens/s | mean cosine 0.996603 |

## Speech recognition

One LibriSpeech clip of 11.065 s, median of 10 runs; word error rate (WER) on 76 to 500 LibriSpeech test-clean clips. DEEPX's column is its published v0.4.3 alpha figure.

| Model | Driver | Pack / Calls per step | Transcribe (s) | Real-time factor | DEEPX v0.4.3 (s) | Speedup | Corpus WER (DX-M1 / 4-bit or FP32 ref) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `openai/whisper-tiny` | `3.2.2` | Fusion v2 `pack_v4bcsq` (`14.4`) | 0.1850 | 0.0167 | 0.21 | 1.135x | `8.90%` / `11.40%` `q4_0` (500 clips, `-2.50 pp`) |
| `openai/whisper-tiny.en` | `3.2.2` | Fusion v2 `pack_v4bcsq` (`14.2`) | 0.1794 | 0.0162 | 0.21 | 1.171x | `7.12%` / `8.51%` `q4_0` (500 clips, `-1.39 pp`) |
| `openai/whisper-base` | `3.2.2` | Fusion v2 `pack_v3bc2so` (`26.4`) | 0.3427 | 0.0310 | 0.40 | 1.167x | `6.21%` / `6.53%` `q4_k` (500 clips, `-0.32 pp`) |
| `openai/whisper-base.en` | `3.2.2` | Fusion v2 `pack_v4bcso` (`26.1`) | 0.3340 | 0.0302 | 0.38 | 1.138x | `5.43%` / `5.55%` `q4_k` (500 clips, `-0.12 pp`) |
| `openai/whisper-small` | `3.2.2` | Fusion v2 `pack_v3bcso` (`50.8`) | 0.9902 | 0.0895 | 1.10 | 1.111x | `4.44%` / `4.38%` `q4_k` (500 clips, `+0.06 pp`) |
| `openai/whisper-small.en` | `3.2.2` | Fusion v2 `pack_v3bcso` (`51.3`) | 0.9484 | 0.0857 | 1.08 | 1.139x | `3.87%` / `3.78%` `q4_k` (500 clips, `+0.09 pp`) |
| [openai/whisper-medium](https://huggingface.co/Xylolabs/whisper-medium-DEEPX) | `3.2.2` | Fusion v2 `pack_v3bcqo` (`122.7`) | 2.6870 | 0.2428 | 2.98 | 1.109x | `3.56%` / `3.78%` `q4_k` (500 clips, `-0.22 pp`; FP32 `3.53%`) |
| [openai/whisper-medium.en](https://huggingface.co/Xylolabs/whisper-medium.en-DEEPX) | `3.2.2` | Fusion v2 `pack_v3bcqso` (`101.6`) | 2.6010 | 0.2351 | 2.84 | 1.092x | `3.83%` / `3.77%` `q4_k` (500 clips, `+0.06 pp`; FP32 `3.96%`) |
| [openai/whisper-large-v3](https://huggingface.co/Xylolabs/whisper-large-v3-DEEPX) | `3.2.2` | `pack_v3bcqs` (237g, `1,831 MiB`) | 4.504 | 0.4070 | 5.24 | 1.163x | `2.84%` / `2.88%` `q4_k` (100 clips; FP32 `3.06%`) |
| [openai/whisper-large-v3-turbo](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-DEEPX) | `3.2.2` | `pack_v4bcs` (94g, `1,062 MiB`) | 2.922 | 0.2641 | 3.06 | 1.047x | `3.16%` / `3.52%` `q4_k` (100 clips) |
| [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/Xylolabs/SenseVoiceSmall-DEEPX) | `3.2.2` | `pack_v2` (211g, `273 MiB`) | 0.159 | 0.0144 | 0.17 | 1.069x | `5.30%` / `6.00%` `Q4_K_M` (76 clips; FP32 `5.39%`) |
| [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-DEEPX) | `3.0.0` | 319g (`1,184 MiB`) | 1.892 | 0.1710 | - | - | `36/36` exact tokens (`0.00%` WER vs FP32 & ref; `35.47` decode tokens/s) |

## Text-to-speech

Real-time factors include work on the host CPU: embeddings, attention, RoPE, KV cache and the waveform decoder.

A real-time factor below 1 means processing takes less time than the clip duration.

| Model | NPU memory | Real-time factor | Talker KL |
| --- | ---: | ---: | ---: |
| [Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Xylolabs/Qwen3-TTS-12Hz-0.6B-CustomVoice-DEEPX) | 0.53 GiB | 0.7923 | 0.00520 |
| [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Xylolabs/Qwen3-TTS-12Hz-1.7B-CustomVoice-DEEPX) | 1.43 GiB | 1.152 | 0.03489 |

## Image classification and detection

Three NPU cores, 5 s runs, compared with DEEPX's published figure and with DX-RT 3.5.1 on the same PC. Accuracy: 5,000 ImageNet images (top-1) or the first 500 COCO val2017 images (mAP).

| Model | Stack | Ours FPS | DEEPX public FPS | DEEPX same-host FPS | Accuracy (Ours / DEEPX Q-Pro or Q-Lite / FP32) |
| --- | --- | ---: | ---: | ---: | --- |
| `YOLOv8n` | `dx-open-runtime` (Q-Lite) | 506.02 | 447 | 458.14 | mAP `39.92` / `40.01` Q-Lite / `39.87` |
| `YOLOv8s` | `dx-open-runtime` (Q-Lite) | 365.06 | 380 | 364.15 | mAP `48.33` / `48.46` Q-Pro / `48.59` |
| `YOLO11n` | `dx-open-runtime` (Q-Lite) | 432.86 | 439 | 420.90 | mAP `41.90` / `41.97` Q-Lite / `42.34` |
| `ResNet-50` | `dxcc cnn` (no DX-COM, GPTQ+BC) | 1,159.9-1,163.4 | 1,096 | 1,048.3-1,077.0 | top-1 `81.14` / `81.12` Q-Pro / `81.26` (`28.85` vs `61.3 MB`/frame) |
| `MobileNetV2` | `dxcc cnn` (no DX-COM, GPTQ+BC) | 4,001.4-4,002.1 | 3,604 | 3,479.4-3,488.5 | top-1 `73.28` / `73.04` Q-Pro / `73.14` (`4.93` vs `30.1 MB`/frame) |

Single-stream comparisons with DX-RT on the same files are in [stock-vs-ours.md](stock-vs-ours.md).

## Driving and robotics

SmolVLA times include image patch layout, norms, attention, KV cache and flow matching on the host CPU. openpilot speeds are the model graph alone; camera warp and output decoding run on the host and are not in the number.

| Model | Graph | NPU (ms) | Speed | Agreement with the original model |
| --- | --- | ---: | --- | --- |
| [openpilot Springbock](https://huggingface.co/Xylolabs/openpilot-DEEPX) (driving) | INT8, two-part | 7.662 | 105.54 FPS, one stream | cosine 0.999410 |
| [openpilot v0.11.2](https://huggingface.co/Xylolabs/openpilot-DEEPX) (driving) | INT8, two-part | 5.685 | 134.07 FPS, one stream | cosine 0.996608 |
| [openpilot Super Leicht 2](https://huggingface.co/Xylolabs/openpilot-DEEPX) (driver monitoring) | EMA-300 | 1.314 | 98.46 FPS, one stream | cosine 0.991424 |
| [SmolVLA-base](https://huggingface.co/Xylolabs/SmolVLA-base-DEEPX) | two-plane (default) | 291 | 1,195 ms per 50 actions | first 15 actions pass in 64/64 cases |
| [SmolVLA-base](https://huggingface.co/Xylolabs/SmolVLA-base-DEEPX) | fast | 164 | 999 ms per 50 actions | first 15 actions pass in 51/64 cases |

The speed output of the openpilot driving builds is unreliable: in simulation it is off by up to 7.2 m/s for Springbock and up to 8.4 m/s for v0.11.2, although the cosines are high. The [card](https://huggingface.co/Xylolabs/openpilot-DEEPX) describes this and lists every other openpilot release.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
