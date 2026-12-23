# DEEPX DX-M1

Measurements on DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s, fw 2.7.6, `dxm1-open` `3.0.0` to `3.2.2`, 3 NPU cores, 3.92 GiB usable LPDDR5) use our open compiler ([dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler)), open runtime ([dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime)), and open Linux driver ([dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)). Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Every compiled DXNN v9 graph executes in one NPU partition (`NPU 1 / CPU 0`).

[DEEPX NPU HF collection (43 repos)](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5) · [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) · [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) · [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) · [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot) · [Open-runtime CSV](../data/deepx-dx-m1-open-runtime.csv) · [openpilot catalog CSV](../data/deepx-dx-m1.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/dx-m1-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/dx-m1-runtime-comparison-light.png">
  <img alt="DEEPX DX-M1 open runtime vs vendor DX-RT comparison" src="../assets/charts/dx-m1-runtime-comparison-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/edge-npu-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/edge-npu-summary-light.png">
  <img alt="Edge NPU benchmarks for DEEPX DX-M1 and QCS6490 DragonWing" src="../assets/charts/edge-npu-summary-light.png" width="100%">
</picture>

## Open compiler (`dxcc`) INT8 LLM and VLM scoreboard (17 models, `dxm1-open 3.2.2`)

Open-source `dxcc` fused INT8 graphs (native FP32 K-split, SRAM residual+RMSNorm fusion, `S = 16` to `128` fused FFN prefill, `conv-mega`, `lfm-chain` multi-layer super-graphs, `gemma4-mega`, and `mega`) running on `dx-open-runtime` (`FAST_CAPS_V2` 4 MiB coherent window, `SpinKvPool`, and `zoo_llm_mega`, `dxm1-open 3.2.2`) outperform the published DEEPX v0.4.3 alpha reference on both TTFT and decode throughput across all 17 INT8 models (128-in / 128-out greedy, median of 10 cool-board trials starting at `<= 70 C` and 1,000 MHz). This holds for the builds in the table below, not for the packs in the Hugging Face repos: of the seven packs [compared with the same figures](#published-packs-on-firmware-281-9-models-2026-12-23-and-2026-12-24), only `LFM3-1.7B` has an earlier first token, and two are slower per token. `Qwen3-4B` INT8 (`3.76 GiB` bank-swapped in the baseline table below) exceeds the 3.50 GiB single-bank device limit where DEEPX ran 6-bit weights. Where a linked Hugging Face repo ships a newer W6 packed graph set (faster than INT8, e.g. `Qwen3.5-0.8B` `45.0` tok/s, `MiniCPM5-1B` `44.2` tok/s, `LFM3-1.7B` `24.92` tok/s, `Qwen3-1.7B` `23.9` tok/s, `LFM3-VL-2B` `23.55` tok/s, `Qwen3-VL-2B` `22.3` tok/s, `Qwen3.5-2B` `21.3` tok/s, `MiniCPM5-2B` `18.0` tok/s on `dxm1-open 3.2.2`) or the earlier unfused baseline graph set (`Qwen3-0.6B` `42.28` tok/s on `3.2.2`, `Gemma-4-E2B` `12.02` on `3.1.0`, `LFM2.5-1.2B-I/T` `27.91`/`26.18` on `3.2.2`), each Hugging Face card reports its shipped pack and driver version (also in `data/deepx-dx-m1-open-runtime.csv`). `Llama-3.2-1B`, `Llama-3.2-3B` and `LFM2.5-2.6B` have had new packs since 2026-12-23; their figures are in [the next table](#rotated-w8-and-w6-packs-3-models-2026-12-23), and their rows here and in the baseline table are earlier builds.

| Model | Type | Decode (tokens/s) | TPOT (ms) | TTFT (ms) | NPU FW (ms) | DEEPX v0.4.3 TPS / TTFT (ms) | WikiText-2 KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | LLM | 61.75 | 16.194 | 144.0 | 19.525 | 58.30 / 148.0 | 0.0160 |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) (fused `dxcc mega`, not the published pack) | LLM | 46.43 | 21.538 | 171.2 | 24.980 | 44.20 / 260.0 | 0.0230 |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | VLM | 43.62 | 22.925 | 220.4 | 29.162 | 39.80 / 372.0 | 0.0201 |
| [openbmb/MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX), other build | LLM | 38.48 | 25.988 | 227.4 | 31.471 | 37.80 / 259.0 | 0.0160 |
| [LiquidAI/LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX) | LLM | 33.28 | 30.045 | 175.9 | 32.153 | 33.20 / 187.0 | 0.0379 |
| [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX), other build | LLM | 33.25 | 30.075 | 174.6 | 32.195 | 33.20 / 188.0 | 0.0435 |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX), earlier build | LLM | 31.07 | 32.190 | 173.8 | 42.408 | 30.80 / 249.0 | 0.0158 |
| `Qwen/Qwen2.5-1.5B-Instruct` | LLM | 24.25 | 41.243 | 271.8 | 49.299 | 24.10 / 322.0 | 0.0328 |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX), other build | LLM | 22.27 | 44.913 | 267.6 | 49.236 | 22.20 / 286.0 | 0.0315 |
| [LiquidAI/LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX), other build | VLM | 22.22 | 45.000 | 262.7 | 49.236 | 22.20 / 286.0 | 0.0315 |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) | LLM | 22.10 | 45.251 | 290.1 | 56.583 | 21.30 / 373.0 | 0.0544 |
| [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) | VLM | 21.94 | 45.579 | 325.2 | 56.582 | 21.90 / 349.0 | 0.0332 |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX), other build | VLM | 20.32 | 49.210 | 370.5 | 65.621 | 20.20 / 462.0 | 0.0102 |
| [openbmb/MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX), other build | LLM | 16.61 | 60.187 | 410.3 | 68.142 | 16.30 / 527.0 | 0.0339 |
| [google/gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) | VLM | 15.77 | 63.406 | 378.0 | 74.505 | 15.40 / 747.0 | 0.0832 |
| [LiquidAI/LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX), earlier build | LLM | 15.01 | 66.608 | 374.8 | 71.419 | 15.00 / 380.0 | 0.1316 |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX), earlier build | LLM | 12.61 | 79.311 | 401.9 | 85.623 | 12.60 / 590.0 | 0.0440 |

### Rotated W8 and W6 packs (3 models, 2026-12-23)

Packs published on 2026-12-23, compiled with `dxcc` and run with `dx-open-runtime` v0.5.0 (`dx_open_llm --prefill --fast --fast-math --threads 6`) on `dxm1-open 3.2.2` and firmware 2.8.1: 128 tokens in, 128 greedy tokens out, runs started at 70 °C or below (median of 6, of 2 for the 3B). KL and top-1 cover 4,088 WikiText-2 rows and all chat rows against PyTorch FP32.

| Model | Weights | Graphs | NPU memory | Decode (tokens/s) | TPOT (ms) | TTFT (ms) | WikiText-2 KL (top-1) | Chat KL (top-1) | 33-item answers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) | W8 | 112 | 1.18 GiB | 28.20 | 35.47 | 519.9 | 0.00213 (`96.94%`) | 0.01488 (`94.01%`) | 23/33 (FP32 22) |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) | W6 (`w6/`) | 112 | 0.89 GiB | 34.05 | 29.37 | 482.3 | 0.00809 (`94.72%`) | 0.04243 (`93.39%`) | 21/33 (FP32 22) |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) | W8 | 184 | 3.03 GiB | 11.42 | 87.56 | 1,298.5 | 0.00132 (`98.63%`) | 0.00230 (`99.38%`) | 26/33 (FP32 24) |
| [LiquidAI/LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX) | W8 | 196 | 2.55 GiB | 13.30 | 75.20 | 1,201.6 | 0.00902 (`95.69%`) | 0.00677 (`96.10%`) | 22/33 (FP32 24) |

They decode faster and have a lower KL than the packs they replace, but take 23% to 32% longer to the first token. DEEPX's published v0.4.3 alpha figures are faster per token than all of them except the 1B W6 (32.4 ms on the 1B, 79.4 ms on the 3B, 66.7 ms on LFM2.5-2.6B), and faster to the first token throughout (249, 590 and 380 ms).

### Published packs on firmware 2.8.1 (9 models, 2026-12-23 and 2026-12-24)

Speeds of the packs in the Hugging Face repos, run with `dx-open-runtime` v0.5.0 on `dxm1-open 3.2.2`: 128 tokens in, 128 greedy tokens out, mean of the runs that started at 70 °C or below (median for `Qwen3-Reranker-4B`). Other builds and earlier series of these models are in the tables above and below.

| Model | Graphs | Decode (tokens/s) | TPOT (ms) | TTFT (ms) | Runs | DEEPX v0.4.3 TPOT / TTFT (ms) | WikiText-2 KL (top-1) | Chat KL (top-1) | Answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) | 200 | 21.27 | 47.01 | 1,328.8 | 2 | 49.5 / 462 | 0.0102 (`94.8%`) | 0.0077 (`96.8%`) | 21/33 (BF16 21) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | 243 | 42.28 | 23.65 | 300.6 | 6 | 22.60 / 260 | 0.01499 (`93.32%`) | 0.03602 (`92.95%`) | 22/33 (BF16 21) |
| [openbmb/MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | 184 | 44.20 | 22.62 | 361.9 | 6 | 26.5 / 259 | 0.0761 (`82.6%`) | 0.0747 (`90.9%`) | 20/33 (BF16 21) |
| [openbmb/MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | 311 | 17.97 | 55.65 | 894.1 | 2 | 61.2 / 527 | 0.0146 (`93.6%`) | 0.0098 (`96.8%`) | 25/33 (BF16 25) |
| [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Xylolabs/Qwen3-Reranker-0.6B-DEEPX) | 48 | 46.69 | 21.42 | 1,991.1 | 4 | - | - | - | 16/16 rerank pairs |
| [Qwen/Qwen3-Reranker-4B](https://huggingface.co/Xylolabs/Qwen3-Reranker-4B-DEEPX) | 235 | 9.66 | 103.50 | 1,755.1 | 4 | - | - | - | 16/16 rerank pairs |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | 221 | 24.92 | 40.13 | 267.7 | 4 | 45.1 / 286 | 0.047 (`88.2%`) | 0.036 (`92.7%`) | - |
| [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX) | 136 | 27.91 | 35.83 | 418.7 | 4 | 30.10 / 188 | 0.01501 (`93.22%`) | 0.05048 (`95.44%`) | 23/33 (BF16 23) |
| [LiquidAI/LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) | 210 | 23.55 | 42.46 | 294.6 | 4 | 45.1 / 286 | 0.0323 (`91.9%`) | 0.0090 (`98.1%`) | 27/33 (BF16 26) |

Against DEEPX's published v0.4.3 alpha figures, `Qwen3-0.6B` and `LFM2.5-1.2B-Instruct` need more time per token and the other five less. The first token comes earlier only on `LFM3-1.7B`. Both published MiniCPM packs decode faster than the previous INT8 releases but have a higher KL on the same WikiText-2 rows: 0.0761 against 0.0194 for `MiniCPM5-1B`, 0.0146 against 0.0045 for `MiniCPM5-2B`. `Qwen3-Reranker-0.6B` reads its prompt token by token. `Qwen3-Reranker-4B` now has prompt graphs: a pair takes 1.56 s instead of 9.37 s with the previous release, while decoding is slightly slower (103.5 against 102.4 ms per token) and the mean difference of P(yes) to FP32 is larger (0.0011 against 0.0007). The KL columns cover all 4,088 WikiText-2 rows for `Qwen3-0.6B`, `LFM3-1.7B` and `LFM2.5-1.2B-Instruct`, and only the rows after a prefilled prompt for the others.

### Single-bank 6-bit 4B decoders (`dxcc` W6, 4 models, `dxm1-open 3.2.2`)

Four 4B models that exceed the 3.50 GiB single-bank limit at INT8 (`3.75-4.35 GiB`) run resident in a single LPDDR5 bank with 6-bit / mixed 6+4-bit GPTQ weights compiled by `dxcc` (`dx-open-compiler` before v0.1.0 with `--compact-ops` / `--compact-prefetch`; `dx-open-runtime` before v0.1.0, except `gemma-4-E4B-it` and 3-core sharded `Qwen3-VL-4B-Instruct` before v0.1.2, the latter with `--fast --spin-us 2000 --fast-math --threads 4`; 128-in / 128-out greedy, median of 5 cool-board runs starting at `<= 70 C` and 1,000 MHz). All four 4B decoders (`Qwen3-4B`, `Qwen3.5-4B`, `Qwen3-VL-4B-Instruct`, and `gemma-4-E4B-it`) beat the published DEEPX v0.4.3 alpha decode throughput, completing a 21/21 sweep across the 17 INT8 + 4 single-bank 4B scoreboard. WikiText-2 KL and top-1/top-5 are measured on live DX-M1 logits against PyTorch FP32 over 6 windows (`512 + 32` continuation tokens; `gemma-4-E4B-it` uses `<bos>` and final softcap 30.0).

| Model | Type | Graphs | Resident DRAM | Decode (tokens/s) | TPOT (ms) | DEEPX v0.4.3 TPS / TPOT (ms) | WikiText-2 KL (top-1 / top-5) | 33-item AC (vs FP32) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen3-4B` (W6 MEGA v3, INT8 KV) | LLM | 56 | 2.83 GiB | 11.67 | 85.67 | 11.30 / 88.6 | 0.0153 (`95.3%` / `100.0%`) | 30/33 (FP32 29, 0 lost; `7/7` thinking) |
| `Qwen/Qwen3-4B` (W6 MEGA v3, FP32 KV) | LLM | 56 | 2.83 GiB | 11.33 | 88.26 | 11.30 / 88.6 | 0.0126 (`95.8%` / `100.0%`) | 31/33 (FP32 29, 0 lost; `7/7` thinking) |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) (compact FFN) | VLM | 128 | 2.96 GiB | 10.84 | 92.29 | 10.60 / 94.1 | 0.0100 (`96.4%` / `99.5%`) | 29/33 (FP32 29, 0 lost) |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) (3-core sharded W6/W4; earlier series, firmware 2.7.6) | VLM | 342 | 2.69 GiB | **11.67** | **85.70** | 11.40 / 87.7 | 0.0273 (`94.1%`) | 29/33 (BF16 30) |
| [google/gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) (compact FFN) | VLM | 243 | 3.27 GiB | **9.42** | **106.10** | 9.40 / 106.7 | 0.0173 (`93.8%` / `100.0%`) | 31/33 (FP32 31) |

### 4B packs with prompt graphs (2 models, 2026-12-24)

Two published packs now include prompt graphs that read 16 tokens per call and share the weights of the decode graphs. Both ran with `dx-open-runtime` v0.6.0 (`dx_open_llm --prefill --fast --spin-us 2000 --fast-math --threads 4`) on `dxm1-open 3.2.2` and firmware 2.8.1: 128 tokens in, 128 greedy tokens out, median of 4 runs started at 70 °C or below.

| Model | Graphs | NPU memory | Decode (tokens/s) | TPOT (ms) | TTFT (ms) | TTFT, token by token (ms) | WikiText-2 KL (top-1) | 33-item answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) | 666 | 2.78 GiB | 11.45 | 87.31 | 1,635.7 | 10,160.9 | 0.02729 (`94.08%`) | 29/33 (BF16 30) |
| [Qwen/Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) (`t6/`) | 666 | 2.91 GiB | 11.12 | 89.90 | 1,583.8 | 10,494.0 | 0.02956 (`92.98%`) | 29/33 (BF16 29) |

DEEPX's published v0.4.3 alpha figures for Qwen3-4B, 88.6 ms per token and 803 ms to the first token, are lower than those of `t6/`. For Qwen3-VL-4B it gives 87.7 ms per token.

## End-to-end multimodal execution on DX-M1 silicon (10 encoders, 8 models)

COCO validation images (`coco_0139`, `coco_39769`) and LibriSpeech clips (`aud_01125`, `aud_00985`) are encoded live on DX-M1 with symmetric INT8 calibration (`[-128/127, +1.0]`, zero-point offset ~0.0), fed directly into the live DX-M1 decoder (greedy decoding, 3D MRoPE, Qwen3-VL DeepStack 4-tensor injection, and Gemma-4 unscaled multimodal embeddings with `PAD=0` PLE), and compared against Hugging Face FP32 (`transformers 5.27.1`).

### Live DX-M1 silicon encoders (10 of 10)

| Encoder | Modality | Graphs | Device DRAM | Sample | Wall (ms) | NPU FW (ms) | Cosine vs HF FP32 | Rel L2 |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `LFM3-VL-2B` ViT (`lfm3vl_vit`) | Image (`384x384`) | 59 | 184 MB | `coco_0139` / `coco_39769` | 648.5 / 664.3 | 180.2 | 0.997123 / 0.997897 | 0.0759 / 0.0653 |
| `Qwen3-VL-2B` ViT (`vit_pub`, DeepStack) | Image (`448x448`) | 105 | 411 MB | `coco_0139` | 1,446.2 | 204.5 | 0.998616 (`m 0.9974`, `ds 0.9990-0.9998`) | 0.0526 |
| `Qwen3.5-0.8B` ViT (`vit_pub`) | Image (`448x448`) | 51 | 103 MB | `coco_0139` / `coco_39769` | 529.4 / 576.9 | 57.0 | 0.992502 / 0.973714 | 0.1223 / 0.2280 |
| `Qwen3.5-2B` ViT (`vit_pub`) | Image (`448x448`) | 99 | 335 MB | `coco_0139` / `coco_39769` | 1,978.6 / 1,412.0 | 189.6 / 189.7 | 0.970357 / 0.966252 | 0.2426 / 0.2580 |
| `Gemma-4-E2B` Vision (`gemma4_vit`) | Image (`448x448`) | 114 | 159 MB | `coco_0139` / `coco_39769` | 5,589.6 / 4,426.6 | 251.3 | 0.996168 / 0.997645 | 0.0876 / 0.0686 |
| `Gemma-4-E2B` Audio (`gemma4_aud`, Conformer) | Audio (16 kHz) | 123 | 298 MB | `aud_01125` (53 tok) / `aud_00985` (185 tok) | 241.8 / 517.6 | 41.7 / 125.0 | 0.992023 / 0.977202 (~10x to 14x RT) | 0.1264 / 0.2137 |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) ViT (`vit_pub`) | Image (`448x448`) | 99 | 337 MB | `coco_0139` / `coco_39769` | 1,268.8 / 1,275.4 | 189.9 | 0.987719 / 0.985876 | 0.1673 / 0.2105 |
| [Qwen3-VL-4B](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) ViT (`vit_pub`, DeepStack) | Image (`448x448`) | 105 | 420 MB | `coco_0139` / `coco_39769` | 1,315.7 / 1,322.8 | 202.3 | 0.984381 (`ds 0.990-0.998`) / 0.966955 (`ds 0.975-0.998`) | 0.1752 / 0.2672 |
| [Gemma-4-E4B](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) Vision (`gemma4_vit`) | Image (`448x448`) | 114 | 160 MB | `coco_0139` / `coco_39769` | 3,820.0 / 4,923.4 | 251.3 | 0.997630 / 0.997347 | 0.0688 / 0.0728 |
| [Gemma-4-E4B](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) Audio (`gemma4_aud`, Conformer) | Audio (16 kHz) | 123 | 299 MB | `aud_01125` (53 tok) / `aud_00985` (185 tok) | 209.6 / 715.9 | 41.8 / 125.5 | 0.991346 / 0.976004 | 0.1317 / 0.2193 |

### Full end-to-end multimodal decode (8 of 8 models)

| Model | Modality & sample | Prompt tokens | Decode (tokens/s) | TPOT (ms) | Decoder TTFT (ms) | Parity vs HF FP32 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen3.5-0.8B` (DeltaNet + 3D MRoPE) | Image `coco_39769` / `coco_0139` | 217 | 44.18 / 44.16 | 22.63 / 22.65 | 421.7 / 424.7 | 3-token / 2-token exact prefix; accurate captions |
| `Qwen3-VL-2B` (DeepStack + 3D MRoPE) | Image `coco_0139` | 217 | 21.80 | 45.88 | 638.2 | Matches FP32 living-room objects and layout |
| `LFM3-VL-2B` | Image `coco_39769` / `coco_0139` | 168 | 21.45 / 21.45 | 46.62 / 46.63 | 6,798.6 / 6,772.5 (1-tok prefill) | `15/15` (100% exact) on `coco_39769`; 12-token exact prefix on `coco_0139` |
| `Qwen3.5-2B` (DeltaNet + 3D MRoPE) | Image `coco_39769` / `coco_0139` | 217 | 20.15 / 20.14 | 49.62 / 49.64 | 710.1 / 716.5 | 7-token exact prefix on `coco_39769`; accurate room caption |
| `Gemma-4-E2B` (Omni-Modal) | Image `coco_39769` / `coco_0139` | 274 | 15.39 / 15.19 | 64.98 / 65.84 | 800.9 / 841.1 | 13-token / 8-token exact prefix |
| `Gemma-4-E2B` (Omni-Modal) | Audio `aud_01125` / `aud_00985` | 70 / 202 | 15.79 / 15.50 | 63.32 / 64.52 | 253.5 / 595.0 | `8/8` (0.0% WER) and `25/25` (0.0% WER) exact match |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) (DeltaNet + 3D MRoPE) | Image `coco_39769` / `coco_0139` | 220 | 10.15 / 10.11 | 98.50 / 98.94 | 18,868.9 / 19,009.4 (1-tok prefill) | 12/23 exact prefix on `coco_39769`; accurate captions |
| [Qwen3-VL-4B](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) (DeepStack + 3D MRoPE, 3-core sharded) | Image `coco_39769` | 216 | 11.64 | 85.90 | 1-tok prefill | 9/21 exact prefix on `coco_39769` (caption matches FP32 except omitting "vibrant") |
| [Gemma-4-E4B](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) (Omni-Modal) | Image `coco_39769` / `coco_0139` | 277 | 8.65 / 8.56 | 115.54 / 116.83 | 28,346.6 / 28,524.4 (1-tok prefill) | `22/22` and `24/24` (`46/46` = 100% exact vs HF FP32) |
| [Gemma-4-E4B](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) (Omni-Modal) | Audio `aud_01125` / `aud_00985` | 72 / 204 | 8.71 / 8.69 | 114.78 / 115.09 | 7,342.1 / 20,903.2 (1-tok prefill) | `8/8` and `25/25` (`33/33` = 100% exact, 0.0% WER) |

`LFM3-VL-2B` end-to-end ran single-token prefill (168 steps) on its trimmed decode pack; its batched `S = 128` prefill TTFT on 128 tokens is `262.7` ms in the scoreboard above.

## Text LLMs and hybrid decoders (`dx-com` and mixed `dxcc` builds, 18 models, `dxm1-open 3.0.0` to `3.2.2`)

All linear projections and vocabulary LM-head shards stay resident in DX-M1 LPDDR5 (no projection runs on the host CPU), while embedding lookup, RMSNorm, short-convolution or DeltaNet state, RoPE, cached FP32 attention, and greedy sampling run on the host with zero `libdxrt.so` linkage. Standard 128-in / 128-out runs report the median of 10 greedy runs on `S = 16` batched prefill (`dx_open_llm` Rust v3 or `dx_open_vlm` C++20); earlier `3.0.0` baseline runs (`SmolLM2-135M-Instruct`, `LFM3-1.7B`) report token-by-token decode vs stock vendor DX-RT.

| Model | Driver | Graphs | Resident LPDDR5 | Decode (tokens/s) | Decode (ms) | TTFT (ms) | NPU FW (ms) | FP32 / `Q4_K_M` parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SmolLM2-135M-Instruct` | `3.0.0` | 126 | 131.8 MiB | 63.69 | 15.701 | - | 4.641 | `1.77x` DX-RT (`max_abs_diff = 0`); FP32 cos `0.995979` (`46/49` top-1) |
| `Qwen/Qwen2.5-0.5B-Instruct` | `3.2.2` | 211 | 0.80 GiB (`0.46` dec) | 51.28 | 19.502 | 155.22 | 17.174 | Wiki KL `0.02094` (`0.49x` `Q4_K_M`), Chat `0.05716` (`0.19x`), `19/33` AC (BF16 `18/33`) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX), earlier series | `3.2.2` | 243 | 0.97 GiB (`0.56` dec) | 42.26 | 23.661 | 308.55 | 20.443 | Wiki KL `0.01591` (`0.13x` `Q4_K_M`), Chat `0.04170` (`0.15x`), `21/33` AC (BF16 `21/33`) |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | `3.1.0` | 224 | 1.18 GiB (`0.71` dec) | 32.79 | 30.49 | 518.6 | 30.72 | Wiki KL `0.00984` (`0.32x` `Q4_K_M`), Chat `0.00814` (`0.18x`), `21/33` AC (BF16 `22/33`) |
| [openbmb/MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX), previous INT8 release | `3.2.2` | 208 | 1.46 GiB (`0.82` dec) | 32.38 | 30.887 | 224.39 | 31.994 | Wiki KL `0.05396` (`0.54x` `Q4_K_M`), Chat `0.05835` (`0.26x`), `22/33` AC (BF16 `20/33`) |
| [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX) (`k=8`), earlier series | `3.2.2` | 136 | 2.06 GiB (`1.10` dec) | 28.19 | 35.472 | 428.83 | 34.887 | Wiki KL `0.01501` (`0.18x` `Q4_K_M`), Chat `0.05048` (`0.37x`), `23/33` AC (BF16 `23/33`) |
| [LiquidAI/LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX) (`k=8`) | `3.2.2` | 136 | 2.06 GiB (`1.10` dec) | 26.18 | 38.198 | 451.67 | 38.381 | Wiki KL `0.02003` (`0.15x` `Q4_K_M`), Chat `0.02484` (`0.32x`), `22/33` AC (BF16 `21/33`) |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX), earlier build | `3.2.2` | 144 | 2.07 GiB (`1.16` dec) | 24.83 | 40.277 | 266.33 | 46.062 | Wiki KL `0.04779` (`1.22x` `Q4_K_M`), Chat `0.12428` (`0.45x`), `23/33` AC (BF16 `23/33`) |
| `Qwen/Qwen2.5-1.5B-Instruct` | `3.2.2` | 243 | 2.67 GiB (`1.45` dec) | 18.91 | 52.890 | 422.58 | 53.892 | Wiki KL `0.05340` (`1.04x` `Q4_K_M`), Chat `0.29001` (`0.51x`), `25/33` AC (BF16 `24/33`) |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) (`k=8`) | `3.2.2` | 243 | 2.93 GiB (`1.61` dec) | 18.67 | 53.555 | 638.12 | 55.680 | Wiki KL `0.01008` (`0.088x` `Q4_K_M`), Chat `0.00884` (`0.049x`), `29/33` AC (BF16 `29/33`) |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) (trace / greedy), previous INT8 release | `3.0.0` | 114 | 1.62 GiB | 17.77 | 56.279 | - | 54.05 | `1.43x` DX-RT (`max_abs_diff = 0`); FP32 cos `0.996870` (`278/302` top-1) |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX), previous INT8 release | `3.1.0` | 224 | 3.05 GiB (`1.77` dec) | 16.45 | 60.79 | 800.7 | 71.38 | Wiki KL `0.01288` (`0.61x` `Q4_K_M`), Chat `0.00892` (`0.52x`), `20/33` AC (BF16 `21/33`) |
| [openbmb/MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) (`k=8`, bank-swap), previous INT8 release | `3.2.2` | 352 | 2.11 GiB dec | 14.06 | 71.123 | 875.89 | 68.535 | Wiki KL `0.03931` (`0.60x` `Q4_K_M`), Chat `0.01302` (`0.072x`), `25/33` AC (BF16 `25/33`) |
| [LiquidAI/LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX) (`k=8`, bank-swap), earlier build | `3.2.2` | 256 | 2.52 GiB dec | 11.52 | 86.787 | 1,005.3 | 87.947 | Wiki KL `0.14360` (`0.99x` `Q4_K_M`), Chat `0.01559` (`0.17x`), `21/33` AC (BF16 `22/33`) |
| [kakaocorp/kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX) (W8 `dxcc` mega; Powered by Kanana) | `3.2.2` | 49 | 2.98 GiB | 11.23 | 89.085 | 9,763.5 | 93.745 | Wiki KL `0.00112` (`97.97%` top-1), `27/33` AC (FP32 `27/33`); Kanana Open License (dev & own services; separate Kakao commercial license for third-party embedded/API resale) |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) (`k=8`, bank-swap), earlier build | `3.2.2` | 240 | 3.00 GiB dec | 10.05 | 99.493 | 1,080.78 | 106.038 | Wiki KL `0.03548` (`1.47x` `Q4_K_M`), Chat `0.01206` (`0.14x`), `24/33` AC (BF16 `24/33`) |
| [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/Xylolabs/Nemotron-3-Nano-4B-DEEPX) (`t6/`, `k=8`, shared prompt) | `3.2.2` | 284 | 2.53 GiB | 10.53 | 95.0 | 2,225 | - | Wiki KL `0.00894` (`95.44%` top-1), Chat `0.00822` (`96.61%`), `29/33` + `7/7` thinking (BF16 `29`, `7`) |
| [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/Xylolabs/Nemotron-3-Nano-4B-DEEPX) (8-bit GPTQ, `k=8`, shared prompt) | `3.2.2` | 284 | 3.36 GiB | 9.16 | 109.2 | 2,274 | - | Wiki KL `0.00295` (`96.75%` top-1), Chat `0.00214` (`98.70%`), `29/33` + `7/7` thinking (BF16 `29`, `7`) |
| [Qwen/Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) (`k=8`, bank-swap) | `3.2.2` | 307 | 3.76 GiB dec | 7.94 | 125.900 | 1,434.44 | 128.988 | Wiki KL `0.00959` (`0.119x` `Q4_K_M`), Chat `0.01233` (`0.142x`), `29/33` AC (BF16 `29/33`) |
| [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) (22Lx2 Looped) | `3.0.0` | 109 | 3.42 GiB | 4.28 | 233.487 | - | 224.440 | Wiki KL `0.01291` (`0.191x` `Q4_K_M`), Chat `0.00674` (`0.141x`), `31/33` AC (`Q4_K_M` `30/33`) |

In this table, the builds of `MiniCPM5-2B`, `LFM2.5-2.6B`, `Llama-3.2-3B-Instruct`, and `Qwen3-4B` exceed 3.92 GiB when decode and `S = 16` prefill banks are loaded together, so `dx_open_llm` runs batched prefill with the prefill bank resident and swaps in the decode bank after the first token (`1.96` to `3.23 s`). On `Qwen2.5-0.5B-Instruct` and `Qwen3-0.6B`, `dxm1-open 3.2.2` speeds up decode from `48.54` to `51.28` and from `39.44` to `42.26` tokens per second over `3.1.0` (`36.36` on `3.0.0`, `1.55x` stock DX-RT). On `LFM3-1.7B` against stock vendor `DX-RT 3.5.1` (`12.45` tokens per second, `80.341` ms, load `2.73 s`), `dxm1-open 3.0.0` reaches `1.43x` decode speed (`17.75` greedy / `17.77` trace), loads in `1.01 s`, and sustains `14.61` tokens per second at `ctx = 1280` (`cos 0.997446`, `15/16` top-1). Earlier driver rows are preserved in [deepx-dx-m1-open-runtime.csv](../data/deepx-dx-m1-open-runtime.csv).

## Multimodal VLM and omni models (6 families, decoders and towers)

Every dense projection of the VLM/omni text decoders, vision towers, and audio encoders executes on DX-M1, with norms, RoPE, attention, and pooling on the host.

| Workload | Driver | Graphs | Resident LPDDR5 | Throughput / median latency | NPU FW (ms) | FP32 / `Q4_K_M` parity |
| --- | --- | ---: | ---: | --- | ---: | --- |
| [PaddlePaddle/PaddleOCR-VL-1.8](https://huggingface.co/Xylolabs/PaddleOCR-VL-1.8-DEEPX) (Text decoder + 110g vision, 128 in / 128 out) | `dxm1-open 3.2.2` | 32 dec + 110 vis | 0.75 GiB (`0.34` dec + `0.41` vis) | `78.95` tokens per second (`12.667` ms; `78.97` `--async-reap` bit-exact), TTFT `1,167` ms | 13.569 / tok | Wiki KL on the card `0.00856` (`96.09%` top-1, 128 rows), `dxcc-sim` Wiki KL `0.01163` (`93.95%` top-1, 512 rows); live E2E receipt OCR `85/85` exact (`75.29` tok/s full-NPU) |
| [ibm-granite/granite-docling-v2-2b](https://huggingface.co/Xylolabs/granite-docling-v2-2b-DEEPX) (Text decoder + 117g vision, 128 in / 128 out) | `dxm1-open 3.2.2` | 45 dec + 117 vis | 2.07 GiB (`1.62` dec + `0.44` vis) | `20.96` tokens per second (`47.703` ms; `21.03` `--async-reap` bit-exact), TTFT `5,058` ms | 54.268 / tok | `dxcc-sim` Wiki KL `0.01234` (`92.19%` top-1); live full-NPU DocLang OCR verbatim (`20.69` tok/s, `32/39` exact) |
| [google/gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) (Text decoder, 128 in / 128 out) | `dxm1-open 3.1.0` | 334 | 2.68 GiB (`2.14` dec) | `12.02` decode-only / `11.93` w/ prefill tokens per second (`83.20` ms), TTFT `483.2` ms (`1.55x` DEEPX v0.4.3) | 79.71 / tok | Wiki KL `0.07926` (`0.50x` `Q4_K_M`), Chat `0.03073` (`0.24x`), `30/33` AC (BF16 `30/33`) |
| [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) (Text decoder `k=8`, 128 in / 128 out) | `dxm1-open 3.1.0` | 256 | 2.94 GiB | `16.49` tokens per second (`16.63` decode-only, `60.66` ms), TTFT `882.0` ms | 58.05 / tok | Wiki KL `0.00699` (`0.11x` `Q4_K_M`), Chat `0.01441` (`0.11x`), `29/33` AC (BF16 `30/33`) |
| [Qwen/Qwen3-VL-2B-Instruct Vision](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Vision-DEEPX) (`448x448` -> `196` tokens + 3 DeepStack) | `dxm1-open 3.1.0` | 105 | 389.6 MiB | `2,242.0` ms median (`1,363` to `1,540` ms quiet host; `1,336` calls) | 205.0 | `0.9939` mean cosine vs FP64 (8 COCO images); caption KL `0.0091` (`96.4%` top-1) |
| [LiquidAI/LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) (Text decoder, 128 in / 128 out), previous INT8 release | `dxm1-open 3.1.0` | 114 | 1.62 GiB | `17.12` tokens per second (`58.41` ms) | 59.52 / tok | Wiki KL `0.03462` (`0.36x` `Q4_K_M`), Chat `0.01324` (`0.22x`), `26/33` AC (BF16 `26/33`) |
| [LiquidAI/LFM3-VL-2B Vision + Projector](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DEEPX) (`384x384` -> `144` tokens) | `dxm1-open 3.0.0` | 59 | 182.7 MiB | `879.238` ms | 186.726 | `0.996611` mean cosine (4 COCO images, 576 tokens) |
| [kakaocorp/kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) (Text decoder, 128 in / 128 out) | Stock `2.7.0` | 272 | 2.27 GiB (`1.21` dec) | `19.12` tokens per second (`52.303` ms), TTFT `840.68` ms | 37.319 / tok | Wiki KL `0.00564` (`0.122x` `Q4_K_M`), Chat `0.00551` (`0.074x`), `28/33` AC (BF16 `28/33`) |
| [kakaocorp/kanana-2-o-1.3b Vision](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) (`384x384` -> `144` tokens) | Stock `2.7.0` | 75 | 102.2 MiB | `1,221.33` ms | 121.54 | `0.989223` mean cosine (4 COCO images); E2E silicon caption matches FP32 |
| [kakaocorp/kanana-2-o-1.3b Audio](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) (11.065 s -> `139` tokens) | Stock `2.7.0` | 84 | 109.6 MiB | `1,755.15` ms (real-time factor `0.159`) | 34.591 | `0.999251` mean cosine (`0.997831` min); E2E silicon transcript `0.00%` WER |

## Speech recognition (12 models: 10 Whisper, SenseVoiceSmall, Qwen3-ASR-0.6B)

All ten OpenAI Whisper checkpoints and SenseVoice-Small run end-to-end on `dxm1-open 3.2.2` (`exec_abi=3`, 6 host threads, LibriSpeech test-clean `6930-75918-0004`, 11.065 s clip, median of 10 timed runs; `whisper-tiny` through `whisper-medium.en` use cool-gated alternating Fusion v2 packs starting at `<= 70 °C` and 1,000 MHz). Every model emits the exact PyTorch FP32 token sequence on the benchmark clip, passes the 4-bit `whisper.cpp` WER bar across 100 to 500 held-out LibriSpeech test-clean clips, and outperforms the published DEEPX v0.4.3 alpha PC reference across all 11 models. `Qwen3-ASR-0.6B` runs its fused 3-layer Conv2d frontend, audio encoder, and text decoder on `dxm1-open 3.0.0`.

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

Earlier `dxm1-open 3.1.0` and pre-Fusion-v2 `3.2.2` speech rows are retained in [deepx-dx-m1-open-runtime.csv](../data/deepx-dx-m1-open-runtime.csv).

## Text embeddings

| Model | Driver | Graphs | Resident LPDDR5 | Throughput (tokens/s) | 128-token latency (ms) | NPU FW (ms) | Parity vs PyTorch FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-DEEPX) | Stock `2.7.0` | 112 | 424.7 MiB | 299.5 | 427.441 | 100.839 | `0.996603` mean cosine (`0.995427` min), `8/8` EN/KO/code top-1 retrieval |

## Vision 3-core throughput (`dxm1-open 3.2.2`, cool-gated)

3-core NPU graph throughput (5-second alternating cool holds starting at `<= 70 °C` and 1,000 MHz, 3 reply reapers, 6 requests in flight) compared against DEEPX's published [developer.deepx.ai/modelzoo](https://developer.deepx.ai/modelzoo/) FPS and same-host `DX-RT 3.5.1` (`dxrun -t 5 -b`) on DEEPX's public Q-Lite DXNNs. Accuracy uses 5,000 ImageNet val images (top-1) for classifiers and COCO val2017 first 500 images (mAP) for detectors.

| Model | Stack | Ours FPS | DEEPX public FPS | DEEPX same-host FPS | Accuracy (Ours / DEEPX Q-Pro or Q-Lite / FP32) |
| --- | --- | ---: | ---: | ---: | --- |
| `YOLOv8n` | `dx-open-runtime` (Q-Lite) | **506.02** | 447 | 458.14 | mAP `39.92` / `40.01` Q-Lite / `39.87` |
| `YOLOv8s` | `dx-open-runtime` (Q-Lite) | 365.06 | 380 | 364.15 | mAP `48.33` / `48.46` Q-Pro / `48.59` |
| `YOLO11n` | `dx-open-runtime` (Q-Lite) | 432.86 | 439 | 420.90 | mAP `41.90` / `41.97` Q-Lite / `42.34` |
| `YOLO11n` | `dxcc cnn --resident` (`g0+g1`, 1-core bench) | 278.75 (NPU dev, 1c) | 439 (3c) | 420.90 (3c) | mAP **`41.97`** (`41.9678`) / `41.97` (`41.9692`) Q-Lite / `42.34` (`3.02` vs `7.33 MB`; bit-exact silicon vs `dxcc-sim`) |
| `ResNet-50` | `dx-open-runtime` (`W6` GPTQ) | **1,196.28** | 1,096 | 1,077.17 | top-1 `81.02` / `81.12` Q-Pro / `81.26` |
| `ResNet-50` | `dxcc cnn` (no DX-COM, GPTQ+BC) | **1,159.9-1,163.4** | 1,096 | 1,048.3-1,077.0 | top-1 **`81.14`** / `81.12` Q-Pro / `81.26` (`28.85` vs `61.3 MB`/frame) |
| `MobileNetV2` | `dx-open-runtime` (`W6` GPTQ) | **3,606.41** | 3,604 | 3,571.97 | top-1 `72.78` (`72.90` INT8) / `73.04` Q-Pro / `73.14` |
| `MobileNetV2` | `dxcc cnn` (no DX-COM, GPTQ+BC) | **4,001.4-4,002.1** | 3,604 | 3,479.4-3,488.5 | top-1 **`73.28`** / `73.04` Q-Pro / `73.14` (`4.93` vs `30.1 MB`/frame) |

## Single-stream vision and openpilot replay (`dxm1-open 3.0.0`)

Same `.dxnn` files, same host and firmware 2.7.6, 2026-12-14: frame 0 repeated 100 times after 10 warmups (packing, DMA, NPU execution and unpacking; file I/O and model load excluded). DEEPX's side is DX-RT 3.5.0 through its Python binding (`dx_engine`) on DEEPX's 2.7.0 driver. Our runtime ran twice: the C++ v2 build on the same 2.7.0 driver, which isolates the runtime, and the v3 build (`cpp-runtime-3.0.0`) on our `dxm1-open 3.0.0` driver. Every replay frame matched DX-RT bit for bit (`max_abs_diff = 0.000000`).

| Workload | DX-RT 3.5.0 Python, driver 2.7.0 (ms / FPS) | Open runtime v2, driver 2.7.0 (ms / FPS) | Open runtime v3, `dxm1-open 3.0.0` (ms / FPS) | NPU FW (ms) | v3 / DX-RT | Replay frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResNet-50` | 2.405 / 415.72 | 2.248 / 444.75 | 2.155 / 464.04 | 1.998 | 1.12x | 40 |
| `MobileNetV2` | 1.013 / 987.04 | 0.950 / 1,052.82 | 0.810 / 1,234.32 | 0.656 | 1.25x | 40 |
| [Springbock driving](https://huggingface.co/Xylolabs/openpilot-DEEPX) (`IQR-300`) | 12.582 / 79.48 | 12.000 / 83.33 | 10.456 / 95.64 | 6.985 | 1.20x | 30 |
| [Super Leicht 2 driver monitoring](https://huggingface.co/Xylolabs/openpilot-DEEPX) (`EMA-300`) | 12.571 / 79.55 | 10.311 / 96.98 | 10.157 / 98.46 | 1.314 | 1.24x | 30 |

`YOLO11n` matched DX-RT bit for bit over 5 replay frames, but its logged timing is withdrawn: the values recorded for it (10.413 ms, FW 6.985 ms) are those of the Springbock entry in the same session. A paired re-run is filed. DX-RT itself moved by up to 7% between the two sessions run that day, so treat the ratios as one session's numbers.

## openpilot codename catalog

Per-build held-out Kia EV6 accuracy, DRAM footprint and 3-core async throughput for the 13 builds measured on 2026-12-13 with DEEPX's stack (driver 2.7.0, DX-RT 3.5.0, firmware 2.7.6), from [Xylolabs/openpilot-DEEPX](https://huggingface.co/Xylolabs/openpilot-DEEPX). DX-COM 2.5.1 compiled each INT8 graph at `opt_level=1` with one NPU group and zero CPU groups. The rows are named by the `driving_supercombo.onnx` / `dmonitoring_model.onnx` release they compile; Springbock and Scarab ship the Crumbly Cheddar driving graph, and Cinque v3, Mountain Dew, MD v3, Flip Flop, Light-speed 2, Fairy Tale and Springbock changed only openpilot's Big Driving model (`big_driving_tinygrad.pkl`), which DX-M1 does not run.

| Driving graph (codenames that ship it) | Build | NPU nodes | DRAM (MiB) | NPU (ms) | E2E (ms) | Single FPS | Async FPS | EV6 cosine | Lateral MAE (m) | Head MAE (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crumbly Cheddar, 2026-11-25 (Springbock) | IQR-300 | 420 | 152.90 | 6.990 | 12.939 | 77.01 | 240.51 | 0.997109 | 0.0697 | - |
| Crumbly Cheddar, 2026-11-25 (Springbock) | MinMax-300 | 420 | 152.90 | 6.995 | 11.952 | 83.46 | 240.55 | 0.997062 | 0.0714 | - |
| Smoked Cheddar, 2026-11-24 | IQR-300 | 420 | 152.90 | 6.994 | 11.933 | 83.59 | 240.44 | 0.997175 | 0.0682 | - |
| Cheddar, 2026-11-17 (Fairy Tale) | IQR-300 | 420 | 152.90 | 6.994 | 11.990 | 83.19 | 240.86 | 0.991358 | 0.1181 | - |
| v0.11.2 `65a08adc`, 2026-09-14 (Light-speed 2, Flip Flop, MD v3, Mountain Dew, Cinque v3) | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| Super Leicht 2, 2026-11-15 | EMA-300 | 248 | 162.14 | 1.314 | 12.983 | 76.76 | 130.20 | 0.991424 | - | 1.28 |
| Super Leicht, 2026-09-18 | EMA-300 | 248 | 162.14 | 1.314 | 13.155 | 75.82 | 133.09 | 0.991083 | - | 2.33 |
| Le Mans GT3, 2026-02-26 | EMA-300 | 222 | 161.88 | 1.283 | 12.700 | 78.57 | 124.62 | 0.988466 | - | 1.30 |

The DX-M1 ran 100 sequential and 200 asynchronous requests after 10 warmups per mode. NPU and E2E times are arithmetic means of the sequential requests. Single FPS is 100 divided by the wall time of the 100-request loop, so it sits 0.2-0.4% below 1000 / E2E. Async FPS is three-core throughput; it reaches about 56% of the NPU bound because host-side input packing limits it. DRAM is DX-RT's `NPU memory usage`. On the open runtime the same Crumbly Cheddar binary runs at 95.64 FPS and Super Leicht 2 at 98.46 FPS (table above).

The v0.11.2 graph scores 0.807546 cosine with 9.49 m longitudinal and 0.211 m lateral plan error over 0-3 s. The loss is specific to this graph's INT8 build: the prepared graph matches the original in FP32, the FP16 reference matches FP32, and the evaluation inputs reproduce openpilot's own rollout. Rebuilding it does not help: a same-recipe build, a MinMax build and a rewired graph score 0.816 to 0.822 on the card. Clipping one GELU output (`gelu_2`, p99.9) cuts the longitudinal error to 1.66 m but drops the lane-line cosine from 0.77 to 0.02.

Each score compares 30 held-out Kia EV6 frames against the original FP16 graph in ONNX Runtime. Cosine uses the flattened outputs. Lateral MAE averages absolute plan y differences over the 18 trajectory samples at or before 3 s. Head MAE averages the three left-hand-drive head angles.

## Springbock closed-loop replay (`springbock_minmax300.dxnn`)

Kia EV6 frames 0-199 (10.0 s @ 20 Hz), self-fed INT8 `hidden_state` and `action` without FP32 resets:

| Metric (Frames 140-199) | Value |
|---|---|
| E2E latency (`dx_closed_loop`, 200 frames) | min 11.31 ms, med 11.97 ms, mean 12.17 ms, p95 13.78 ms (82.15 Hz) |
| Finite outputs | 200 / 200 |
| Raw `[60, 2580]` cosine vs closed-loop FP32 | 0.99401 |
| Frame 199 raw cosine | 0.99406 |
| `plan` / `lead` / `lane_lines` cosine | 0.99711 / 0.99806 / 0.97257 |
| 0-3s plan MAE | 0.673 m x / 0.065 m y |
| Ego velocity (`t = 0`) | 12.71 vs 12.75 m/s FP32 (0.736 m/s MAE) |
| `lane_lines` / `road_edges` y MAE | 0.569 m / 0.720 m |

`driving_springbock_iqr300.dxnn` 200-frame closed-loop timing: min 11.35 ms, med 11.79 ms, mean 12.02 ms, p95 13.75 ms (83.17 Hz).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
