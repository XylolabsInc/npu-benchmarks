<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu-benchmarks</h1>

<p align="center"><b>Measured speed and power of on-device AI on NPUs</b></p>

<p align="center">
  <img alt="Tenstorrent Blackhole: 474 rows" src="https://img.shields.io/badge/Tenstorrent%20Blackhole-474%20rows-41B9B9">
  <img alt="DEEPX DX-M1: 105 rows" src="https://img.shields.io/badge/DEEPX%20DX--M1-105%20rows-41B9B9">
  <img alt="Mobilint MLA100: 1,821 rows" src="https://img.shields.io/badge/Mobilint%20MLA100-1%2C821%20rows-41B9B9">
  <img alt="QCS6490 DragonWing: 359 rows" src="https://img.shields.io/badge/QCS6490%20DragonWing-359%20rows-41B9B9">
  <img alt="Cross-hardware baselines: 233 rows" src="https://img.shields.io/badge/cross--hardware%20baselines-233%20rows-41B9B9">
  <br>
  <img alt="Decode: batch 1, MTP off" src="https://img.shields.io/badge/decode-batch%201%2C%20MTP%20off-555555">
  <img alt="Data: CSV" src="https://img.shields.io/badge/data-CSV-555555">
  <img alt="Python 3" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white">
  <img alt="Charts: matplotlib" src="https://img.shields.io/badge/charts-matplotlib-11557C">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

On-device AI benchmarks collected by Xylolabs on Tenstorrent Blackhole, DEEPX DX-M1, Mobilint MLA100 (ARIES), Qualcomm Hexagon NPU (QCS6490 DragonWing), and GPU/CPU reference platforms (batch 1, plain decode, MTP off).

## Hardware coverage

| Platform | Accelerator | Dataset | Docs | Data |
| --- | --- | --- | --- | --- |
| Tenstorrent Blackhole | 4 x Blackhole p300c (128 GB GDDR6) | 406 LLM/VLM rows (52 TP4, 56 TP2 `--kernels`, 170 1c `--kernels`, 115 1c/2c, 13 100B-321B) + 68 task rows | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [llm.csv](data/tenstorrent-blackhole-llm.csv), [tasks.csv](data/tenstorrent-blackhole-tasks.csv) |
| DEEPX DX-M1 | DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s, fw 2.7.6, `dxm1-open 3.2.2`; AMD Ryzen 5 9600X / AMD B850 / 64 GB DDR5-5200 / PCIe 5.0 x4 NVMe) | 89 open-runtime rows (17 `dxcc` Beat-DEEPX INT8 LLMs/VLMs, 6 live silicon encoders, 5 E2E multimodal pipelines, 17 `dx-com` baseline LLMs, 12 ASR incl. 11/11 Whisper + SenseVoice, 1 embedding, 3 vision, 2 openpilot; 40 HF repos) + 16 openpilot catalog rows | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | [open-runtime.csv](data/deepx-dx-m1-open-runtime.csv), [deepx-dx-m1.csv](data/deepx-dx-m1.csv) |
| Mobilint MLA100 (ARIES) | PCIe 4.0 x8 (16 GT/s) NPU (8 local + 2 global cores, 16 GiB LPDDR4X, fw `1.2.8`; Ryzen 5 9600X / AMD B850 / 64 GB DDR5-5200 / PCIe 5.0 x4 NVMe) | 42 open-stack rows (`aries-open-runtime` + `mxcc` `Gemma-4` E2B/E4B/12B & `skt/A.X-3.1-Light`, 16 bit-exact vision rows) + 1,779 official `qbruntime 1.6.0` `fw 1.2.8` rows across 392 models (51 LLM/VLM/ASR + 341 vision/TTS with card W and J/tok) | [mobilint-mla100.md](docs/mobilint-mla100.md) | [mobilint-mla100.csv](data/mobilint-mla100.csv), [official.csv](data/mobilint-mla100-official.csv) |
| Qualcomm (QCS6490 DragonWing) | Hexagon HTP v68 NPU + Kryo CPU | 359 rows (251 HF `-QC` repos: 100% HTP v68 LLMs/VLMs incl. Qwen3-0.6B/1.7B, Granite-3.0/3.1/3.3-2B & Granite-4.0-350M, Baguettotron 80L, SmolLM/SmolLM2/SmolLM3, OLMo-2-1B, SmolVLM/SmolVLM2, LFM2-VL & LFM2.5-VL 450M/1.6B/3B, Phi-4-mini, Falcon3 1B/3B, LFM2/2.5/3, Gemma-4-E2B, Qwen3-VL, Whisper & Distil-Whisper, SenseVoice, Qwen3-ASR, AST AudioSet-527, SqueezeNet/ShuffleNetV2/MNASNet/DenseNet/ResNeXt/Wide-ResNet/RegNet-X/Y, EfficientNet B0-B7 & V2-S/M, YOLOv8/11 n-l, MobileNetV2/V3, ResNet 18-152, ConvNeXt/V2/Swin/DeiT/ViT, DINOv2 + reg, Depth-Anything-V2, CLIP/SigLIP/SigLIP2, Granite/Mixedbread/KURE-v1/BGE-m3-ko/ko-reranker/BGE/E5/GTE/MiniLM/RoBERTa/Arctic, openpilot, CPU baselines) | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490.csv](data/qualcomm-qcs6490.csv) |
| Cross-hardware baselines | NVIDIA H200, GB10, Apple Silicon, Mobilint MLA100, Arc B390, Snapdragon, Pi 5 | 233 LLM rows + speech tables | [cross-hardware.md](docs/cross-hardware.md), [npu-comparison.md](docs/npu-comparison.md) | [cross-hardware-llm.csv](data/cross-hardware-llm.csv) |

## Charts

Rendered directly from `data/*.csv` via [scripts/render_charts.py](scripts/render_charts.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/cross-hardware-same-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/cross-hardware-same-model-light.png">
  <img alt="Same-model LLM decode throughput across hardware" src="assets/charts/cross-hardware-same-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/npu-only-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/npu-only-llm-by-model-light.png">
  <img alt="NPU-only LLM and VLM decode throughput by model across all four dedicated NPUs" src="assets/charts/npu-only-llm-by-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/npu-only-edge-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/npu-only-edge-llm-by-model-light.png">
  <img alt="Edge NPU-only LLM, VLM, and ASR decode throughput by model" src="assets/charts/npu-only-edge-llm-by-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/npu-only-vision-speech-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/npu-only-vision-speech-by-model-light.png">
  <img alt="NPU-only vision, driving, and speech recognition benchmarks by model" src="assets/charts/npu-only-vision-speech-by-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/memory-bandwidth-efficiency-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/memory-bandwidth-efficiency-light.png">
  <img alt="Batch-1 decode memory bandwidth efficiency as percentage of theoretical peak" src="assets/charts/memory-bandwidth-efficiency-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dx-m1-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/dx-m1-runtime-comparison-light.png">
  <img alt="DEEPX DX-M1 open runtime vs vendor DX-RT comparison" src="assets/charts/dx-m1-runtime-comparison-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/mla100-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/mla100-runtime-comparison-light.png">
  <img alt="Mobilint MLA100 aries-open-runtime vs official qbruntime 1.6.0 comparison" src="assets/charts/mla100-runtime-comparison-light.png" width="100%">
</picture>

Additional platform and NPU-only tables are in [npu-comparison.md](docs/npu-comparison.md), [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md), [deepx-dx-m1.md](docs/deepx-dx-m1.md), [mobilint-mla100.md](docs/mobilint-mla100.md), and [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md).

## Headline measurements

Physical hardware results (batch 1, MTP off). Blackhole chip power (`hwmon`) and energy come from the sustained decode window in `Energy window`.

| Platform | Model | Precision / Variant | TDP / chip (W) | Metric | Result | Telemetry | Energy window | Date |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| Blackhole p300c (1c `--kernels`) | SmolLM2-135M-Instruct | `bfp8-packed` / `bfp4-packed` | 180 | tg128 d0 (tok/s) | 301.45 / 296.40 | 38.5-40.4 W (0.103 J/token) | tg512 (374.84) | 2026-12-16 |
| Blackhole p300c (1c `--kernels`) | MiniCPM5-1B | `bfp4` | 180 | tg128 d0 (tok/s) | 280.16 | 56.8 W (0.184 J/token) | tg512 (308.62) | 2026-12-15 |
| Blackhole p300c (1c `--kernels`) | Llama-3.2-1B-Instruct | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 279.54 | 65.6 W (0.205 J/token) | tg512 (320.48) | 2026-12-16 |
| Blackhole p300c (1c `--kernels`) | Qwen3-0.6B | `bfp4-packed` | 125 | tg128 d0 (tok/s) | 248.14 | 41.8 W (0.160 J/token) | tg512 (261.33) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | flung-8b | `bfp8` | 180 | tg128 d0 (tok/s) | 202.95 | 64.7 W (0.299 J/token) | tg512 (216.45) | 2026-12-15 |
| Blackhole p300c (2c TP2) | Nemotron-3-Nano-30B-A3B | `bfp4` | 180 | tg128 d0 (tok/s) | 185.60 | 111.1 W (0.599 J/token) | tg512 (185.36) | 2026-12-13 |
| Blackhole p300c (2c TP2) | gpt-oss-20b | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 183.63 | 117.7 W (0.631 J/token) | tg512 (186.39) | 2026-12-13 |
| Blackhole p300c (4c TP4) | gpt-oss-20b | `bfp8-packed` | 180 | tg128 d0 (tok/s) | 180.24 | 197.8 W (1.112 J/token) | tg256 (177.84) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Nemotron-3-Nano-30B-A3B | `bfp4` | 180 | tg128 d0 (tok/s) | 132.84 | 61.8 W (0.459 J/token) | tg512 (134.55) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | gpt-oss-20b | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 127.61 | 64.7 W (0.511 J/token) | tg512 (126.56) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3.5-9B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 124.11 | 202.3 W (1.707 J/token) | tg256 (118.53) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 124.11 | 208.0 W (1.640 J/token) | tg256 (126.84) | 2026-12-13 |
| Blackhole p300c (2c TP2) | medgemma-2-26B-A4B-it | `bfp4` | 180 | tg128 d0 (tok/s) | 113.92 | 100.7 W (0.877 J/token) | tg512 (114.85) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Llama-3.1-8B | `bfp8-packed` | 180 | tg128 d0 (tok/s) | 105.97 | 224.1 W (2.147 J/token) | tg256 (104.39) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3.6-35B-A3B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 97.86 | 167.2 W (1.712 J/token) | tg256 (97.67) | 2026-12-13 |
| Blackhole p300c (2c TP2) | Qwen4-35B-A3B | `bfp4` | 180 | tg128 d0 (tok/s) | 80.29 | 1c: 74.38 (0.756 J/token) | - | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3-14B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 74.51 | 212.6 W (3.331 J/token) | tg256 (63.82) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Qwen3-8B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 63.14 | 82.2 W (1.218 J/token) | tg512 (67.52) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3.8-27B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 51.56 | 231.6 W (4.781 J/token) | tg256 (48.45) | 2026-12-13 |
| Blackhole p300c (4c TP4) | gemma-4-31B | `bfp4` (ring) | 180 | tg256 (tok/s) | 37.86 | 256.5 W (6.773 J/token) | tg256 (37.86) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Whisper-tiny / base / small / medium / turbo | `bfp8-packed` / `bfp4-packed` | 180 / 125 | ASR RTF (30 s warm) | 0.0078 / 0.0112 / 0.0239 / 0.0468 / 0.0200 | 38.0-44.0 W | warm traced | 2026-12-16 |
| Blackhole p300c (1c `--kernels`) | Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | 125 | Warm TTS RTF | 0.312 | 47.2 W | warm traced | 2026-12-13 |
| DEEPX DX-M1 (`dxm1-open 3.0.0`) | [SmolLM2-135M-Instruct](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-DEEPX) | INT8 DXNN v9 (126 graphs, 100% NPU) | - | Decode greedy (tokens/s) | 63.69 | 131.8 MiB LPDDR5, 1.77x stock DX-RT (bit-exact) | - | 2026-12-14 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-DEEPX) | INT8 DXNN v9 (`S=128` fused prefill) | - | Decode (tokens/s) / TTFT (ms) | 61.75 / 144.0 | TPOT 16.194 ms, NPU FW 19.525 ms, Wiki KL `0.0160` (beats DEEPX 58.30 / 148.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | INT8 DXNN v9 (`S=128` fused prefill) | - | Decode (tokens/s) / TTFT (ms) | 46.43 / 171.2 | TPOT 21.538 ms, NPU FW 24.980 ms, Wiki KL `0.0230` (beats DEEPX 44.20 / 260.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) (Text + E2E Vision) | INT8 DXNN v9 (`S=64` prefill, 51g ViT) | - | Decode (tokens/s) / TTFT (ms) | 43.62 / 220.4 | Beats DEEPX 39.80 / 372.0 ms; ViT cos `0.9925` (529.4 ms), E2E decode 44.18 | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [openbmb/MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | INT8 DXNN v9 (`S=128` fused prefill) | - | Decode (tokens/s) / TTFT (ms) | 38.48 / 227.4 | TPOT 25.988 ms, NPU FW 31.471 ms, Wiki KL `0.0160` (beats DEEPX 37.80 / 259.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX) / [Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX) | INT8 DXNN v9 (`lfm-chain`, `S=128`) | - | Decode (tokens/s) / TTFT (ms) | 33.25 / 174.6 (33.28 / 175.9) | Wiki KL `0.0435` / `0.0379` (beats DEEPX 33.20 / 188.0 & 187.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) | INT8 DXNN v9 (`S=128` fused prefill) | - | Decode (tokens/s) / TTFT (ms) | 31.07 / 173.8 | TPOT 32.190 ms, NPU FW 42.408 ms, Wiki KL `0.0158` (beats DEEPX 30.80 / 249.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-1.5B-Instruct-DEEPX) | INT8 DXNN v9 (K-split, `S=128`) | - | Decode (tokens/s) / TTFT (ms) | 24.25 / 271.8 | TPOT 41.243 ms, NPU FW 49.299 ms, Wiki KL `0.0328` (beats DEEPX 24.10 / 322.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | INT8 DXNN v9 (`lfm-chain`, `S=128`) | - | Decode (tokens/s) / TTFT (ms) | 22.27 / 267.6 | TPOT 44.913 ms, NPU FW 49.236 ms, Wiki KL `0.0315` (beats DEEPX 22.20 / 286.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [LiquidAI/LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) (Text + E2E Vision) | INT8 DXNN v9 (`lfm-chain`, 59g ViT) | - | Decode (tokens/s) / TTFT (ms) | 22.22 / 262.7 | ViT 648.5 ms (cos `0.9979`), E2E `15/15` exact vs HF FP32 on `coco_39769` | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) | INT8 DXNN v9 (`S=128` fused prefill) | - | Decode (tokens/s) / TTFT (ms) | 22.10 / 290.1 | TPOT 45.251 ms, NPU FW 56.583 ms, Wiki KL `0.0544` (beats DEEPX 21.30 / 373.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) (Text + E2E Vision) | INT8 DXNN v9 (`mega`, 105g DeepStack ViT) | - | Decode (tokens/s) / TTFT (ms) | 21.94 / 325.2 | ViT 1,446.2 ms (cos `0.9986`), E2E DeepStack + 3D MRoPE 21.80 (TTFT 638.2 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [Qwen/Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) (Text + E2E Vision) | INT8 DXNN v9 (`S=64` prefill, 99g ViT) | - | Decode (tokens/s) / TTFT (ms) | 20.32 / 370.5 | Beats DEEPX 20.20 / 462.0 ms; ViT cos `0.9704` (1,412 ms), E2E decode 20.15 | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [openbmb/MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | INT8 DXNN v9 (`S=128` fused prefill) | - | Decode (tokens/s) / TTFT (ms) | 16.61 / 410.3 | TPOT 60.187 ms, NPU FW 68.142 ms, Wiki KL `0.0339` (beats DEEPX 16.30 / 527.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [google/gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) (Omni: Text + Vision + Audio) | INT8 DXNN v9 (`gemma4-mega` 44g, 114g ViT, 123g Aud) | - | Decode (tokens/s) / TTFT (ms) | 15.77 / 378.0 | Beats DEEPX 15.40 / 747.0 ms; ViT cos `0.9976`, Audio cos `0.9920` (`0.0%` WER E2E) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [LiquidAI/LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX) | INT8 DXNN v9 (`lfm-chain`, `S=128`) | - | Decode (tokens/s) / TTFT (ms) | 15.01 / 374.8 | TPOT 66.608 ms, NPU FW 71.419 ms, Wiki KL `0.1316` (beats DEEPX 15.00 / 380.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxcc` + `dxm1-open 3.2.2`) | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) | INT8 DXNN v9 (`SpinKvPool`, `S=128`) | - | Decode (tokens/s) / TTFT (ms) | 12.61 / 401.9 | TPOT 79.311 ms, NPU FW 85.623 ms, Wiki KL `0.0440` (beats DEEPX 12.60 / 590.0 ms) | - | 2026-12-16 |
| DEEPX DX-M1 (`dxm1-open 3.2.2`) | [Qwen/Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) | INT8 DXNN v9 + `k=8` outliers (307 graphs, swap) | - | Decode (tokens/s) / TTFT (ms) | 7.94 / 1,434.4 | 3.76 GiB decode, Wiki KL `0.00959` (`0.119x` `Q4_K_M`), `29/33` answer check | - | 2026-12-15 |
| DEEPX DX-M1 (`dxm1-open 3.0.0`) | [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) (22Lx2 Looped) | INT8 DXNN v9 (`fwht256_all`, 109 graphs, 100% NPU) | - | Decode greedy (44 eff. layers, tokens/s) | 4.28 | 3.42 GiB LPDDR5, Wiki KL `0.01291` (`0.191x` `Q4_K_M`), `31/33` answer check vs `Q4_K_M` `30/33` | - | 2026-12-15 |
| DEEPX DX-M1 (stock `v2.7.0`, open runtime) | [kakaocorp/kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) (Text+Vision+Audio) | INT8 DXNN v9 (`fwht128`, 431 graphs, 100% NPU) | - | Decode (tokens/s) / TTFT (ms) | 19.12 / 840.68 | 1.21 GiB decode, Wiki KL `0.00564` (`0.122x` `Q4_K_M`), Audio cos `0.99925` (`0.00%` WER) | - | 2026-12-14 |
| DEEPX DX-M1 (`dxm1-open 3.2.2`) | [Whisper large-v3](https://huggingface.co/Xylolabs/whisper-large-v3-DEEPX) / [turbo](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-DEEPX) / [SenseVoiceSmall](https://huggingface.co/Xylolabs/SenseVoiceSmall-DEEPX) | INT8 DXNN v9 (11/11 Speech suite) | - | 11.065 s transcribe (s) / RTF | 4.50 / 2.92 / 0.159 (0.407 / 0.264 / 0.014) | Exact FP32 tokens, 100-500 clip WER parity, 11/11 faster than DEEPX v0.4.3 (`1.05-1.16x`) | - | 2026-12-15 |
| DEEPX DX-M1 (`dxm1-open 3.0.0`) | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-DEEPX) | INT8 DXNN v9 (319 graphs incl. NPU Conv2d) | - | E2E ASR real-time factor / decode (tokens/s) | 0.1710 / 35.47 | 1.16 GiB LPDDR5, 36/36 exact tokens (`0.00%` WER) | - | 2026-12-14 |
| DEEPX DX-M1 (stock `v2.7.0`, open runtime) | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-DEEPX) | INT8 DXNN v9 (112 `S=16` graphs, 100% NPU) | - | 128-token encode (ms / tokens/s) | 427.44 / 299.5 | 424.7 MiB LPDDR5, 100.8 ms NPU FW, cos 0.996603 (`8/8` retrieval) | - | 2026-12-14 |
| DEEPX DX-M1 (`dxm1-open 3.0.0`) | [MobileNetV2](https://huggingface.co/Xylolabs/MobileNetV2-DEEPX) / [ResNet-50](https://huggingface.co/Xylolabs/ResNet-50-DEEPX) / [YOLO11n](https://huggingface.co/Xylolabs/YOLO11n-DEEPX) | INT8 DXNN v9 (100% NPU) | - | Single-stream (FPS) | 1,234.32 / 464.04 / 96.03 | bit-exact vs stock DX-RT (1.25x / 1.12x / 1.30x) | - | 2026-12-14 |
| DEEPX DX-M1 (`dxm1-open 3.0.0`) | [openpilot](https://huggingface.co/Xylolabs/openpilot-DEEPX) Springbock / Super Leicht 2 | INT8 DXNN v9 (100% NPU) | - | Single-stream (FPS) | 95.64 / 98.46 | EV6 cos 0.997109 / 0.991424, bit-exact (1.20x / 1.24x) | - | 2026-12-14 |
| Mobilint MLA100 (`aries-open` `fw 1.2.8`) | `Qwen2.5-0.5B-Instruct` / `Llama-3.2-1B-Instruct` / `Qwen3-1.7B` | MXQv8 (`global8`, pure-Rust runtime) | - | Decode (tokens/s) | 137.84 / 72.18 / 47.48 | TTFT 10.72 / 18.06 / 26.59 ms, 1.59-3.43 GiB DDR | - | 2026-12-16 |
| Mobilint MLA100 (`aries-open` `fw 1.2.8`) | `Llama-3.1-8B-Instruct` | MXQv8 (`global8`, Bank 0+1) | - | Decode (tokens/s) / TTFT (ms) | 13.92 / 87.83 | 7.37 GiB DDR across 2 banks | - | 2026-12-16 |
| Mobilint MLA100 (`aries-open` `fw 1.2.8`) | `Qwen3-VL-2B-Instruct` / `Qwen2-VL-2B-Instruct` (E2E VLMs) | MXQv8 (`global8`, Vision + Text) | - | Decode (tokens/s) / Vision (ms) | 21.74 / 128.87 (18.62 / 99.81) | 234 / 64 vision tokens, TTFT 339.54 / 189.97 ms | - | 2026-12-16 |
| Mobilint MLA100 (`aries-open` `fw 1.2.8`) | `Qwen3-ASR-1.7B` (E2E ASR, EN / KO) | MXQv8 (`global8`, Audio + Text) | - | Decode (tokens/s) / Encoder (ms) | 17.46 / 33.14 (17.45 / 62.48) | Exact EN/KO transcripts, TTFT 69.16 / 92.71 ms | - | 2026-12-16 |
| Mobilint MLA100 (`aries-open` + `mxcc`, `fw 1.2.8`) | [`gemma-4-E2B`](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) / [`E4B`](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) / [`12B-it`](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) (`mxcc` text decoders) | W8A8 (4-core `Single`, MXQP v2) | - | Decode `tg128` (tok/s) | 17.21 / 9.71 / 4.44 | 21.86 / 23.02 / 24.14 W (1.27 / 2.37 / 5.44 J/tok); KL `0.24x` / `0.63x` / `0.74x` `Q4_K_M`, `8/8` QA each | - | 2026-12-17 |
| Mobilint MLA100 (`aries-open` + `mxcc`, `fw 1.2.8`) | [`skt/A.X-3.1-Light`](https://huggingface.co/Xylolabs/A.X-3.1-Light-Mobilint-ARIES) (7.26B, `mxcc`-compiled) | W4A8 + W8 head (4-core) / W8A8 (8-core) fused + `--mmap-imem` | - | Decode KO / EN (tokens/s) | 14.70 / 14.69 (W8A8: 8.36 / 8.37) | 3.42 / 6.44 GiB DDR, 2/4/8-core scaling 14.08 / 14.70 / 14.51 | - | 2026-12-16 |
| Mobilint MLA100 (`aries-open` `fw 1.2.8`) | `MobileNetV2` / `EfficientNet-B0` / `ResNet-50` / `AlexNet` | INT8 MXQ (`single` / `global8`) | - | Throughput (FPS) | 9,834.1 / 4,230.7 / 1,976.2 / 1,027.5 (`global8`: 2,832.2 / 1,063.9 / 862.0 / 680.8) | 200/200 bit-exact vs `qbruntime 1.6.0` (92.6-100.4% parity) | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`SmolLM2-135M-Instruct`](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-QC) / [`Qwen2.5-0.5B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-QC) | `W8A16 + UINT8 KV` | - | tg32 / pp128 (tok/s) | 57.40 / 527.43 (25.54 / 455.18) | 130 / 169 MB RSS, 47.3-48.0 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`MiniCPM5-1B`](https://huggingface.co/Xylolabs/MiniCPM5-1B-QC) / [`LFM2.5-1.2B-Instruct`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-QC) | `W4A16 + UINT8 KV + W8 head` | - | tg32 / pp128 (tok/s) | 22.04 / 611.27 (20.54 / 475.40) | 176 / 130 MB RSS, 51.5-59.8 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`DeepSeek-R1-Distill-Qwen-1.5B`](https://huggingface.co/Xylolabs/DeepSeek-R1-Distill-Qwen-1.5B-QC) / [`LFM3-1.7B`](https://huggingface.co/Xylolabs/LFM3-1.7B-QC) | `W4A16 + UINT8 KV + W8 head` | - | tg32 / pp128 (tok/s) | 14.81 / 306.75 (10.51 / 227.44) | 167 / 244 MB RSS, 52.7-59.0 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`SmolLM3-3B`](https://huggingface.co/Xylolabs/SmolLM3-3B-QC) / [`Qwen2.5-3B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-3B-Instruct-QC) | `W4A16 + UINT8 KV + W8 head` | - | tg32 / pp128 (tok/s) | 8.48 / 179.60 (8.31 / 285.62) | 243 / 170 MB RSS, 53.5-54.6 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`gemma-4-E2B-it`](https://huggingface.co/Xylolabs/gemma-4-E2B-it-QC) (35L Hybrid + PLE) | `W4A16 + INT8 PLE + UINT8 KV` | - | tg32 / pp128 (tok/s) | 7.52 / 218.46 | 488 MB RSS, 53.6 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`LFM2-350M`](https://huggingface.co/Xylolabs/LFM2-350M-QC) / [`LFM2-700M`](https://huggingface.co/Xylolabs/LFM2-700M-QC) / [`LFM2.5-1.2B-JP`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-JP-QC) | `W4A16 + UINT8 KV + W8 head` | - | tg32 / pp128 (tok/s) | 44.01 / 999.33 (27.28 / 649.66, 19.75 / 440.92) | 126-130 MB RSS, 56.2-58.6 C | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`Qwen3-VL-2B-Thinking`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Thinking-QC) (Vision + 28L Text) | `Vision W8A16` + `W4A16` | - | tg32 / pp128 (tok/s) | 8.06 / 197.35 | Vision 715.8 ms, 265 MB RSS, 54.3 C | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`Phi-4-mini-instruct`](https://huggingface.co/Xylolabs/Phi-4-mini-instruct-QC) (32L) / [`Falcon3-3B-Instruct`](https://huggingface.co/Xylolabs/Falcon3-3B-Instruct-QC) (22L) | `W4A16 + UINT8 KV` | - | tg32 / pp128 (tok/s) | 5.99 / 122.77 (5.86 / 212.83) | 258 / 196 MB RSS, 52.4-56.2 C | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`LFM2-2.6B`](https://huggingface.co/Xylolabs/LFM2-2.6B-QC) (30L) / [`granite-3.3-2b-instruct`](https://huggingface.co/Xylolabs/granite-3.3-2b-instruct-QC) (40L) | `W4A16 + UINT8 KV` | - | tg32 / pp128 (tok/s) | 9.70 / 236.27 (9.08 / 127.12) | 131 / 141 MB RSS, 50.8-51.9 C | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`regnet-y-008`](https://huggingface.co/Xylolabs/regnet-y-008-QC) / [`resnet-18`](https://huggingface.co/Xylolabs/resnet-18-QC) / [`efficientnet-b0`](https://huggingface.co/Xylolabs/efficientnet-b0-QC) | `W8A8` / `W8A16` | - | Single-stream (FPS) | 975.32 / 637.52 / 319.53 | cos 0.9950-0.9982 vs FP32, 50.4-52.7 C | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`distil-large-v3`](https://huggingface.co/Xylolabs/distil-large-v3-QC) / [`distil-large-v3.5`](https://huggingface.co/Xylolabs/distil-large-v3.5-QC) / [`distil-medium.en`](https://huggingface.co/Xylolabs/distil-medium.en-QC) | `W8A16` (`UINT16` KV) | - | Decode (tokens/s) / RTF | 46.33 (0.208) / 46.53 (0.216) / 59.84 (0.107) | Exact EN clips, 156-163 MB RSS, 50.4-54.7 C | - | 2026-12-16 |
| QCS6490 DragonWing (HTP v68) | [`Qwen3-VL-2B-Instruct`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Instruct-QC) (Vision + 28L Text) | `Vision W8A16` + `W4A16` | - | tg32 / pp128 (tok/s) | 7.19 / 186.58 | Vision 710.2 ms, 265 MB RSS, 48.4 C | - | 2026-12-14 |
| QCS6490 DragonWing (HTP v68) | [`kanana-2-o-1.3b`](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC) (32L Text) / [`Llama-3.2-3B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-QC) | `W4A16 + UINT8 KV + W8 head` | - | tg32 / pp128 (tok/s) | 6.95 / 130.54 (5.73 / 139.48) | 230 / 263 MB RSS, 50.8-52.0 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`Nanbeige4.3-3B`](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QC) (22Lx2 Looped) | `W4A16 + UINT8 KV + W8 head` | - | tg32 / pp128 (tok/s) | 2.84 / 58.38 | 426 MB RSS, 58.3 C | - | 2026-12-13 |
| QCS6490 DragonWing (HTP v68) | [`openpilot`](https://huggingface.co/Xylolabs/openpilot-QC) Springbock / Super Leicht 2 | `W8A16` (`W8A8`) | - | Single-stream (FPS) | 114.25 / 168.73 (157.50 / 287.99) | EV6 cos 0.999612 / 0.999370, 44.2-46.9 C | - | 2026-12-14 |
| QCS6490 DragonWing (HTP v68) | [`SenseVoiceSmall`](https://huggingface.co/Xylolabs/SenseVoiceSmall-QC) / [`whisper-large-v3`](https://huggingface.co/Xylolabs/whisper-large-v3-QC) / [`turbo`](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-QC) | `W8A16` (`UINT16` KV) | - | Decode (tokens/s) / RTF | 93.4 ms (0.013) / 3.79 (0.580) / 18.22 (0.246) | 5-lang / char-exact FP32, 47.7-51.9 C | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`Qwen3-ASR-0.6B`](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-QC) / [`Qwen3-ASR-1.7B`](https://huggingface.co/Xylolabs/Qwen3-ASR-1.7B-QC) | `W8A16 + UINT8 KV` | - | Decode (tokens/s) / RTF | 17.28 (0.258) / 7.92 (0.441) | 153.5 / 204.2 ms enc, 191 / 207 MB RSS | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`Depth-Anything-V2-Small`](https://huggingface.co/Xylolabs/Depth-Anything-V2-Small-QC) / [`Base`](https://huggingface.co/Xylolabs/Depth-Anything-V2-Base-QC) / [`Large`](https://huggingface.co/Xylolabs/Depth-Anything-V2-Large-QC) (`518x518`) | `W8A16` | - | Latency (ms) / FPS | 301.2 / 717.1 / 2,100.6 (3.32 / 1.39 / 0.48 FPS) | Pearson r 0.9995 / 0.9990 / 0.9999 vs FP32 | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | [`all-MiniLM-L6-v2`](https://huggingface.co/Xylolabs/all-MiniLM-L6-v2-QC) / [`bge-m3`](https://huggingface.co/Xylolabs/bge-m3-QC) / [`snowflake-arctic-embed-l-v2.0`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-l-v2.0-QC) | `W8A16` (`seq=256`) | - | Latency (ms) / throughput | 18.2 / 218.5 / 226.6 (55.1 / 4.58 / 4.41 emb/s) | cos 0.948 / 0.999 / 0.987 vs FP32 | - | 2026-12-15 |
| QCS6490 DragonWing (HTP v68) | `kanana-2-o-1.3b` Audio Tower v2 | `W8A16` | - | Audio RTF (5.12 s) | 0.0125 | 63.9 ms (cos 0.9907, 48.9 C) | - | 2026-12-13 |
| QCS6490 DragonWing (HTP v68) | `kanana-2-o-1.3b` Vision Tower v2 | `W8A16` | - | Latency (ms, 384x384) | 748.3 | cos 0.9860 vs FP32 (48.9 C) | - | 2026-12-13 |
| QCS6490 DragonWing (Kryo 4 big) | SenseVoice-Small | INT8 (`sherpa-onnx`) | - | ASR RTF (Korean) | 0.046 | 69 C (CER 8.9%, 79 ms) | - | 2026-10-04 |
| QCS6490 DragonWing (Kryo 4 big) | `kanana-2-o-1.3b` | GGUF `Q4_K_M` (`b13171`) | - | pp128 / tg32 (tok/s) | 86.38 / 19.71 | 4 big Cortex-A78 cores | - | 2026-12-13 |

## openpilot on DEEPX DX-M1

| Task | Model Codename |
|---|---|
| Driving | Springbock, Crumbly Cheddar, Smoked Cheddar, Fairy Tale, Light-speed 2, Flip Flop, MD v3, Mountain Dew, Cinque v3 |
| Driver monitoring | Super Leicht 2, Super Leicht, Le Mans GT3 |

[DX-M1 measurements](docs/deepx-dx-m1.md) include latency, throughput, memory and held-out Kia EV6 accuracy for each distinct binary.

## Quantization-grid simulation (MuJoCo EGL)

Closed-loop MuJoCo 3.3.1 EGL simulation using TT-NN `bfloat4_b` / `bfloat8_b` weight grids (150 paired episodes/arm: 100 LIBERO-Spatial + 50 LIBERO-10; not executed on Blackhole silicon). The 146/150 vs 143/150 difference is within noise (`McNemar p = 0.4531`), indicating BF16 parity; full 9-arm table in [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md#robotics-policy-quantization-grid-simulation-gr00t-n17-3b-mujoco-libero).

| Model | Precision arm | Success (%) | Episodes | 95% Wilson CI (%) | McNemar p vs BF16 | Date |
| --- | --- | ---: | --- | --- | ---: | --- |
| GR00T-N1.7-LIBERO | BF16 reference | 95.33 | 143/150 | 90.68 to 97.72 | reference | 2026-12-13 |
| GR00T-N1.7-LIBERO | Uniform `bfloat8_b` (RTN) | 95.33 | 143/150 | 90.68 to 97.72 | 1.0000 | 2026-12-13 |
| GR00T-N1.7-LIBERO | Uniform `bfloat4_b` (native GPTQ+CD) | 97.33 | 146/150 | 93.34 to 98.96 | 0.4531 | 2026-12-13 |

## Links

- Methodology, power scopes, glossary, hardware specs: [docs/methodology.md](docs/methodology.md)
- Tenstorrent stack: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), [oTensix](https://github.com/XylolabsInc/oTensix)
- DEEPX NPU (DX-M1): [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot), [DEEPX NPU collection (40 repos)](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5)
- Mobilint NPU (MLA100 / ARIES): [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite), [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), [gemma-4-E2B-it-Mobilint-ARIES](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES), [gemma-4-E4B-it-Mobilint-ARIES](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES), [gemma-4-12B-it-Mobilint-ARIES](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES), [A.X-3.1-Light-Mobilint-ARIES](https://huggingface.co/Xylolabs/A.X-3.1-Light-Mobilint-ARIES)
- Qualcomm Hexagon NPU (QCS6490 DragonWing): [gemma-4-E2B-it-QC](https://huggingface.co/Xylolabs/gemma-4-E2B-it-QC), [kanana-2-o-1.3b-QC](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC), [Nanbeige4.3-3B-QC](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QC), [openpilot-QC](https://huggingface.co/Xylolabs/openpilot-QC), [SenseVoiceSmall-QC](https://huggingface.co/Xylolabs/SenseVoiceSmall-QC), [QC NPU collection (251 repos)](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87)
- Models: [huggingface.co/Xylolabs](https://huggingface.co/Xylolabs)
- License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
