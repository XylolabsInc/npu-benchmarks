<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Our stacks vs the vendor stacks

Each row runs the same model on the same card twice. The "Changed" column says which of the vendor's parts (compiler, runtime, driver) ours replaced on the second side; the Tenstorrent rows compare TT-NN's ops with our kernels in our own runner. Where the compiler or build changed, the compiled files differ. Rows whose two sides ran on different hosts stay out of the charts and are listed in [stock-vs-ours.csv](../data/stock-vs-ours.csv) with a `like_for_like` flag.

The DEEPX DX-M1 card sits in an x86 host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic. DEEPX DX-M1 links at PCIe 3.0 x4 (8 GT/s).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/stock-vs-ours-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/stock-vs-ours-summary-light.png">
  <img alt="Ratio of our stack to the vendor stack for every charted model on DEEPX DX-M1, QCS6490 DragonWing and Tenstorrent Blackhole" src="../assets/charts/stock-vs-ours-summary-light.png" width="100%">
</picture>

## DEEPX DX-M1

DEEPX side: DX-COM 2.5.1 graphs or DEEPX's public Q-Lite DXNNs, on DX-RT (3.5.x where recorded) except in the compiler-only rows, which use our runtime on both sides. Firmware 2.7.6 on both sides. The 1-stream and LLM same-DXNN rows ran DX-RT on DEEPX's 2.7.0 driver and our runtime on `dxm1-open 3.0.0`, and the outputs matched bit for bit. The 3-core rows ran DX-RT 3.5.1 `dxrun -t 5 -b` on DEEPX's public Q-Lite DXNNs against our builds (the same DXNN on both sides for openpilot), both on our `dxm1-open 3.2.2` driver, alternating sides from a cool start (`<= 70 C`, 1,000 MHz).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/stock-vs-ours-dx-m1-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/stock-vs-ours-dx-m1-light.png">
  <img alt="DEEPX DX-M1: DEEPX stack vs our stack, vision, openpilot and LLM decode" src="../assets/charts/stock-vs-ours-dx-m1-light.png" width="100%">
</picture>

| Model | Workload | Changed | DEEPX | Ours | Ours / DEEPX | Quality, DEEPX / ours |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ResNet-50 | 3 cores, FPS | compiler + runtime (`dxcc cnn`) | 1,048.3 to 1,077.0 | 1,159.9 to 1,163.4 | 1.08 to 1.11x | ImageNet top-1 81.06 / 81.14 |
| MobileNetV2 | 3 cores, FPS | compiler + runtime (`dxcc cnn`) | 3,479.4 to 3,488.5 | 4,001.4 to 4,002.1 | 1.15x | ImageNet top-1 72.64 / 73.28 |
| YOLOv8n | 3 cores, FPS | own DX-COM build (split class head) + runtime | 458.14 | 506.02 | 1.10x | COCO-500 mAP 40.01 / 39.92 |
| YOLO11n | 3 cores, FPS | own DX-COM build + runtime | 420.90 | 432.86 | 1.03x | COCO-500 mAP 41.97 / 41.90 |
| YOLOv8s | 3 cores, FPS | own DX-COM build + runtime | 364.15 | 365.06 | 1.00x | COCO-500 mAP 47.99 / 48.33 |
| YOLO11s | 3 cores, FPS | own DX-COM build + runtime | 257.46 | 256.10 | 0.99x | - |
| YOLOv5n | 3 cores, FPS | own DX-COM build + runtime | 361.59 | 317.13 | 0.88x | COCO-500 mAP 31.43 / 31.30 |
| openpilot Springbock | 1 stream, FPS | driver + runtime, same DXNN | 79.48 | 95.64 | 1.20x | bit-exact, 30 frames |
| openpilot Super Leicht 2 | 1 stream, FPS | driver + runtime, same DXNN | 79.55 | 98.46 | 1.24x | bit-exact, 30 frames |
| openpilot Springbock | 3 cores, FPS | runtime, same DXNN | 243.00 to 243.19 | 242.18 to 242.38 | 1.00x | same outputs as a synchronous run |
| openpilot v0.11.2 | 3 cores, FPS | runtime, same DXNN | 335.35 to 336.47 | 336.76 to 336.92 | 1.00x | same outputs as a synchronous run |
| ResNet-50 | 1 stream, FPS | driver + runtime, same DXNN | 415.72 | 464.05 | 1.12x | bit-exact, 40 frames |
| MobileNetV2 | 1 stream, FPS | driver + runtime, same DXNN | 987.04 | 1,234.32 | 1.25x | bit-exact, 40 frames |
| SmolLM2-135M-Instruct | decode, tok/s | driver + runtime, same DXNN | 35.94 | 63.69 | 1.77x | bit-exact logits |
| Qwen3-0.6B | decode, tok/s | driver + runtime, same DXNN | 23.51 | 36.36 | 1.55x | bit-exact logits |
| LFM3-1.7B | decode, tok/s | driver + runtime, same DXNN | 12.45 | 17.75 | 1.43x | bit-exact logits, 8/8 greedy outputs |
| LFM3-1.7B | load 114 graphs, ms | driver + runtime, same DXNN | 2,728.3 | 1,011.1 | 2.70x | - |
| Qwen3-0.6B | decode 128 tokens, tok/s | compiler only (fused `dxcc` graphs) | 35.8 | 39.4 | 1.10x | Wiki KL 0.0446 / 0.0138 |
| LFM3-1.7B | decode 128 tokens, tok/s | compiler only (fused `dxcc` graphs) | 17.9 | 19.5 | 1.09x | Wiki KL 0.0488 / 0.0180 |
| LFM3-1.7B layer-5 FFN | 128-row prefill block, 1 core, ms | compiler only (`dxcc ffn2`) | 4.80 | 10.77 | 0.45x | min row cosine 0.99954 |

openpilot gains only in single-stream use, where host work between requests matters: with three cores busy the NPU is the limit and both runtimes reach the same rate. Those two rows send inputs already in NPU layout. The 3-core ranges are two alternating rounds (three for openpilot); the charts pair our slower round with DEEPX's faster one. On the 1-stream rows the DEEPX side is DX-RT's Python binding on DEEPX's 2.7.0 driver and ours is C++ on our 3.0.0 driver; our C++ runtime on DEEPX's own driver already gives 1.05x to 1.22x on the same four files, and the rest comes from the driver's execution path. The openpilot Springbock binary is the Crumbly Cheddar graph, which Scarab also ships with a 2-byte metadata change. YOLO11n's 1-stream timing is withdrawn because its log entry duplicates Springbock's. YOLOv5n loses because its output copy is limited by DRAM contention on our path. DX-M1 power was not measured on either side.

Against DEEPX's own published figures for its DX-M1 LLM Software v0.4.3 (measured on an Intel Core Ultra 7 265K host), our stack decodes 21 LLMs at 1.00x to 1.10x, reaches the first token 1.01x to 1.98x sooner on 17 of the 19 with a published TTFT, and transcribes 11 speech models 1.05x to 1.17x faster. Qwen3-VL-4B and Gemma-4-E4B take 11 to 13 times longer to the first token (9,959 and 11,894 ms against 751 and 1,093 ms). These rows are in the CSV and the [DX-M1 report](deepx-dx-m1.md), but the host, prompts and clips differ, so they are not charted.

## QCS6490 DragonWing

Same board (performance governor), same runtime on both sides (ONNX Runtime 1.32.0 with `onnxruntime-qnn` 2.9.0 / QNN 2.53.0, `burst`, CPU fallback off), one fixed 30 s log-mel window, encoder only, 3 rounds in rotating order of 1 warm-up and 10 calls:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/stock-vs-ours-qcs6490-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/stock-vs-ours-qcs6490-light.png">
  <img alt="QCS6490 DragonWing: Qualcomm AI Hub Whisper-large-v3-turbo encoder vs ours, latency" src="../assets/charts/stock-vs-ours-qcs6490-light.png" width="100%">
</picture>

| Build | Encoder latency (ms) | Mean cross-attention K/V cosine vs FP32 (full window / speech frames) |
| --- | ---: | --- |
| Qualcomm AI Hub `whisper_large_v3_turbo_quantized` w8a16 (v0.63.0, QAIRT 2.50.0 context) | 1,293.0 | 0.908 / 0.988 |
| [whisper-large-v3-turbo-QC](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-QC) W8A16, two encoder shards | 1,484.6 | 0.964 / 0.994 |

Qualcomm's build is 1.15x faster; ours tracks FP32 more closely, mostly on the zero-padded silence frames where the AI Hub encoder's uint8 K/V outputs lose the most. Our encoder is split into two shards with a float32 hand-off between them and returns 61 MB of float32 K/V against 15 MB of uint8, which accounts for part of the gap. Our 2026-12-14 encoder took 5,473.4 ms in the same session: it ran LayerNorm and GELU as chains of smaller operations, and the 2026-12-22 build uses the native ones. With the same decoder (ours from 2026-12-14), the AI Hub encoder made 152 word errors and our new one 171 on 4,347 LibriSpeech words, and 246 against 240 character errors on 4,643 Korean FLEURS characters. With our recalibrated decoder, our released pair makes 104 and 145.

For openpilot, Qualcomm's default ONNX Runtime QNN flow (`qnn_preprocess_model`, default QDQ config, then the QNN execution provider) does not run Springbock on the HTP: it rejects 18 (W8A8) or 28 (W8A16) node units and the session fails. The [openpilot-QC](https://huggingface.co/Xylolabs/openpilot-QC) graphs run because their export rewrites those ops first.

## Tenstorrent Blackhole

No run of Tenstorrent's own model stack (tt-transformers demos or vLLM) on our QuietBox exists yet. What we have measured is our runner with TT-NN's ops against the same runner with our kernels (`--kernels`), on the same chips, traced decode, batch 1:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/stock-vs-ours-blackhole-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/stock-vs-ours-blackhole-light.png">
  <img alt="Tenstorrent Blackhole: tensix-runner decode with TT-NN ops vs with tensix-kernels" src="../assets/charts/stock-vs-ours-blackhole-light.png" width="100%">
</picture>

| Model | Chips, TDP, weights | TT-NN ops / ours (tok/s) | Ratio | Energy, TT-NN ops / ours (J/token) |
| --- | --- | ---: | ---: | ---: |
| Gemma-4-31B | 4, 125 W, bfp4 | 15.86 / 35.65 | 2.25x | 13.963 / 7.010 |
| Llama-3.1-8B | 1, 125 W, bfp4 | 32.6 / 56.96 | 1.75x | 1.92 / 1.279 |
| Gemma-4-31B | 1, 125 W, bfp4 | 9.8 / 14.26 | 1.46x | 7.34 / 5.199 |
| LFM3-1.7B | 1, 180 W, bfp4 | 69.13 / 96.71 | 1.40x | 0.613 / 0.487 |
| LFM3-1.7B | 1, 180 W, bfp8 | 68.55 / 85.81 | 1.25x | 0.709 / 0.559 |
| LFM3-Omni-2B | 1, 180 W, bfp8 | 68.51 / 77.92 | 1.14x | 0.674 / 0.623 |

## Not measured yet

Vendor-stack runs filed but not run yet:

- DEEPX DX-M1: DX-RT's C++ API on the openpilot and vision DXNNs, and DX-COM builds of Whisper-large-v3, Gemma 4 and Qwen3.5 under DX-RT on this host.
- QCS6490 DragonWing: Genie builds of Llama-3.2-1B and Qwen3 next to our ports.
- Tenstorrent Blackhole: tt-transformers Llama-3.1-8B, Qwen3-32B and Mistral-7B at batch 1 next to our runner.

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
