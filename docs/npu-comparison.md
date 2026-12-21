<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# NPU-only model-by-model comparison

Side-by-side results collected by Xylolabs across four dedicated NPU platforms: Tenstorrent Blackhole p300c (1 chip), Mobilint MLA100 (ARIES, `fw 1.2.8`, batch 1), DEEPX DX-M1 (`dxm1-open 3.0.0` / `3.2.2`, INT8 DXNN v9), and QCS6490 DragonWing (Hexagon HTP v68 NPU only; Kryo CPU rows excluded). Every LLM/VLM decode row uses batch size 1 with multi-token prediction off.

Machine-readable CSVs: [tenstorrent-blackhole-llm.csv](../data/tenstorrent-blackhole-llm.csv), [tenstorrent-blackhole-tasks.csv](../data/tenstorrent-blackhole-tasks.csv), [mobilint-mla100.csv](../data/mobilint-mla100.csv), [deepx-dx-m1-open-runtime.csv](../data/deepx-dx-m1-open-runtime.csv), and [qualcomm-qcs6490.csv](../data/qualcomm-qcs6490.csv). Chart generator: [scripts/render_charts.py](../scripts/render_charts.py).

## All 4 dedicated NPUs: LLM and VLM decode by model

Measurement conditions: Blackhole p300c reports single-chip traced `--kernels` `tg128 @ d0` (two-chip TP2 reaches `109.8` on `Qwen3-8B` and `83.8` on `Llama-3.1-8B-Instruct`; four-chip TP4 reaches `106.0` on `Llama-3.1-8B-Instruct`); DEEPX DX-M1 reports `dxcc` / `dxm1-open` INT8 decode; QCS6490 DragonWing reports Hexagon HTP v68 `tg32` (`W4A16` / `W8A16`, `disable_cpu_ep_fallback=1`).

| Model | Overlap | Blackhole p300c (1c) | Mobilint MLA100 (b1) | DEEPX DX-M1 | QCS6490 DragonWing (HTP) |
| --- | :---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 3 NPUs | 279.5 | - | 31.1 | 14.5 |
| Qwen2.5-0.5B-Instruct | 3 NPUs | 238.6 | - | 61.8 | 25.5 |
| Qwen3-1.7B | 3 NPUs | 178.0 | - | 22.1 | 6.7 |
| Qwen3-VL-2B-Instruct | 3 NPUs | 165.9 | - | 21.9 | 7.2 |
| Llama-3.2-3B-Instruct | 3 NPUs | 155.0 | - | 12.6 | 5.7 |
| SmolLM2-135M-Instruct | 3 NPUs | 301.4 | - | 63.7 | 57.4 |
| MiniCPM5-1B | 3 NPUs | 280.2 | - | 38.5 | 22.0 |
| Qwen3-0.6B | 2 NPUs | 285.5 | - | 46.4 | - |
| MiniCPM5-2B | 3 NPUs | 151.5 | - | 16.6 | 10.5 |
| Qwen2.5-1.5B-Instruct | 2 NPUs | 135.8 | - | 24.2 | - |
| Qwen3-4B | 2 NPUs | 113.8 | - | 7.9 | - |
| Gemma-4-E2B-it | 4 NPUs | 90.0 | 21.2 | 15.8 | 7.5 |
| Gemma-4-E4B-it | 4 NPUs | 57.0 | 12.3 | 9.4 | 3.3 |
| LFM3-1.7B | 3 NPUs | 97.8 | - | 22.3 | 10.5 |
| Qwen2.5-3B-Instruct | 2 NPUs | 88.2 | - | - | 7.2 |
| Nanbeige4.3-3B (44L) | 3 NPUs | 67.0 | - | 4.3 | 2.8 |
| Qwen3.5-0.8B | 2 NPUs | 225.6 | - | 43.6 | - |
| Qwen3.5-2B | 2 NPUs | 158.6 | - | 20.3 | - |
| Qwen3-VL-4B-Instruct | 1 NPU | 98.0 | - | - | - |
| Qwen3-8B | 1 NPU | 68.9 | - | - | - |
| Qwen3-VL-8B-Instruct | 1 NPU | 64.0 | - | - | - |
| Llama-3.1-8B-Instruct | 1 NPU | 60.7 | - | - | - |
| Qwen2.5-7B-Instruct | 1 NPU | 57.3 | - | - | - |
| Gemma-4-12B-it | 2 NPUs | 45.5 | 5.6 | - | - |

## Edge NPU-only decode by model

Linear-scale comparison across the three edge NPUs (`Mobilint MLA100` 16 GiB LPDDR4X, `DEEPX DX-M1` 4 GiB LPDDR5, and `QCS6490 DragonWing` Hexagon HTP v68) across 22 shared LLM, VLM, and ASR decoder models (batch 1, MTP off).

| Model | Mobilint MLA100 (b1) | DEEPX DX-M1 | QCS6490 DragonWing (HTP) |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | - | 61.8 | 25.5 |
| Llama-3.2-1B-Instruct | - | 31.1 | 14.5 |
| Qwen3-0.6B | - | 46.4 | - |
| SmolLM2-135M-Instruct | - | 63.7 | 57.4 |
| Qwen2.5-1.5B-Instruct | - | 24.2 | - |
| Qwen3-1.7B | - | 22.1 | 6.7 |
| MiniCPM5-1B | - | 38.5 | 22.0 |
| Qwen3-ASR-0.6B (Dec) | - | 35.5 | 17.3 |
| LFM2.5-1.2B-Instruct | - | 33.2 | 20.5 |
| LFM2.5-1.2B-Thinking | - | 33.3 | 19.3 |
| Qwen2.5-3B-Instruct | - | - | 7.2 |
| Llama-3.2-3B-Instruct | - | 12.6 | 5.7 |
| Qwen3-4B | - | 7.9 | - |
| LFM3-1.7B | - | 22.3 | 10.5 |
| Qwen3-VL-2B-Instruct | - | 21.9 | 7.2 |
| Kanana-2-o-1.3B | - | 19.1 | 7.0 |
| Qwen3-ASR-1.7B (Dec) | - | - | 7.9 |
| MiniCPM5-2B | - | 16.6 | 10.5 |
| Gemma-4-E2B-it | 21.2 | 15.8 | 7.5 |
| Gemma-4-E4B-it | 12.3 | 9.4 | 3.3 |
| LFM2.5-2.6B | - | 15.0 | 9.6 |
| Nanbeige4.3-3B (44L) | - | 4.3 | 2.8 |

## Vision, driving, and speech recognition by model

### Vision and openpilot (synchronous 1-in-flight, batch 1, FPS)

Blackhole `MobileNetV2` (`bf16`, `PCC 0.9985`), `ResNet-50` (`bfp8/bf16 LoFi`, `PCC 0.9940`, top-1 exact), and `YOLO11n` (`640x640`, `bf16 HiFi2`, `min PCC 0.9998` across all three detection heads) report full synchronous batch-1 E2E (`H2D + trace + D2H`, `39.8-47.1 W`; on-device traced sync reaches `614.2`, `518.6`, and `205.9` FPS). Blackhole `openpilot` cells (*) run the same checkpoints (`Super Leicht 2`, 201 nodes; `Crumbly Cheddar`, which has the `Springbock` weights, 440 nodes) through the `bf16x2` Python eager ONNX-node interpreter: one TT-NN dispatch or more per node, no trace capture, host round trips for ops without a device path, `1000 / median` over 25 warm frames (`min PCC 0.999999996` / `0.999999648` vs FP32). They are host-dispatch-bound and not comparable with the compiled INT8 / W8A8 graphs on DEEPX DX-M1 and QCS6490 DragonWing. QCS6490 cells use the published `openpilot-QC` W8A8 binaries on board 1 (median of 3 interleaved rounds, float32 I/O). The MLA100 openpilot packs keep depthwise convolutions and normalizations on the host CPU, so they are left out of this table; they run Super Leicht 2 at 12.2 FPS and the Springbock weights at 7.6 FPS ([MLA100 report](mobilint-mla100.md)).

| Model | Input | Blackhole p300c (1c) | Mobilint MLA100 (1-in-flight) | DEEPX DX-M1 | QCS6490 DragonWing (HTP W8A8) |
| --- | --- | ---: | ---: | ---: | ---: |
| MobileNetV2 | 224x224 | 344.5 | - | 1,234.3 | 678.3 |
| ResNet-50 | 224x224 | 315.1 | - | 464.0 | 346.7 |
| YOLO11n | 640x640 | 165.4 | - | - | 68.7 |
| openpilot Super Leicht 2* | Driver monitoring | 34.8 | - | 98.5 | 482.6 |
| openpilot Springbock* | Driving (supercombo) | 13.5 | - | 95.6 | 246.4 |

### Speech recognition (end-to-end RTF, lower is better)

Audio clip durations differ by evaluation suite and must be read with the clip lengths noted: Blackhole p300c uses warm 30 s windows (`traced --kernels`; full 40-clip LibriSpeech `test-clean` `traced --kernels` reaches `0.0136` / `5.50%` WER on `tiny`, `0.0182` / `3.70%` WER on `base`, `0.0377` / `2.54%` WER on `small`, and `0.0707` / `1.80%` WER on `medium`, while eager reaches `0.0239` on `large-v3-turbo` and `0.0779` on `large-v3`), DEEPX DX-M1 uses an 11.065 s LibriSpeech clip (with full 30 s padded Whisper mel windows), and QCS6490 DragonWing uses 30 s Whisper windows (`whisper-medium.en` for medium), 10.44 s SenseVoice, and 10 s Qwen3-ASR clips.

| Model | Blackhole p300c (1c) | DEEPX DX-M1 (3.2.2) | QCS6490 DragonWing (HTP W8A16) |
| --- | ---: | ---: | ---: |
| SenseVoiceSmall (CTC) | - | 0.0144 | 0.0134 |
| Whisper-tiny | 0.0078 | 0.0175 | 0.0222 |
| Whisper-base | 0.0112 | 0.0325 | 0.0416 |
| Whisper-small | 0.0239 | 0.0923 | 0.116 |
| Whisper-medium | 0.0468 | 0.247 | 0.307 |
| Qwen3-ASR-0.6B | - | 0.171 | 0.258 |
| Whisper-large-v3-turbo | 0.0200 | 0.264 | 0.246 |
| Whisper-large-v3 | 0.0723 | 0.407 | 0.580 |

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
