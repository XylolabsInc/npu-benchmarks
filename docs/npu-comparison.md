<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# NPU-only model-by-model comparison

Side-by-side results collected by Xylolabs across four dedicated NPU platforms: Tenstorrent Blackhole p300c (1 chip), Mobilint MLA100 (ARIES, `fw 1.2.8`, batch 1), DEEPX DX-M1 (`dxm1-open 3.0.0` / `3.2.2`, INT8 DXNN v9), and QCS6490 DragonWing (Hexagon HTP v68 NPU only; Kryo CPU rows excluded). Every LLM/VLM decode row uses batch size 1 with multi-token prediction off.

Machine-readable CSVs: [tenstorrent-blackhole-llm.csv](../data/tenstorrent-blackhole-llm.csv), [tenstorrent-blackhole-tasks.csv](../data/tenstorrent-blackhole-tasks.csv), [mobilint-mla100.csv](../data/mobilint-mla100.csv), [mobilint-mla100-official.csv](../data/mobilint-mla100-official.csv), [deepx-dx-m1-open-runtime.csv](../data/deepx-dx-m1-open-runtime.csv), and [qualcomm-qcs6490.csv](../data/qualcomm-qcs6490.csv). Chart generator: [scripts/render_charts.py](../scripts/render_charts.py).

## All 4 dedicated NPUs: LLM and VLM decode by model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-llm-by-model-light.png">
  <img alt="NPU-only LLM and VLM decode throughput by model across all four dedicated NPUs" src="../assets/charts/npu-only-llm-by-model-light.png" width="100%">
</picture>

Measurement conditions: Blackhole p300c reports single-chip traced `--kernels` `tg128 @ d0` (two-chip TP2 reaches `109.8` on `Qwen3-8B` and `83.8` on `Llama-3.1-8B-Instruct`; four-chip TP4 reaches `106.0` on `Llama-3.1-8B-Instruct`); Mobilint MLA100 reports the faster batch-1 result of `aries-open-runtime` (short greedy prompt) and `qbruntime 1.6.0` (`pp128 / tg128`); DEEPX DX-M1 reports `dxcc` / `dxm1-open` INT8 decode; QCS6490 DragonWing reports Hexagon HTP v68 `tg32` (`W4A16` / `W8A16`, `disable_cpu_ep_fallback=1`).

| Model | Overlap | Blackhole p300c (1c) | Mobilint MLA100 (b1) | DEEPX DX-M1 | QCS6490 DragonWing (HTP) |
| --- | :---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 4 NPUs | 279.5 | 72.2 | 31.1 | 14.5 |
| Qwen2.5-0.5B-Instruct | 4 NPUs | 238.6 | 137.8 | 61.8 | 25.5 |
| Qwen3-1.7B | 4 NPUs | 178.0 | 47.5 | 22.1 | 7.0 |
| Qwen3-VL-2B-Instruct | 4 NPUs | 165.9 | 22.1 | 21.9 | 7.2 |
| Llama-3.2-3B-Instruct | 4 NPUs | 155.0 | 29.0 | 12.6 | 5.7 |
| SmolLM2-135M-Instruct | 3 NPUs | 301.4 | - | 63.7 | 57.4 |
| MiniCPM5-1B | 3 NPUs | 280.2 | - | 38.5 | 22.0 |
| Qwen3-0.6B | 3 NPUs | 250.2 | 70.2 | 46.4 | - |
| MiniCPM5-2B | 3 NPUs | 151.5 | - | 16.6 | 10.5 |
| Qwen2.5-1.5B-Instruct | 3 NPUs | 135.8 | 52.9 | 24.2 | - |
| Qwen3-4B | 3 NPUs | 113.8 | 22.6 | 7.9 | - |
| Gemma-4-E2B-it | 4 NPUs | 90.0 | 17.2 | 15.8 | 7.5 |
| LFM3-1.7B | 3 NPUs | 88.6 | - | 22.3 | 10.5 |
| Qwen2.5-3B-Instruct | 3 NPUs | 88.2 | 29.5 | - | 8.3 |
| Nanbeige4.3-3B (44L) | 3 NPUs | 67.0 | - | 4.3 | 2.8 |
| Qwen3.5-0.8B | 2 NPUs | 225.6 | - | 43.6 | - |
| Qwen3.5-2B | 2 NPUs | 158.6 | - | 20.3 | - |
| Qwen3-VL-4B-Instruct | 2 NPUs | 98.0 | 10.5 | - | - |
| Qwen3-8B | 2 NPUs | 68.9 | 13.5 | - | - |
| Qwen3-VL-8B-Instruct | 2 NPUs | 62.7 | 6.9 | - | - |
| Llama-3.1-8B-Instruct | 2 NPUs | 60.7 | 13.9 | - | - |
| Qwen2.5-7B-Instruct | 2 NPUs | 57.3 | 14.8 | - | - |

## Edge NPU-only decode by model

Linear-scale comparison across the three edge NPUs (`Mobilint MLA100` 16 GiB LPDDR4X, `DEEPX DX-M1` 4 GiB LPDDR5, and `QCS6490 DragonWing` Hexagon HTP v68) across 21 shared LLM, VLM, and ASR decoder models (batch 1, MTP off).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-edge-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-edge-llm-by-model-light.png">
  <img alt="Edge NPU-only LLM, VLM, and ASR decode throughput by model" src="../assets/charts/npu-only-edge-llm-by-model-light.png" width="100%">
</picture>

| Model | Mobilint MLA100 (b1) | DEEPX DX-M1 | QCS6490 DragonWing (HTP) |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 137.8 | 61.8 | 25.5 |
| Llama-3.2-1B-Instruct | 72.2 | 31.1 | 14.5 |
| Qwen3-0.6B | 70.2 | 46.4 | - |
| SmolLM2-135M-Instruct | - | 63.7 | 57.4 |
| Qwen2.5-1.5B-Instruct | 52.9 | 24.2 | - |
| Qwen3-1.7B | 47.5 | 22.1 | 7.0 |
| MiniCPM5-1B | - | 38.5 | 22.0 |
| Qwen3-ASR-0.6B (Dec) | - | 35.5 | 17.3 |
| LFM2.5-1.2B-Instruct | - | 33.2 | 20.5 |
| LFM2.5-1.2B-Thinking | - | 33.3 | 19.3 |
| Qwen2.5-3B-Instruct | 29.5 | - | 8.3 |
| Llama-3.2-3B-Instruct | 29.0 | 12.6 | 5.7 |
| Qwen3-4B | 22.6 | 7.9 | - |
| LFM3-1.7B | - | 22.3 | 10.5 |
| Qwen3-VL-2B-Instruct | 22.1 | 21.9 | 7.2 |
| Kanana-2-o-1.3B | - | 19.1 | 7.0 |
| Qwen3-ASR-1.7B (Dec) | 17.5 | - | 7.9 |
| MiniCPM5-2B | - | 16.6 | 10.5 |
| Gemma-4-E2B-it | 17.2 | 15.8 | 7.5 |
| LFM2.5-2.6B | - | 15.0 | 9.6 |
| Nanbeige4.3-3B (44L) | - | 4.3 | 2.8 |

## Vision, driving, and speech recognition by model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-vision-speech-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-vision-speech-by-model-light.png">
  <img alt="NPU-only vision, driving, and speech recognition benchmarks by model" src="../assets/charts/npu-only-vision-speech-by-model-light.png" width="100%">
</picture>

### Vision and openpilot (synchronous 1-in-flight, batch 1, FPS)

Mobilint MLA100 uses `global8 1-in-flight` (`1000 / latency_ms`) for strict single-stream latency parity with DEEPX DX-M1 (`dxm1-open 3.0.0`, INT8) and QCS6490 DragonWing (`HTP v68 W8A8`); queued multi-core `single` throughput on MLA100 reaches `10,253.9` (`MobileNetV2`), `1,990.5` (`ResNet-50`), and `1,792.7` (`YOLO11n`) FPS. Blackhole `MobileNetV2` (`bf16`, `PCC 0.9985`), `ResNet-50` (`bfp8/bf16 LoFi`, `PCC 0.9940`, top-1 exact), and `YOLO11n` (`640x640`, `bf16 HiFi2`, `min PCC 0.9998` across all three detection heads) report full synchronous batch-1 E2E (`H2D + trace + D2H`, `39.8-47.1 W`; on-device traced sync reaches `614.2`, `518.6`, and `205.9` FPS). Blackhole `openpilot` runs the `v0.11.2` `bf16x2` 377-op Python eager interpreter (`min PCC 0.9999996` / `0.9999999` vs FP32, host-dispatch-bound at `36.7-37.3 W`), whereas DEEPX DX-M1 and QCS6490 run INT8 / W8A8 compiled `Super Leicht 2` and `Springbock` checkpoints.

| Model | Input | Blackhole p300c (1c) | Mobilint MLA100 (1-in-flight) | DEEPX DX-M1 | QCS6490 DragonWing (HTP W8A8) |
| --- | --- | ---: | ---: | ---: | ---: |
| MobileNetV2 | 224x224 | 344.5 | 2,549.6 | 1,234.3 | 678.3 |
| ResNet-50 | 224x224 | 315.1 | 845.2 | 464.0 | 346.7 |
| YOLO11n | 640x640 | 165.4 | 737.7 | 96.0 | 68.7 |
| openpilot Super Leicht 2* | Driver monitoring | 20.7 | - | 98.5 | 288.0 |
| openpilot Springbock* | Driving policy | 17.1 | - | 95.6 | 157.5 |

### Speech recognition (end-to-end RTF, lower is better)

Audio clip durations differ by evaluation suite and must be read with the clip lengths noted: Blackhole p300c uses warm 30 s windows (`traced --kernels`; full 40-clip LibriSpeech `test-clean` `traced --kernels` reaches `0.0136` / `5.50%` WER on `tiny`, `0.0182` / `3.70%` WER on `base`, `0.0377` / `2.54%` WER on `small`, and `0.0707` / `1.80%` WER on `medium`, while eager reaches `0.0239` on `large-v3-turbo` and `0.0779` on `large-v3`), DEEPX DX-M1 uses an 11.065 s LibriSpeech clip (with full 30 s padded Whisper mel windows), and QCS6490 DragonWing uses 30 s Whisper windows (`whisper-medium.en` for medium), 10.44 s SenseVoice, and 10 s Qwen3-ASR clips. On Mobilint MLA100 (`qbruntime 1.6.0`, 30 s window / fixed 128-token decode), Whisper encoder TTFT and decode throughput are `179.7 ms` / `69.15` tokens per second (`whisper-small`), `489.0 ms` / `26.51` tokens per second (`whisper-medium`), and `951.3 ms` / `86.78` tokens per second (`whisper-large-v3-turbo`).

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
