<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# NPU-only model-by-model comparison

Side-by-side results on dedicated NPUs: Tenstorrent Blackhole p300c, Mobilint MLA100 (ARIES), DEEPX DX-M1 and QCS6490 DragonWing (Hexagon HTP v68 NPU).

[Apple Neural Engine results](apple-neural-engine.md) have their own workloads and conditions.

Data: [published-packs.csv](../data/published-packs.csv) for the language models on MLA100, DX-M1 and QCS6490, with a link to the card line of each value; [tenstorrent-blackhole-llm.csv](../data/tenstorrent-blackhole-llm.csv) for Blackhole. Reports per NPU: [Blackhole](tenstorrent-blackhole.md), [MLA100](mobilint-mla100.md), [DX-M1](deepx-dx-m1.md), [QCS6490](qualcomm-qcs6490.md).

The DX-M1 Gemma 4 E4B and Qwen3.5-4B bars use 128-output runs with the published packs. [DX-M1 measurements](deepx-dx-m1.md#vision-language-models-text-decoder)

## Language model decode by model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-llm-by-model-light.png">
  <img alt="NPU-only LLM and VLM decode throughput by model" src="../assets/charts/npu-only-llm-by-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-edge-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-edge-llm-by-model-light.png">
  <img alt="Edge NPU-only LLM, VLM, and ASR decode throughput by model" src="../assets/charts/npu-only-edge-llm-by-model-light.png" width="100%">
</picture>

Decode in tokens per second, batch 1, MTP off, for the 53 models measured on at least two of these NPUs. Blackhole shows the fastest traced build whose KL divergence to BF16 is no worse than that of GGUF Q4_K_M on the same texts ([blackhole-kl.csv](../data/blackhole-kl.csv), from the model cards), on one chip and with 128 tokens from an empty context; MLA100, DX-M1 and QCS6490 show the pack in the linked Hugging Face repo (its main or first-listed build where there are several), and the KL rule does not apply to them. Their accuracy is in the reports per NPU.

| Model | Blackhole p300c (1 chip) | Mobilint MLA100 | DEEPX DX-M1 | QCS6490 DragonWing |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 285.5† | - | [42.3](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | - |
| MiniCPM5-1B | 280.2† | [51.9](https://huggingface.co/Xylolabs/MiniCPM5-1B-Mobilint-ARIES) | [41.4](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | [14.6](https://huggingface.co/Xylolabs/MiniCPM5-1B-QC) |
| Llama-3.2-1B-Instruct | 279.5† | [46.0](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) | [28.0](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) | [16.0](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-QC) |
| Qwen3.5-0.8B | 225.6† | [52.3](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES) | [45.5](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | [14.2](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-QC) |
| Qwen3-VL-2B-Instruct | 196.8† | - | [22.6](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) | [7.2](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Instruct-QC) |
| Qwen3-1.7B | 178.0 | [36.0](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | [23.8](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) | [6.7](https://huggingface.co/Xylolabs/Qwen3-1.7B-QC) |
| Qwen3.5-2B | 158.6‡ | [26.7](https://huggingface.co/Xylolabs/Qwen3.5-2B-Mobilint-ARIES) | [21.3](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) | [9.3](https://huggingface.co/Xylolabs/Qwen3.5-2B-QC) |
| MiniCPM5-2B | 151.5† | [22.5](https://huggingface.co/Xylolabs/MiniCPM5-2B-Mobilint-ARIES) | [17.9](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | [10.5](https://huggingface.co/Xylolabs/MiniCPM5-2B-QC) |
| gpt-oss-20b | 127.6† | [14.6](https://huggingface.co/Xylolabs/gpt-oss-20b-Mobilint-ARIES) (USB4) | - | - |
| Phi-4-mini-reasoning | 117.6‡ | - | [9.8](https://huggingface.co/Xylolabs/Phi-4-mini-reasoning-DEEPX) | - |
| Phi-4-mini-instruct | 114.3 | - | [10.1](https://huggingface.co/Xylolabs/Phi-4-mini-instruct-DEEPX) | - |
| Nemotron-Labs-Cascade-3-30B-A3B | 109.2† | [13.7](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-Mobilint-ARIES) (USB4) | - | - |
| Qwen3-4B | 105.0 | [17.1](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | [7.9](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) | [4.3](https://huggingface.co/Xylolabs/Qwen3-4B-QC) |
| Llama-3.2-3B-Instruct | 103.0 | [17.6](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) | [11.4](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) | [5.7](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-QC) |
| Qwen3-VL-4B-Instruct | 98.0 | - | [11.5](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) | [4.3](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-QC) |
| gemma-4-E2B-it | 90.0 | [24.0](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | [14.4](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) | [7.0](https://huggingface.co/Xylolabs/gemma-4-E2B-it-QC) |
| gemma-4-26B-A4B-it | 88.7‡ | [10.1](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Mobilint-ARIES) (USB4) | - | - |
| Qwen2.5-3B-Instruct | 88.2† | - | [11.5](https://huggingface.co/Xylolabs/Qwen2.5-3B-Instruct-DEEPX) | - |
| MiniCPM5-15B-A2.5B | 87.1† | [10.7](https://huggingface.co/Xylolabs/MiniCPM5-15B-A2.5B-Mobilint-ARIES) | - | - |
| LFM3-1.7B | 86.8 | [30.4](https://huggingface.co/Xylolabs/LFM3-1.7B-Mobilint-ARIES) | [24.9](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | [10.8](https://huggingface.co/Xylolabs/LFM3-1.7B-QC) |
| gemma-4-E2B | 86.7 | [21.2](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) | - | - |
| Qwen3-4B-Instruct-2507 | 84.1 | - | [9.3](https://huggingface.co/Xylolabs/Qwen3-4B-Instruct-2507-DEEPX) | [4.2](https://huggingface.co/Xylolabs/Qwen3-4B-Instruct-2507-QC) |
| Qwen3.6-35B-A3B | 80.3‡ | [10.1](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Mobilint-ARIES) (USB4) | - | - |
| PaddleOCR-VL-1.8 | - | - | [79.0](https://huggingface.co/Xylolabs/PaddleOCR-VL-1.8-DEEPX) | [30.2](https://huggingface.co/Xylolabs/PaddleOCR-VL-1.8-QC) |
| Qwen3-4B-Thinking-2507 | 78.8 | - | [9.8](https://huggingface.co/Xylolabs/Qwen3-4B-Thinking-2507-DEEPX) | [4.1](https://huggingface.co/Xylolabs/Qwen3-4B-Thinking-2507-QC) |
| Qwen3-8B | 68.9 | [7.9](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) | - | [2.5](https://huggingface.co/Xylolabs/Qwen3-8B-QC) |
| Nanbeige4.3-3B | 67.1† | [7.9](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-Mobilint-ARIES) (USB4) | [4.3](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) | [2.8](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QC) |
| Qwen3-VL-8B-Instruct | 64.0 | - | - | [2.6](https://huggingface.co/Xylolabs/Qwen3-VL-8B-Instruct-QC) |
| Qwen3.5-4B | 62.1 | [13.0](https://huggingface.co/Xylolabs/Qwen3.5-4B-Mobilint-ARIES) | [10.9](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) | [4.2](https://huggingface.co/Xylolabs/Qwen3.5-4B-QC) |
| medgemma-2-E4B-it | 61.8† | [11.4](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-Mobilint-ARIES) | - | [3.4](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-QC) |
| Llama-3.1-8B-Instruct | 60.7 | [7.9](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES) | - | [2.9](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-QC) |
| Qwen3.5-9B | 60.5 | [7.3](https://huggingface.co/Xylolabs/Qwen3.5-9B-Mobilint-ARIES) | - | [2.5](https://huggingface.co/Xylolabs/Qwen3.5-9B-QC) |
| gemma-4-E4B | 58.8 | [11.4](https://huggingface.co/Xylolabs/gemma-4-E4B-Mobilint-ARIES) | - | - |
| gemma-4-E4B-it | 57.0 | [13.5](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | [9.7](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) | [3.3](https://huggingface.co/Xylolabs/gemma-4-E4B-it-QC) |
| Qwen3-14B | 47.5† | - | - | [1.4](https://huggingface.co/Xylolabs/Qwen3-14B-QC) |
| gemma-4-12B | 46.3 | [4.9](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | - | - |
| gemma-4-12B-it | 45.5 | [6.0](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) (USB4) | - | [1.2](https://huggingface.co/Xylolabs/gemma-4-12B-it-QC) |
| LFM2.5-1.2B-Thinking | - | [45.3](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-Mobilint-ARIES) | [27.7](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX) | [19.3](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-QC) |
| LFM2.5-1.2B-Instruct | - | [45.2](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-Mobilint-ARIES) | [27.8](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX) | [20.5](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-QC) |
| GLM-4.7-Flash | 44.2‡ | [9.5](https://huggingface.co/Xylolabs/GLM-4.7-Flash-Mobilint-ARIES) (USB4) | - | - |
| Mistral-7B-Instruct-v0.3 | 43.5 | [8.0](https://huggingface.co/Xylolabs/Mistral-7B-Instruct-v0.3-Mobilint-ARIES) (USB4) | - | [2.7](https://huggingface.co/Xylolabs/Mistral-7B-Instruct-v0.3-QC) |
| granite-4.2-8b | 31.8 | [7.0](https://huggingface.co/Xylolabs/granite-4.2-8b-Mobilint-ARIES) | - | - |
| Muse-Glimmer-1.5-30B | 24.8† | [3.7](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Mobilint-ARIES) | - | - |
| Raon-1-nano | - | [24.4](https://huggingface.co/Xylolabs/Raon-1-nano-Mobilint-ARIES) | - | [7.2](https://huggingface.co/Xylolabs/Raon-1-nano-QC) |
| Qwen3.8-27B | 21.3‡ | [3.6](https://huggingface.co/Xylolabs/Qwen3.8-27B-Mobilint-ARIES) | - | - |
| granite-docling-v2-2b | - | - | [21.0](https://huggingface.co/Xylolabs/granite-docling-v2-2b-DEEPX) | [12.6](https://huggingface.co/Xylolabs/granite-docling-v2-2b-QC) |
| LFM2.5-2.6B | - | [20.2](https://huggingface.co/Xylolabs/LFM2.5-2.6B-Mobilint-ARIES) | [13.2](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX) | [9.6](https://huggingface.co/Xylolabs/LFM2.5-2.6B-QC) |
| kanana-2-o-1.3b | - | - | [19.1](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) | [6.7](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC) |
| gemma-4-31B-it | 18.1‡ | [3.5](https://huggingface.co/Xylolabs/gemma-4-31B-it-Mobilint-ARIES) | - | - |
| kanana-2-3b-instruct | - | [17.2](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-Mobilint-ARIES) | [11.2](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX) | [5.0](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-QC) |
| cellgemma-e4b | - | [11.4](https://huggingface.co/Xylolabs/cellgemma-e4b-Mobilint-ARIES) | - | [3.1](https://huggingface.co/Xylolabs/cellgemma-e4b-QC) |
| MiMo-V2.6-Distill-Qwen-9B | - | [7.3](https://huggingface.co/Xylolabs/MiMo-V2.6-Distill-Qwen-9B-Mobilint-ARIES) | - | [2.3](https://huggingface.co/Xylolabs/MiMo-V2.6-Distill-Qwen-9B-QC) |
| Inkling-2-Mini | 4.8† | [4.9](https://huggingface.co/Xylolabs/Inkling-2-Mini-Mobilint-ARIES) (USB4) | - | - |

† The card gives no Q4_K_M value, so the fastest traced build is shown. ‡ Every build on this many chips has a higher KL than Q4_K_M, so the speed is that of the build with the lowest KL; both KL values are in [blackhole-kl.csv](../data/blackhole-kl.csv).

## Vision, driving, and speech recognition by model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-vision-speech-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-vision-speech-by-model-light.png">
  <img alt="NPU-only vision, driving, and speech recognition benchmarks by model" src="../assets/charts/npu-only-vision-speech-by-model-light.png" width="100%">
</picture>

### Vision and openpilot (synchronous 1-in-flight, batch 1, FPS)

DEEPX DX-M1 (`dxm1-open 3.0.0`, for Springbock `3.2.3`, INT8) and QCS6490 DragonWing (`HTP v68 W8A8`) run one request at a time. Blackhole `MobileNetV2` (`bf16`, `PCC 0.9985`), `ResNet-50` (`bfp8/bf16 LoFi`, `PCC 0.9940`, top-1 exact), and `YOLO11n` (`640x640`, `bf16 HiFi2`, `min PCC 0.9998` across all three detection heads) report full synchronous batch-1 E2E (`H2D + trace + D2H`, `39.8-47.1 W`; on-device traced sync reaches `614.2`, `518.6`, and `205.9` FPS). Blackhole `openpilot` cells (*) run the same checkpoints (`Super Leicht 2`, 201 nodes; `Crumbly Cheddar`, which has the `Springbock` weights, 440 nodes) through the `bf16x2` Python eager ONNX-node interpreter: one TT-NN dispatch or more per node, no trace capture, host round trips for ops without a device path, `1000 / median` over 25 warm frames (`min PCC 0.999999996` / `0.999999648` vs FP32). They are host-dispatch-bound and not comparable with the compiled INT8 / W8A8 graphs on DEEPX DX-M1 and QCS6490 DragonWing. The QCS6490 openpilot cells use the published `openpilot-QC` W8A8 binaries (median of 3 interleaved rounds, float32 I/O). The MLA100 openpilot packs keep depthwise convolutions and normalizations on the host CPU, so they are left out of this table; they run Super Leicht 2 at 12.99 FPS and Crumbly Cheddar, which has the Springbock weights, at 7.68 FPS ([MLA100 report](mobilint-mla100.md)).

| Model | Input | Blackhole p300c (1c) | DEEPX DX-M1 | QCS6490 DragonWing (HTP W8A8) |
| --- | --- | ---: | ---: | ---: |
| MobileNetV2 | 224x224 | 344.5 | 1,234.3 | 678.3 |
| ResNet-50 | 224x224 | 315.1 | 464.0 | 346.7 |
| YOLO11n | 640x640 | 165.4 | - | 68.7 |
| openpilot Super Leicht 2* | Driver monitoring | 34.8 | 98.5 | 482.6 |
| openpilot Springbock* | Driving (supercombo) | 13.5 | 105.5 | 246.4 |

### Speech recognition (end-to-end RTF, lower is better)

Audio clip durations differ by evaluation suite and must be read with the clip lengths noted: Blackhole p300c uses warm 30 s windows (`traced --kernels`; full 40-clip LibriSpeech `test-clean` `traced --kernels` reaches `0.0136` / `5.50%` WER on `tiny`, `0.0182` / `3.70%` WER on `base`, `0.0377` / `2.54%` WER on `small`, and `0.0707` / `1.80%` WER on `medium`, while eager reaches `0.0229` on `large-v3-turbo` (`bfp8-packed`) and `0.0751` on `large-v3` (`bfp4-packed`)), DEEPX DX-M1 uses an 11.065 s LibriSpeech clip (with full 30 s padded Whisper mel windows), and QCS6490 DragonWing uses 30 s Whisper windows (`whisper-medium.en` for medium), 10.44 s SenseVoice, and 10 s Qwen3-ASR clips.

| Model | Blackhole p300c (1c) | DEEPX DX-M1 (3.2.2) | QCS6490 DragonWing (HTP W8A16) |
| --- | ---: | ---: | ---: |
| SenseVoiceSmall (CTC) | - | 0.0144 | 0.0134 |
| Whisper-tiny | 0.0078 | 0.0175 | 0.0222 |
| Whisper-base | 0.0112 | 0.0325 | 0.0416 |
| Whisper-small | 0.0239 | 0.0923 | 0.116 |
| Whisper-medium | 0.0468 | 0.247 | 0.307 |
| Qwen3-ASR-0.6B | - | 0.171 | 0.258 |
| Whisper-large-v3-turbo | 0.0200 | 0.264 | 0.105 |
| Whisper-large-v3 | 0.0723 | 0.407 | 0.580 |

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
Apple and Core ML are trademarks of Apple Inc.
