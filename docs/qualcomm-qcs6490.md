# Qualcomm Hexagon NPU (QCS6490 DragonWing)

Measured on QCS6490 DragonWing (Radxa Dragon Q6A: Qualcomm Hexagon HTP v68 NPU rated at 12 TOPS, 4 x Cortex-A78 up to 2.71 GHz + 4 x Cortex-A55 up to 1.96 GHz, Adreno 643 GPU, 12 GB RAM, 128 GB UFS), Radxa OS R2 (Ubuntu 24.04.4 LTS, kernel `6.18.2-3-qcom`).
Board power is not instrumented (`power_scope=not_measured`); peak temperature (C) and RSS are recorded where available.

Data: [qualcomm-qcs6490.csv](../data/qualcomm-qcs6490.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/edge-npu-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/edge-npu-summary-light.png">
  <img alt="Edge NPU benchmarks for DEEPX DX-M1 and QCS6490 DragonWing" src="../assets/charts/edge-npu-summary-light.png" width="100%">
</picture>

## Hexagon HTP v68 NPU (Xylolabs custom ports)

Compiled and quantized by Xylolabs and run 100% on Hexagon HTP v68 (`onnxruntime 1.27.0`, or `1.32.0` where noted, `onnxruntime-qnn 2.9.0` [QNN `2.53.0`], `burst`, `disable_cpu_ep_fallback=1`). The tables show the packs that are in the Hugging Face repos now; all of them are in the [QC NPU collection](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87).

### Text models

Prompt speed is for a 128-token prompt, decode speed for 32 tokens after it, batch 1, context 1,024 tokens unless the card says otherwise. Where a pack has two prompt graphs, the table gives the faster one. RSS is the memory of the host process; temperature is the chip's peak.

| Model | Precision | Prompt (tokens/s) | Decode (tokens/s) | RSS | Temperature |
| --- | --- | ---: | ---: | ---: | ---: |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-QC) | W4A16 + UINT8 KV + W8 head | 611.27 | 22.04 | 176 MB | 59.8 °C |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-QC) | W4A16 + UINT8 KV | 475.40 | 20.54 | 130 MB | 51.5 °C |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-QC) | W4A16 + UINT8 KV | 456.47 | 19.33 | 126 MB | 51.9 °C |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-QC) | W4A16 + UINT8 KV + W8 head | 294.65 | 14.52 | 228 MB | 47.3 °C |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-QC) | W4A16 + UINT8 KV + W8 head | 287.00 | 10.54 | 181 MB | 58.3 °C |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-QC) | W4A16 + UINT8 KV + W8 head | 227.44 | 10.51 | 244 MB | 59.0 °C |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-QC) | W4A16 + UINT8 KV | 238.74 | 9.60 | 237 MB | 53.5 °C |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-QC) | W8A16 | 47.94 | 9.31 | 394 MB | 48.1 °C |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-QC) | W4A16 + INT8 PLE | 218.46 | 7.52 | 488 MB | 53.6 °C |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-QC) | W4A16 + W8 head | 43.22 | 7.27 | 484 MB | 50.4 °C |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-QC) | W4A16 + UINT8 KV | 190.69 | 6.73 | 207 MB | 50.4 °C |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-QC) | W4A16 + UINT8 KV | 139.48 | 5.73 | 263 MB | 52.0 °C |
| [Raon-1-nano](https://huggingface.co/Xylolabs/Raon-1-nano-QC) | W8A16 + W8 head | 30.61 | 5.31 | 363 MB | 46.9 °C |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-QC) | W4A16 + W8 head | 89.84 | 5.01 | 365 MB | 52.8 °C |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-QC) | W4A16 + UINT8 KV | 79.00 | 4.25 | 379 MB | 51.2 °C |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Xylolabs/Qwen3-4B-Instruct-2507-QC) | W4A16 + UINT8 KV | 79.59 | 4.17 | 380 MB | 49.6 °C |
| [Qwen3-4B-Thinking-2507](https://huggingface.co/Xylolabs/Qwen3-4B-Thinking-2507-QC) | W4A16 + UINT8 KV | 80.45 | 4.08 | 386 MB | 52.4 °C |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-QC) | W4A16 + W8 head | 3.93 | 3.42 | 666 MB | 49.3 °C |
| [medgemma-2-E4B-it](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-QC) | W4A16 + INT8 PLE | 71.83 | 3.35 | 667 MB | 50.4 °C |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-QC) | W4A16 + INT8 PLE | 68.40 | 3.29 | 663 MB | 47.3 °C |
| [cellgemma-e4b](https://huggingface.co/Xylolabs/cellgemma-e4b-QC) | W4A16 + W8 head | 65.94 | 3.14 | 719 MB | 54.7 °C |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QC) | W4A16 + UINT8 KV + W8 head | 58.38 | 2.84 | 426 MB | 58.3 °C |
| [Mistral-7B-Instruct-v0.3](https://huggingface.co/Xylolabs/Mistral-7B-Instruct-v0.3-QC) | W4A16 + UINT8 KV | 66.26 | 2.73 | 391 MB | 53.2 °C |
| [Llama-3.1-8B-Instruct](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-QC) | W4A16 + UINT8 KV | 66.35 | 2.57 | 499 MB | 52.0 °C |
| [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-QC) | W4A16 + UINT8 KV | 57.12 | 2.54 | 530 MB | 52.0 °C |
| [NVIDIA-Nemotron-3-Nano-4B](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-3-Nano-4B-QC) | W8A16 | 2.67 | 2.49 | 507 MB | 50.4 °C |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-QC) | W4A16 + selective W8 + W8 head | 2.88 | 2.45 | - | - |
| [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/Xylolabs/MiMo-V2.6-Distill-Qwen-9B-QC) | W4A16 + W8 head | 2.67 | 2.31 | 574 MB | 52.0 °C |
| [Qwen3-14B](https://huggingface.co/Xylolabs/Qwen3-14B-QC) | W4A16 + UINT8 KV | 33.51 | 1.41 | 256 MB | 52.0 °C |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-QC) | W4A16 + W8 head | 31.06 | 1.16 | 627 MB | 49.6 °C |

### Vision-language models

| Model | Vision precision | Vision (ms) | Text precision | Prompt (tokens/s) | Decode (tokens/s) | RSS |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| [PaddleOCR-VL-1.8](https://huggingface.co/Xylolabs/PaddleOCR-VL-1.8-QC) | W8A16 | 1,557.7 | W8A16 | 776.4 | 30.15 | 207 MB |
| [LFM2.5-VL-1.6B](https://huggingface.co/Xylolabs/LFM2.5-VL-1.6B-QC) | W8A16 | 761.9 | W4A16 + UINT8 KV | 121.32 | 20.70 | 121 MB |
| [granite-docling-v2-2b](https://huggingface.co/Xylolabs/granite-docling-v2-2b-QC) | W8A16 | 1,457.5 | W4A16 | 222.62 | 11.16 | 241 MB |
| [LFM2.5-VL-3B](https://huggingface.co/Xylolabs/LFM2.5-VL-3B-QC) | W8A16 | 776.7 | W4A16 + UINT8 KV | 61.14 | 9.66 | 226 MB |
| [MiniCPM-V-4.7-1B](https://huggingface.co/Xylolabs/MiniCPM-V-4.7-1B-QC) | W8A16 | 676.0 | W8A16 | 48.33 | 9.50 | 379 MB |
| [Qwen3-VL-2B-Thinking](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Thinking-QC) | W8A16 | 719.4 | W4A16 + UINT8 KV | 197.03 | 8.79 | 261 MB |
| [LocateAnything-3B](https://huggingface.co/Xylolabs/LocateAnything-3B-QC) | W8A16 | 994.0 | W4A16 + W8 head | 259.55 | 8.23 | - |
| [Unlimited-OCR-2](https://huggingface.co/Xylolabs/Unlimited-OCR-2-QC) | W8A16 | 975.0 | W4A16 MoE | 194.72 | 7.80 | 196 MB |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Instruct-QC) | W8A16 | 710.2 | W4A16 + UINT8 KV | 186.58 | 7.19 | 265 MB |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC) | W8A16 | 748.3 | W4A16 + UINT8 KV | 130.54 | 6.95 | - |
| [Molmo3-4B](https://huggingface.co/Xylolabs/Molmo3-4B-QC) | W8A16 | 2,536.4 | W4A16 + W8A16 head | 91.56 | 4.63 | - |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-QC) | W8A16 | 704.7 | W4A16 + UINT8 KV | 85.06 | 4.28 | 439 MB |
| [Qwen3-VL-4B-Thinking](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Thinking-QC) | W8A16 | 706.6 | W4A16 + UINT8 KV | 84.82 | 4.25 | 430 MB |
| [Qwen3-VL-8B-Thinking](https://huggingface.co/Xylolabs/Qwen3-VL-8B-Thinking-QC) | W8A16 | 924.3 | W4A16 + UINT8 KV | 61.41 | 2.61 | 604 MB |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-8B-Instruct-QC) | W8A16 | 920.8 | W4A16 + UINT8 KV | 62.73 | 2.55 | 609 MB |

### Other models

| Model | Task | Precision | Size | Speed | Quality |
| --- | --- | --- | ---: | --- | --- |
| [Dexter-1-0.8B](https://huggingface.co/Xylolabs/Dexter-1-0.8B-QC) | robot policy, one step | W8A16 | 740 MB | 23.24 s (vision 1,326.8 ms) | - |
| [Qwen-Drive-1.0-4B](https://huggingface.co/Xylolabs/Qwen-Drive-1.0-4B-QC) | driving planner, 10 steps | W8A16 | 1,070 MB | 3,972.4 ms (vision 667.2 ms) | final displacement error 0.48 m |
| [kanana-2-v-decide-3b-2611](https://huggingface.co/Xylolabs/kanana-2-v-decide-3b-2611-QC) | visual decision | W4A16, vision W8A16 | 2,397 MB | 69.37 tokens/s prefill (vision 1,021.9 ms) | 6/6 decisions |
| [flung-8b](https://huggingface.co/Xylolabs/flung-8b-QC) | block-diffusion text | W4A16 + W8 head | 5,963 MB | 1.81 to 3.38 tokens/s | - |
| [embeddinggemma-2](https://huggingface.co/Xylolabs/embeddinggemma-2-QC) | embedding | W8A16 | 176 MB | 870.46 ms per text | - |
| [timesfm-3.0-pytorch](https://huggingface.co/Xylolabs/timesfm-3.0-pytorch-QC) | forecast, one series | W8A16 | 274 MB | 63.50 ms end to end | correlation 0.9721 with FP32 |

### Speech recognition

| Model | Precision / Artifact | Encoder (ms) | Decode (tok/s) | RTF | RSS (MB) | Temp (C) | Date | Parity / input |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-QC) (32L + 4L) | `W8A16` + `UINT16` KV (`1.09 GB`) | 1,480.2 | 27.24 | 0.105 (30 s) | 256 | 56.2 | 2026-12-22 | WER 2.39% on 207 LibriSpeech clips (FP32 2.28%); CER 3.12% on 100 Korean FLEURS clips (FP32 3.06%) |
| [`distil-whisper/distil-large-v3.5`](https://huggingface.co/Xylolabs/distil-large-v3.5-QC) (32L + 2L) | `W8A16` + `UINT16` KV (`1.13 GB`) | 5,275.1 | 31.62 | 0.211 (30 s) | 171 | 48.5 | 2026-12-19 | 3/3 clean LibriSpeech transcripts |
| [`openai/whisper-large-v3`](https://huggingface.co/Xylolabs/whisper-large-v3-QC) (32L + 32L) | `W8A16` + `UINT16` KV (`1.96 GB`, phased) | 5,695.1 | 3.79 | 0.5802 (30 s) | 682 | 51.9 | 2026-12-15 | Char-exact EN & KO vs FP32 |
| [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Xylolabs/Qwen3-ASR-1.7B-QC) (Audio `8 s` + 28L) | `W8A16` + `UINT8` KV (`2.10 GB`, phased) | 204.2 | 7.92 | 0.4408 (8 s) | 207 | 49.6 | 2026-12-15 | Audio cos `0.9962`; exact KO & EN transcripts |
| [`kakaocorp/kanana-2-o-1.3b`](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC), audio encoder | `W8A16` (`121.8 MB` QNN ctx) | 63.9 | - | 0.0125 (5.12 s) | - | 48.9 | 2026-12-13 | 0.9907 cos vs FP32 |

End-to-end omnimodal pipelines running 100% on HTP v68 (`50.0 to 51.6 C`): Vision+Text (`757.5 ms` vision + `122.8` tokens per second prefill), Audio+Text spoken Korean QA (`64.5 ms` audio + `107.6` tokens per second prefill), and Korean ASR (`66.1 ms` audio).

### Driving

The published `Xylolabs/openpilot-QC` binaries on board 1 (performance governor), `onnxruntime 1.32.0` + `onnxruntime-qnn 2.9.0` (QNN 2.53.0), `burst`, 2026-12-21. Latency is the median of 3 interleaved rounds of 5 warmups + 50 `sess.run` calls with float32 inputs and outputs, so it includes the host copy and FastRPC (about 0.8-1.1 ms of the camera graphs' wall time); after 100 warmups and 300 runs the same binaries sustain 251.3 / 479.4 FPS (Super Leicht 2) and 142.7 / 205.8 FPS (Springbock). Scarab has the same weights as Springbock.

| Model | Precision / Artifact | Median latency (ms) | Throughput | Cosine vs FP32 | Parity | RSS (MB) | Temp (C) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QC) (DM) | `W8A16` per-channel (`5.95 MB`) | 3.257 | 307.0 FPS | 0.995365 | 4 held-out Kia EV6 frames | 130.2 | 46.5 |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QC) (DM) | `W8A8` per-channel (`5.73 MB`) | 2.072 | 482.6 FPS | 0.986699 | 4 held-out Kia EV6 frames | 127.1 | 45.3 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QC) (Driving) | `W8A16` per-channel (`42.68 MB`) | 6.409 | 156.0 FPS | 0.999769 | 4 held-out Kia EV6 frames | 125.7 | 48.8 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QC) (Driving) | `W8A8` per-channel (`42.47 MB`) | 4.059 | 246.4 FPS | 0.974535 | 4 held-out Kia EV6 frames | 125.7 | 46.5 |

### Vendor-prebuilt NPU speech reference (Qualcomm AI Hub)

Kept strictly as a speech baseline alongside Kryo CPU runs (not a Xylolabs port; see [methodology.md](methodology.md#execution-rules)). Qualcomm AI Hub precompiled `w8a16` (`qualcomm_qcs6490`, `v0.63.0`) on `onnxruntime 1.27.0` + `onnxruntime-qnn 2.6.0` (QAIRT `2.50.40`), `burst`: 40 Korean utterances in the first two rows, a 4-minute run with a fan in the third.

| Model | Precision | Runtime | Mean latency (ms) | RTF | CER (%) | RSS (GB) | Peak temp (C) | Date | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Whisper-small | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (burst) | 584 | 0.34 | 12.6 | 0.36 | 63 | 2026-10-04 | 40 Korean utterances; decoder ~23 ms per token |
| Whisper-large-v3-turbo | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (burst) | 1546 | 0.90 | 3.1 | 0.84 | 63 | 2026-10-04 | 40 Korean utterances; fixed 30 s encoder window |
| Whisper-large-v3-turbo (encoder 30 s) | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (burst) | 1341-1366 | - | - | - | - | 2026-10-07 | 4-minute steady-state alongside 8-core CPU load with fan |

## Kryo CPU offline speech recognition

40 Korean utterances (6 voice variants, ~1.7 s mean, 2026-10-04), pinned to the four big Cortex-A78 cores (`taskset -c 4-7`); eight threads across all cores was slower and hotter for every model.

| Model | Target | Precision | Runtime | Mean latency (ms) | RTF | CER (%) | RSS (GB) | Peak temp (C) | Date |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SenseVoice-Small (2024-07-17) | Kryo CPU (4 big cores) | int8 | `sherpa-onnx` 1.13.8 | 79 | 0.046 | 8.9 | 0.40 | 69 | 2026-10-04 |
| Moonshine-tiny-ko | Kryo CPU (2 big cores) | quantized | `sherpa-onnx` 1.13.8 | 92 | 0.053 | 13.1 | 0.25 | 61 | 2026-10-04 |
| Dolphin-base-CTC | Kryo CPU (4 big cores) | int8 | `sherpa-onnx` 1.13.8 | 64 | 0.037 | 18.3 | 0.24 | 76 | 2026-10-04 |
| Zipformer-Korean-offline | Kryo CPU (2 big cores) | int8 | `sherpa-onnx` 1.13.8 | 72 | 0.042 | 30.7 | 0.22 | 66 | 2026-10-04 |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | int8 | `sherpa-onnx` 1.13.8 | 996 | 0.58 | 5.1 | 1.60 | 83 | 2026-10-04 |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | GGUF `Q4_K_M` | `llama.cpp` `11fe021` `llama-server` | 786 | 0.46 | 4.2 | 1.60 | 87 | 2026-10-04 |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | GGUF `Q8_0` | `llama.cpp` `11fe021` `llama-server` | 860 | 0.50 | 3.1 | 2.10 | 85 | 2026-10-04 |
| Whisper-base | Kryo CPU (4 big cores) | GGUF `q8_0` | `whisper.cpp` | 943 | 0.55 | 8.4 | 0.18 | 84 | 2026-10-04 |
| Whisper-small | Kryo CPU (4 big cores) | GGUF `q8_0` | `whisper.cpp` | 3038 | 1.76 | 5.6 | 0.43 | 88 | 2026-10-04 |

## Kryo CPU real-time speech recognition (speaking pace)

End-of-speech to final text latency replayed in real time, including ~275 ms Silero VAD hangover (zero missed, split, or false turns across all four runs).

| Pipeline | Target | Precision | Mean latency (ms) | CER (%) | Conditions |
| --- | --- | --- | ---: | ---: | --- |
| SenseVoice-Small | Kryo CPU (4 big cores) | int8 | 274 | 7.0 | Speaking pace incl. ~275 ms VAD wait; p95 379 ms |
| SenseVoice-Small | Kryo CPU (2 little cores) | int8 | 641 | 7.0 | Speaking pace; p95 890 ms |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | GGUF `Q4_K_M` | 978 | 3.3 | Speaking pace; p95 1464 ms |
| SenseVoice + Qwen3-ASR refine | Kryo CPU (4 big cores) | int8 + `Q4_K_M` | 286 | 3.1 | Fast draft 286 ms (CER 7.0%), refined 1153 ms (p95 1684 ms, CER 3.1%) |

## Kryo CPU text-to-speech

Four-sentence Korean paragraph (12.4 s for Piper, 13.3 s for Supertonic 3) and a short command on 4 big cores; round-trip CER transcribed with Qwen3-ASR and SenseVoice FP32.

| Model | Precision | Runtime | First sentence (ms) | Sentence RTF | Round-trip CER (%) | Peak temp (C) | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Piper KSS (`ko_KR-kss-medium`) | fp32 | `onnxruntime` / `piper-tts` | 274 | 0.082 | 13-15 | - | First sentence 274 ms; short command 86 ms; 1.0 s for 12.4 s paragraph |
| Supertonic 3 | int8 | `sherpa-onnx` | 1400 | 0.42 | 4.5-8.6 | 91-97 | First sentence 1.4 s; short command 705 ms; 4.5 s for 13.3 s paragraph |
| Supertonic 3 | fp32 | `onnxruntime` (official) | 1400 | 0.41 | 5.5-7.2 | 91-97 | First sentence 1.4 s; short command 661 ms; 4.6 s for 13.3 s paragraph |

25-minute simultaneous soak (SenseVoice small int8 on 2 big threads + Supertonic 3 int8 on 4 big threads): 170 iterations, flat STT latency (107 to 113 ms mean, 225 ms max), constant 4.5 s paragraph synthesis, zero throttling, 765 MB peak RSS, 97.4 C peak.

## Kryo CPU local LLMs

`llama.cpp` compiled for ARMv8.2-A `dotprod`, `fp16`, and KleidiAI (`llama.cpp` Hexagon backend requires HTP v73+; OpenCL does not support Adreno 643).

| Model | Precision | Target | Runtime | Test coordinate | Prefill (tok/s) | Decode (tok/s) | First token (ms) | Date | Conditions |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Kanana-2-o-1.3b | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 86.38 | 19.71 | - | 2026-12-13 | 4 big Cortex-A78 cores |
| Nanbeige4.3-3B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 18.57 | 4.24 | - | 2026-12-13 | 4 big Cortex-A78 cores |
| MiniCPM5-1B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 96.83 | 25.82 | - | 2026-12-14 | 4 big Cortex-A78 cores (`80.2 C`) |
| MiniCPM5-2B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 29.76 | 10.22 | - | 2026-12-14 | 4 big Cortex-A78 cores (`81.4 C`) |
| LFM3-1.7B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 25.41 | 12.00 | - | 2026-12-14 | 4 big Cortex-A78 cores (`82.2 C`) |
| Qwen3-1.7B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 65.22 | 14.07 | - | 2026-12-14 | 4 big Cortex-A78 cores (`78.7 C`) |
| Llama-3.2-3B-Instruct | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 28.55 | 7.61 | - | 2026-12-14 | 4 big Cortex-A78 cores (`81.4 C`) |
| Qwen3-4B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 8.81 | 5.11 | - | 2026-12-14 | 4 big Cortex-A78 cores (`84.5 C`) |
| gemma-4-E2B-it | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 105.14 | 8.01 | - | 2026-12-14 | 4 big Cortex-A78 cores (`70.5 C`) |
| gemma-4-E4B-it | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 27.32 | 4.35 | - | 2026-12-14 | 4 big Cortex-A78 cores (`73.6 C`) |
| Qwen3.5-0.8B | GGUF `Q4_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg / short-prompt pp | 124-154 | 18.90 | 270 | 2026-10-08 | 4 threads: 18.7; first spoken chunk 0.82 s |
| Qwen3.5-2B | GGUF `Q4_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg / short-prompt pp | 61-78 | 8.80 | 500 | 2026-10-08 | 4 threads: 9.0; first spoken chunk 1.59 s |
| Qwen3-1.7B | GGUF `Q4_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg | - | 9.00 | 440 | 2026-10-08 | Requantized from Q8_0; first spoken chunk 1.47 s |
| Qwen3-1.7B | GGUF `Q8_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg | - | 5.00 | 550 | 2026-10-08 | First spoken chunk 2.64 s |

## Same-set comparison against Raspberry Pi 5

Identical speech scripts on QCS6490 DragonWing (Radxa Dragon Q6A) and Raspberry Pi 5 (4 x Cortex-A76 at 2.8 GHz, 8 GB RAM).

| Workload | Dataset | Raspberry Pi 5 | QCS6490 DragonWing (Kryo CPU) |
| --- | --- | --- | --- |
| SenseVoice-Small int8, 4 threads | 40 Korean utterances (~1.7 s) | 119 ms (RTF of 0.069) | 79 ms (RTF of 0.046) |
| `whisper.cpp` base `q8_0`, 4 threads | 40 Korean utterances (~1.7 s) | RTF of 0.88 | RTF of 0.55 |
| Qwen3-ASR-0.6B int8, 2 threads | 40 Korean utterances (~1.7 s) | RTF of 1.00 | RTF of 0.68 |
| Piper KSS fp32, best thread count | Korean 4-sentence paragraph (12.4 s) | RTF of 0.159 | RTF of 0.082 |
| Supertonic 3 int8, best thread count | Korean 4-sentence paragraph (13.3 s) | RTF of 0.61 | RTF of 0.42 |

System CPU and memory microbenchmarks (`7-Zip`, `openssl speed`, `stress-ng --stream`, 2026-10-07):

| Microbenchmark | Raspberry Pi 5 (2.8 GHz) | QCS6490 DragonWing | Ratio (DragonWing / Pi 5) |
| --- | ---: | ---: | ---: |
| 7-Zip single-thread (MIPS) | 4,504 | 4,146 | 0.92 |
| 7-Zip all-thread (MIPS) | 13,937 | 18,055 | 1.30 |
| SHA-256 single-thread (KB/s) | 1,737,916 | 1,700,643 | 0.98 |
| AES-128-GCM single-thread (KB/s) | 2,664,595 | 2,766,422 | 1.04 |
| Memory stream read / write (MB/s) | 3,677 / 2,451 | 9,290 / 6,193 | 2.53 |
