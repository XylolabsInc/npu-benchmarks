# Qualcomm QCS6490 (Radxa Dragon Q6A)

Radxa Dragon Q6A (Qualcomm QCS6490: Hexagon HTP v68 NPU rated at 12 TOPS, 4 x Cortex-A78 up to 2.71 GHz + 4 x Cortex-A55 up to 1.96 GHz, Adreno 643 GPU, 12 GB RAM, 128 GB UFS), Radxa OS R2 (Ubuntu 24.04.4 LTS, kernel `6.18.2-3-qcom`).
Board power is not instrumented (`power_scope=not_measured`); peak temperature (C) and RSS are recorded where available.

Data: [qualcomm-qcs6490.csv](../data/qualcomm-qcs6490.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/edge-npu-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/edge-npu-summary-light.png">
  <img alt="Edge NPU benchmarks for DEEPX DX-M1 and Qualcomm QCS6490" src="../assets/charts/edge-npu-summary-light.png" width="100%">
</picture>

## Hexagon HTP v68 NPU (Xylolabs custom ports)

Compiled and quantized by Xylolabs and run 100% on Hexagon HTP v68 (`onnxruntime 1.27.0`, `onnxruntime-qnn 2.9.0` [QNN `2.53.0`], `burst`, `disable_cpu_ep_fallback=1`, 2026-12-13 to 2026-12-14). All published QCS6490 builds are indexed in the [Qualcomm QCS6490 NPU collection](https://huggingface.co/collections/Xylolabs/qualcomm-qcs6490-npu-6b1fc90926326d12718fff54).

### Full-model LLMs (`ctx_len=1024`, `pp128 / tg32 d0`)

| Model | Precision / Context binaries | Load (s) | pp128 (tok/s) | tg32 (tok/s) | Decode (ms/tok) | RSS (MB) | Temp (C) | Parity & speedup vs 4x Kryo A78 CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [`openbmb/MiniCPM5-1B`](https://huggingface.co/Xylolabs/MiniCPM5-1B-QCS6490) (24L GQA) | `QuaRot + W4A16 + L4-W8 + UINT8 KV + W8 head` (`550 MB` AR1+head / `350 MB` AR64) | 1.22 | 611.27 | 22.04 | 45.4 | 176 | 59.8 | `6.31x` CPU `pp128` (`96.83`); 3/3 CPU QDQ top-1 match; exact EN/KO |
| [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-QCS6490) (16L GQA) | `QuaRot + W4A16 + L1-W8 + UINT8 KV + W8 head` (`764 MB` AR1+head / `505 MB` AR64) | 1.66 | 294.65 | 14.52 | 68.9 | 228 | 47.3 | 0 ms swap (`lazy_prefill=False`); 3/3 CPU QDQ top-1 match; exact `Paris.`, `391`, `100 C`, `RGB` |
| [`openbmb/MiniCPM5-2B`](https://huggingface.co/Xylolabs/MiniCPM5-2B-QCS6490) (42L GQA) | `QuaRot + W4A16 + L7/L40/L41-W8 + UINT8 KV + W8 head` (`1,288 MB` AR1+head / `1,025 MB` AR64) | 0.74 | 287.00 | 10.54 | 94.9 | 181 | 58.3 | `9.64x` CPU `pp128` (`29.76`), `1.03x` CPU `tg32` (`10.22`); exact `Paris.`, `391`, `서울` |
| [`LiquidAI/LFM3-1.7B`](https://huggingface.co/Xylolabs/LFM3-1.7B-QCS6490) (13 ShortConv + 11 GQA) | `W4A16 + W8 gates + UINT8 KV + W8 head` (`1,006 MB` AR1+head / `748 MB` AR64) | 2.14 | 227.44 | 10.51 | 95.2 | 244 | 59.0 | `8.95x` CPU `pp128` (`25.41`); 3/3 exact top-1; exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Xylolabs/Qwen3-1.7B-QCS6490) (28L GQA) | `QuaRot + W4A16 + L2/L21..27-W8 + UINT8 KV + W8 head` (`1,076 MB` AR1+head / `769 MB` AR64) | 4.09 | 186.50 | 6.99 | 143.1 | 210 | 57.7 | `2.86x` CPU `pp128` (`65.22`); 3/3 CPU QDQ top-1 match; exact EN/KO |
| [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Instruct-QCS6490) (Vision `384x384` + 28L Text) | `Vision W8A16` (`552 MB`) + `QuaRot + W4A16 + L2/L21..27-W8 + UINT8 KV` (`1,076 MB` AR1+head) | 0.88 | 186.58 | 7.19 | 139.2 | 265 | 48.4 | Vision `710.2 ms` (DeepStack + 3D M-RoPE); exact EN/math/KO, OCR `Okanana`, and live scene VQA |
| [`kakaocorp/kanana-2-o-1.3b`](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QCS6490) (32L Text) | `W4A16 + UINT8 KV + W8 head` (`740 MB` AR1+head / `584 MB` AR64) | 1.92 | 130.54 | 6.95 | 143.9 | 230 | 50.8 | `1.51x` CPU `pp128` (`86.38`); exact KO/EN greedy match vs PyTorch BF16 |
| `kakaocorp/kanana-2-o-1.3b` (32L Text) | `W4A16 + UINT16 KV + W8 head` | - | 132.48 | 5.92 | - | 294 | 50.4 | `1.53x` CPU `pp128` |
| [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QCS6490) (Looped `22L x 2 = 44L`) | `QuaRot R3 x H1024 + W4A16 + L1/L20/L21-W8 + UINT8 KV + W8 head` (`2,147 MB` AR1+head / `1,648 MB` AR64, true 2x weight reuse) | 0.69 | 58.38 | 2.84 | 352.2 | 426 | 55.1 to 58.3 | `3.14x` CPU `pp128` (`18.57`); exact math (`391`), EN, and Korean reasoning |

### Edge vision and autonomous driving (100% HTP v68, 2026-12-14)

| Model | Precision / Artifact | Median latency (ms) | Single FPS | Cosine vs FP32 | Parity | RSS (MB) | Temp (C) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| [`MobileNetV2`](https://huggingface.co/Xylolabs/MobileNetV2-QCS6490) (`224x224`) | `W8A8` per-channel (`5.52 MB`) | 1.474 | 678.29 | 0.989937 | 16/16 top-1 | 75.5 | 55.1 |
| [`MobileNetV2`](https://huggingface.co/Xylolabs/MobileNetV2-QCS6490) (`224x224`) | `W8A16` per-channel (`5.53 MB`) | 2.065 | 484.25 | 0.993184 | 16/16 top-1 | 75.5 | 56.3 |
| [`ResNet-50`](https://huggingface.co/Xylolabs/ResNet-50-QCS6490) (`224x224`) | `W8A8` per-channel (`25.93 MB`) | 2.884 | 346.72 | 0.987328 | 15/16 top-1 | 75.5 | 59.0 |
| [`ResNet-50`](https://huggingface.co/Xylolabs/ResNet-50-QCS6490) (`224x224`) | `W8A16` per-channel (`25.96 MB`) | 4.615 | 216.66 | 0.995487 | 16/16 top-1 | 75.5 | 61.4 |
| [`YOLO11n`](https://huggingface.co/Xylolabs/YOLO11n-QCS6490) (`640x640`) | `W8A8` per-channel (`3.39 MB`) | 14.552 | 68.72 | 0.999032 | 3 heads | 141.8 | 56.3 |
| [`YOLO11n`](https://huggingface.co/Xylolabs/YOLO11n-QCS6490) (`640x640`) | `W8A16` per-channel (`3.60 MB`) | 27.824 | 35.94 | 0.999729 | 3 heads | 141.6 | 58.3 |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QCS6490) (DM) | `W8A16` per-channel (`5.95 MB`) | 5.927 | 168.73 | 0.999370 | 30 EV6 frames (`0.0269` MAE) | 235.5 | 44.2 |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QCS6490) (DM) | `W8A8` per-channel (`5.73 MB`) | 3.472 | 287.99 | 0.977452 | 30 EV6 frames (`0.1191` MAE) | 235.4 | 44.2 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QCS6490) (Driving) | `W8A16` per-channel (`42.69 MB`) | 8.753 | 114.25 | 0.999612 | 30 EV6 frames (`0.143m` x, `0.017m` y) | 184.2 | 46.9 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QCS6490) (Driving) | `W8A8` per-channel (`42.47 MB`) | 6.349 | 157.50 | 0.976225 | 30 EV6 frames (`2.868m` x, `0.150m` y) | 184.3 | 45.7 |

### Vision and audio encoders (v2, 100% HTP v68)

| Model | Precision / Artifact | Median latency (ms) | RTF | Cosine vs FP32 | Temp (C) | Date | Input |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `kanana-2-o-1.3b` Vision Tower v2 | `W8A16` (`129.2 MB` QNN ctx) | 748.3 | - | 0.9860 | 48.9 | 2026-12-13 | 384 x 384 image |
| `kanana-2-o-1.3b` Audio Tower v2 | `W8A16` (`121.8 MB` QNN ctx) | 63.9 | 0.0125 | 0.9907 | 48.9 | 2026-12-13 | 5.12 s audio window |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-QCS6490) (32L Enc + 4L Dec) | `W8A16` + `UINT16` KV (`1.19 GB` QNN ctx) | 5,421 (enc) | 0.246 (30 s) | 0.9994 (FP32) | 48.1 | 2026-12-14 | 30 s window + `18.22` tokens per second decoder (`204 MB` RSS; exact LibriSpeech) |

End-to-end omnimodal pipelines running 100% on HTP v68 (`50.0 to 51.6 C`): Vision+Text (`757.5 ms` vision + `122.8` tokens per second prefill), Audio+Text spoken Korean QA (`64.5 ms` audio + `107.6` tokens per second prefill), and Korean ASR (`66.1 ms` audio).

### Vendor-prebuilt NPU speech reference (Qualcomm AI Hub)

Kept strictly as a speech baseline alongside Kryo CPU runs (not a Xylolabs port; see [methodology.md](methodology.md#execution-rules)). Qualcomm AI Hub precompiled `w8a16` (`qualcomm_qcs6490`, `v0.63.0`) on `onnxruntime 1.27.0` + `onnxruntime-qnn 2.6.0` (QAIRT `2.50.40`), `burst`, 40 Korean utterances (fanless with airflow).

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

Identical speech scripts on Radxa Dragon Q6A (QCS6490) and Raspberry Pi 5 (4 x Cortex-A76 at 2.8 GHz, 8 GB RAM).

| Workload | Dataset | Raspberry Pi 5 | Qualcomm QCS6490 (Kryo CPU) |
| --- | --- | --- | --- |
| SenseVoice-Small int8, 4 threads | 40 Korean utterances (~1.7 s) | 119 ms (RTF of 0.069) | 79 ms (RTF of 0.046) |
| `whisper.cpp` base `q8_0`, 4 threads | 40 Korean utterances (~1.7 s) | RTF of 0.88 | RTF of 0.55 |
| Qwen3-ASR-0.6B int8, 2 threads | 40 Korean utterances (~1.7 s) | RTF of 1.00 | RTF of 0.68 |
| Piper KSS fp32, best thread count | Korean 4-sentence paragraph (12.4 s) | RTF of 0.159 | RTF of 0.082 |
| Supertonic 3 int8, best thread count | Korean 4-sentence paragraph (13.3 s) | RTF of 0.61 | RTF of 0.42 |

System CPU and memory microbenchmarks (`7-Zip`, `openssl speed`, `stress-ng --stream`, 2026-10-07):

| Microbenchmark | Raspberry Pi 5 (2.8 GHz) | Qualcomm QCS6490 | Ratio (Q6A / Pi 5) |
| --- | ---: | ---: | ---: |
| 7-Zip single-thread (MIPS) | 4,504 | 4,146 | 0.92 |
| 7-Zip all-thread (MIPS) | 13,937 | 18,055 | 1.30 |
| SHA-256 single-thread (KB/s) | 1,737,916 | 1,700,643 | 0.98 |
| AES-128-GCM single-thread (KB/s) | 2,664,595 | 2,766,422 | 1.04 |
| Memory stream read / write (MB/s) | 3,677 / 2,451 | 9,290 / 6,193 | 2.53 |
