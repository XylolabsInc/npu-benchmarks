# Cross-Hardware Comparison

Side-by-side results measured directly by Xylolabs across Tenstorrent Blackhole, NVIDIA H200, NVIDIA DGX Spark GB10, Apple Silicon (M5 Max, M4, iPad M5/M4), Intel Arc B390, Qualcomm Snapdragon 8 Elite Gen 5, Qualcomm QCS6490, and Raspberry Pi 5.
Third-party and vendor claims are excluded; every cell comes from in-house hardware runs at batch size 1 with plain decode (multi-token prediction off).

Machine-readable data: [cross-hardware-llm.csv](../data/cross-hardware-llm.csv).

## LLM decode throughput (`tg128 @ d0`, tokens per second)

Tenstorrent Blackhole uses BFP4/BFP8 exports (`tensix-runner` + `tensix-kernels`); NVIDIA H200 and Apple M4 use `llama.cpp` GGUF Q4_K_M (MXFP4 for `gpt-oss-20b`); Apple M5 Max reports both `llama.cpp` Metal GGUF Q4_K_M and `mlx-lm` 4-bit. Base and instruct checkpoints of the same parameter count and architecture share identical compute and memory geometry and appear on the same row.

| Model | Blackhole 1c (base) | Blackhole 1c (`--kernels`) | Blackhole 4c TP4 (`--kernels`) | Apple M4 (GGUF) | Apple M5 Max (GGUF) | Apple M5 Max (MLX 4-bit) | NVIDIA H200 (GGUF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 44.9 | - | - | 36.4 | 161.2 | 182.4 | 329.6 |
| Qwen3-8B | 30.9 | - | 86.5 | 20.4 | 86.0 | 108.3 | 258.1 |
| Qwen3-14B | 19.5 | - | 74.5 | - | - | - | - |
| Qwen3-32B | 9.2 | - | 45.3 | - | - | - | - |
| Qwen3.5-0.8B | 46.0 | - | - | - | - | 556.8 | - |
| Qwen3.5-2B | 41.3 | - | - | 65.0 | 247.5 | 337.1 | 493.0 |
| Qwen3.5-4B | 30.6 | - | - | - | - | 168.3 | 293.6 |
| Qwen3.5-9B | 24.8 | 37.5 | 124.1 | - | 76.8 | 91.9 | 234.8 |
| Qwen3.5-27B | 9.4 | - | - | 5.8 | 26.0 | 33.1 | 84.0 |
| Qwen3.6-35B-A3B | 12.3 | - | - | 29.3 | 118.5 | 127.9 | 256.7 |
| Qwen3.8-27B | 9.7 | - | 51.6 | - | 26.6 | 33.8 | - |
| Qwen4-35B-A3B | 7.6 | 57.4 | - | - | 89.6 | 75.9 | - |
| Gemma-4-E2B | 41.2 | 80.3 | - | - | 162.8 | 174.1 | 344.4 |
| Gemma-4-E4B | - | 52.9 | - | - | 89.4 | 106.5 | 233.0 |
| Gemma-4-12B | 18.5 | 33.4 | - | 13.2 | 54.0 | 63.2 | 156.8 |
| Gemma-4-26B-A4B | 19.0 | 51.9 | - | 31.0 | 119.1 | 130.0 | 242.0 |
| Gemma-4-31B | 9.8 | 14.3 | 35.6 | 4.9 | 22.7 | 25.3 | 80.5 |
| Llama-3.1-8B-Instruct | 33.7 | 57.0 | 106.0 | 20.6 | 88.7 | 111.8 | 271.0 |
| Mistral-7B-Instruct-v0.3 | 35.1 | - | 124.1 | 22.0 | 94.3 | 116.0 | 283.5 |
| Phi-4 | 21.6 | 30.6 | 65.2 | 11.2 | 49.8 | - | 174.4 |
| Phi-4-mini-instruct | 50.2 | - | - | 37.1 | 143.2 | 165.9 | - |
| Nanbeige4.3-33B | 10.1 | - | - | 4.9 | - | 28.6 | 83.5 |
| GLM-4.7-Flash | - | - | - | 32.2 | 104.0 | 98.7 | - |
| gpt-oss-20b | 3.8 | 65.9 | 171.7 | 36.1 | 156.7 | 165.0 | 322.0 |
| Granite-4.2-8B | 31.8 | - | - | 18.7 | 77.9 | 77.4 | 237.2 |
| Granite-4.2-30B | 10.2 | - | - | 5.6 | 27.2 | - | 87.5 |
| Ornith-1.5-35B-A3B | 13.3 | - | - | 33.7 | 143.2 | 125.5 | - |
| FLUNG-8B | 230.4 | - | - | - | - | 57.4 | - |

## LLM prompt prefill throughput (`pp512 @ d0`, tokens per second)

| Model | Blackhole 1c (base) | Blackhole 1c (`--kernels`) | Blackhole 4c TP4 (`--kernels`) | Apple M4 (GGUF) | Apple M5 Max (GGUF) | Apple M5 Max (MLX 4-bit) | NVIDIA H200 (GGUF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 7,197.0 | - | - | 400.4 | 5,085.9 | 6,163.6 | - |
| Qwen3-8B | 4,727.0 | - | 7,859.3 | 227.5 | 2,789.7 | 3,469.6 | - |
| Qwen3-14B | 2,835.0 | - | 4,923.5 | - | - | - | - |
| Qwen3-32B | 1,219.0 | - | 2,462.2 | - | - | - | - |
| Qwen3.5-0.8B | 10,822.0 | - | - | - | - | 21,899.8 | - |
| Qwen3.5-2B | 8,628.0 | - | - | 996.4 | 9,841.9 | 12,943.6 | - |
| Qwen3.5-4B | 4,393.0 | - | - | - | - | 6,088.0 | - |
| Qwen3.5-9B | 3,291.0 | - | 5,667.3 | - | 2,515.7 | 3,414.0 | 8,401.3 |
| Qwen3.5-27B | 1,168.0 | - | - | 61.4 | 758.0 | 1,009.8 | 2,642.3 |
| Qwen3.6-35B-A3B | 1,534.0 | - | - | 445.0 | 3,258.4 | 4,264.7 | - |
| Qwen3.8-27B | 1,174.0 | - | 2,231.0 | - | 711.5 | 1,034.9 | - |
| Qwen4-35B-A3B | 1,074.0 | 1,087.3 | - | - | 2,467.0 | 2,824.9 | - |
| Gemma-4-E2B | 7,856.0 | 3,679.8 | - | - | 18,931.9 | 19,237.2 | - |
| Gemma-4-E4B | - | 2,891.5 | - | - | 6,998.9 | 7,643.1 | - |
| Gemma-4-12B | 2,675.0 | 2,301.3 | - | 143.3 | 1,719.1 | 1,966.1 | - |
| Gemma-4-26B-A4B | 1,719.0 | 2,274.5 | - | 402.4 | 3,707.6 | 4,316.5 | 9,723.9 |
| Gemma-4-31B | 1,079.0 | 882.7 | 1,517.9 | 52.4 | 644.8 | 565.6 | - |
| Llama-3.1-8B-Instruct | 4,710.0 | 1,545.5 | 7,014.8 | 229.2 | 2,802.0 | 3,560.9 | 10,095.9 |
| Mistral-7B-Instruct-v0.3 | 4,819.0 | - | 8,030.0 | 229.2 | 2,808.8 | 3,538.6 | - |
| Phi-4 | 2,609.0 | 2,503.1 | 4,381.8 | 110.1 | 1,489.7 | - | - |
| Phi-4-mini-instruct | 8,389.0 | - | - | 444.1 | 5,606.4 | 7,060.3 | - |
| Nanbeige4.3-33B | 672.0 | - | - | 51.7 | - | 768.4 | 2,449.1 |
| GLM-4.7-Flash | - | - | - | 343.4 | 2,903.9 | 3,500.2 | - |
| gpt-oss-20b | 141.0 | 683.6 | 670.5 | 462.2 | 3,938.7 | 4,772.7 | 10,620.1 |
| Granite-4.2-8B | 4,176.0 | - | - | 198.7 | 2,424.9 | 2,962.7 | 8,648.7 |
| Granite-4.2-30B | 1,338.0 | - | - | 55.1 | 725.5 | - | 2,697.3 |
| Ornith-1.5-35B-A3B | 1,519.0 | - | - | 432.1 | 3,211.1 | 4,167.0 | - |
| FLUNG-8B | 75.0 | - | - | - | - | 3,399.8 | - |

## Decode power and energy per token (Blackhole p300c vs NVIDIA H200)

Both platforms measure accelerator chip/board power during steady decode (`hwmon` 4 Hz on Blackhole p300c; NVML GPU power on NVIDIA H200, `llama.cpp` GGUF Q4_K_M).

| Model | Blackhole config | Blackhole tg128 (tok/s) | Blackhole power (W) | Blackhole energy (J/token) | NVIDIA H200 tg128 (tok/s) | NVIDIA H200 power (W) | NVIDIA H200 energy (J/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 1 chip (`bfp4-mlp-packed`) | 44.90 | 64.3 | 1.470 | 329.63 | 380.1 | 1.153 |
| Qwen3-8B | 4 chips TP4 (`bfp4-packed`) | 86.46 | 207.8 | 2.106 | 258.10 | 469.5 | 1.819 |
| Qwen3.5-4B | 1 chip (`bfp8`) | 30.60 | 51.6 | 1.740 | 293.55 | 371.2 | 1.264 |
| Qwen3.5-27B | 1 chip (`bfp4`) | 9.40 | 61.7 | 6.590 | 84.00 | 524.0 | 6.239 |
| Gemma-4-E2B | 1 chip `--kernels` (`bfp4-packed`) | 80.28 | 46.3 | 0.567 | 344.45 | 258.6 | 0.751 |
| Gemma-4-E4B | 1 chip `--kernels` (`bfp4-packed`) | 52.87 | 56.4 | 1.071 | 232.97 | 334.2 | 1.434 |
| Gemma-4-12B | 1 chip `--kernels` (`bfp4-packed`) | 33.44 | 63.4 | 1.865 | 156.80 | 462.8 | 2.952 |
| Gemma-4-26B-A4B | 1 chip `--kernels` (`bfp4-mlp-packed`) | 51.85 | 48.0 | 0.902 | 242.02 | 324.8 | 1.342 |
| Gemma-4-31B | 1 chip `--kernels` (`bfp4`) | 14.26 | 75.6 | 5.199 | 80.53 | 557.6 | 6.925 |
| Gemma-4-31B | 4 chips TP4 (`bfp4`) | 35.65 | 248.0 | 7.010 | 80.53 | 557.6 | 6.925 |
| Mistral-7B-Instruct-v0.3 | 4 chips TP4 (`bfp4-packed`) | 124.11 | 208.0 | 1.640 | 283.48 | 479.2 | 1.690 |
| Phi-4 | 1 chip `--kernels` (`bfp4-packed`) | 30.55 | 67.4 | 2.155 | 174.38 | 581.8 | 3.336 |
| Phi-4 | 4 chips TP4 (`bfp4-packed`) | 65.25 | 234.2 | 3.639 | 174.38 | 581.8 | 3.336 |
| Nanbeige4.3-33B | 1 chip (`bfp4`) | 10.10 | 62.9 | 6.240 | 83.52 | 581.7 | 6.964 |
| Granite-4.2-30B | 1 chip (`bfp4`) | 10.20 | 65.2 | 6.410 | 87.50 | 562.9 | 6.432 |

## NVIDIA DGX Spark (GB10, 128 GB unified memory)

Measured on single-node GB10 and dual-node GB10 x2 (tensor parallel) at batch size 1 with roughly 4K-token prompts and 512-token generation (plain decode, MTP off).

| Model | Hardware | Precision | Runtime | Test coordinate | Prefill (tok/s) | Decode (tok/s) | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Qwen3.8-27B | NVIDIA GB10 | GGUF UD-Q4_K_M | llama.cpp b11960 | pp4395 / tg512 | 868 | 13.8 | 2026-10-30 |
| Qwen3.8-27B | NVIDIA GB10 | NVFP4 | vLLM 0.32.0 | pp4374 / tg512 | 3,127 | 12.4 | 2026-10-30 |
| Qwen3.8-27B | NVIDIA GB10 | NVFP4 | SGLang 0.5.22 | pp4388 / tg512 | 2,236 | 12.7 | 2026-10-30 |
| Qwen3.8-27B | NVIDIA GB10 | FP8 | vLLM 0.32.0 | pp4387 / tg512 | 2,112 | 8.5 | 2026-10-29 |
| Qwen3.8-27B | NVIDIA GB10 x2 (TP2) | FP8 | vLLM 0.32.0 | pp4384 / tg512 | 2,909 | 14.4 | 2026-10-29 |
| Ornith-1.5-35B-A3B | NVIDIA GB10 | NVFP4 | SGLang 0.5.22 | pp4328 / tg512 | 5,625 | 88.2 | 2026-10-30 |
| Ornith-1.5-35B-A3B | NVIDIA GB10 | NVFP4 | vLLM 0.32.0 | pp4336 / tg512 | 7,481 | 78.6 | 2026-10-29 |
| Ornith-1.5-35B-A3B | NVIDIA GB10 | GGUF UD-IQ4_XS | llama.cpp b11960 | pp4340 / tg512 | 2,690 | 66.5 | 2026-10-30 |
| Nanbeige4.3-33B | NVIDIA GB10 | NVFP4 | vLLM 0.32.0 | pp3952 / tg512 | 3,018 | 11.3 | 2026-10-30 |

## Mobile, tablet, and integrated GPU baselines

Measured by Xylolabs on Intel Arc B390 (`llama.cpp` Vulkan), Apple iPad M4 and M5 (`llama.cpp` Metal), Qualcomm Snapdragon 8 Elite Gen 5 (GenieX `llama.cpp` Hexagon NPU and Adreno GPU), and Qualcomm QCS6490 (`llama.cpp` Kryo CPU).

| Model | Platform | Accelerator | Engine | Precision | Test coordinate | Prefill (tok/s) | Decode (tok/s) | Date |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| Gemma-4-31B | Intel | Arc B390 | GPU | Q4_K_M | pp512 / tg128 d0 | 160.8 | 5.67 | 2026-11-19 |
| Gemma-4-E2B | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 1,851.9 | 40.59 | 2026-11-28 |
| Gemma-4-E2B | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 5,308.3 | 58.84 | 2026-11-28 |
| Gemma-4-E4B | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 516.9 | 24.48 | 2026-11-28 |
| Gemma-4-E4B | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 1,586.8 | 33.48 | 2026-11-28 |
| Llama-3.1-8B-Instruct | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 171.3 | 19.56 | 2026-11-28 |
| Llama-3.1-8B-Instruct | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 576.6 | 26.10 | 2026-11-28 |
| Qwen3-4B | Qualcomm Snapdragon | Snapdragon 8 Elite Gen 5 (SM8850) | GPU | GGUF Q4_0 / Q4_1 / Q6_K | pp512 d0 / tg128 d512 | 289.2 | 22.41 | 2026-11-12 |
| Qwen3-4B | Qualcomm Snapdragon | Snapdragon 8 Elite Gen 5 (SM8850) | NPU | GGUF Q4_0 / Q4_1 / Q6_K | pp512 d0 / tg128 d512 | 1,330.1 | 18.64 | 2026-11-12 |
| Qwen3.5-4B | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 325.3 | 30.80 | 2026-11-28 |
| Qwen3.5-4B | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | pp512 / tg128 d0 | 1,007.0 | 40.76 | 2026-11-28 |
| Qwen3.8-27B | Intel | Arc B390 | GPU | Q4_K_M | pp512 / tg128 d0 | 175.2 | 5.78 | 2026-12-08 |
| Qwen4-35B-A3B | Intel | Arc B390 | GPU | Q4_K_M | pp512 / tg128 d0 | 413.4 | 23.39 | 2026-12-08 |
| Sico-GUI-9B | Intel | Arc B390 | GPU | Q4_K_M | pp512 / tg128 d0 | 670.6 | 20.22 | 2026-12-08 |
| Qwen3.5-0.8B | Qualcomm QCS6490 | Qualcomm QCS6490 (Kryo CPU, 3 big cores) | CPU | GGUF Q4_0 | llama-bench | 124-154 | 18.90 | 2026-10-08 |
| Qwen3.5-2B | Qualcomm QCS6490 | Qualcomm QCS6490 (Kryo CPU, 3 big cores) | CPU | GGUF Q4_0 | llama-bench | 61-78 | 8.80 | 2026-10-08 |

## Speech workloads across platforms

Cross-hardware speech recognition and synthesis speeds measured by Xylolabs (lower RTF is faster; RTF below 1.0 runs faster than real time).

| Model | Hardware | Engine | Precision | Runtime | RTF | Quality metric | Date |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| Whisper-large-v3-turbo | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4-packed` | `tensix-runner` + `tensix-kernels` (traced) | 0.0200 | exact token IDs (41.7 W) | 2026-12-13 |
| Whisper-large-v3-turbo | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp8-packed` | `tensix-runner` (40 LibriSpeech clips) | 0.0239 | WER 1.38% | 2026-12-12 |
| Whisper-large-v3-turbo | Apple M5 Max | GPU | FP16 | `mlx-audio` 0.6.5 (English) | 0.0231 | WER 2.84% | 2026-12-07 |
| Whisper-large-v3-turbo | Apple M5 Max | GPU | FP16 | `mlx-audio` 0.6.5 (Korean) | 0.0179 | CER 2.47% | 2026-12-07 |
| Whisper-large-v3-turbo | Apple M4 | GPU | FP16 | `whisper.cpp` Metal (Korean / English) | 0.1751 / 0.2444 | CER 2.24% / WER 2.27% | 2026-11-23 |
| Whisper-large-v3-turbo | Qualcomm QCS6490 | NPU (HTP v68) | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (`burst`, Korean) | 0.90 | CER 3.1% (63 C) | 2026-10-04 |
| Whisper-large-v3 | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp8-packed` | `tensix-runner` + `tensix-kernels` (traced) | 0.0723 | exact token IDs (42.8 W) | 2026-12-13 |
| Whisper-large-v3 | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4-packed` | `tensix-runner` (40 LibriSpeech clips) | 0.0779 | WER 1.16% | 2026-12-12 |
| Whisper-large-v3 | Apple M4 | GPU | FP16 | `whisper.cpp` Metal (Korean / English) | 0.3107 / 0.3969 | CER 1.35% / WER 2.84% | 2026-11-23 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4` | `tensix-runner` + `tensix-kernels` (traced) | 0.312 | bit-exact vs eager (47.2 W) | 2026-12-13 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4` | `tensix-runner` + `tensix-kernels` (traced) | 0.421 | bit-exact vs eager (45.9 W) | 2026-12-13 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | Apple M4 | GPU | BF16 | `mlx-audio` 0.6.7 | 0.905 | CER 5.48% | 2026-11-24 |
| SenseVoice-Small | Qualcomm QCS6490 | Kryo CPU (4 big) | INT8 | `sherpa-onnx` 1.13.8 (40 Korean utterances) | 0.046 | CER 8.9% | 2026-10-04 |
| SenseVoice-Small | Raspberry Pi 5 (2.8 GHz) | Cortex-A76 CPU (4 thr) | INT8 | `sherpa-onnx` (40 Korean utterances) | 0.069 | same set | 2026-10-04 |
| Supertonic 3 | Qualcomm QCS6490 | Kryo CPU (4 big) | INT8 | `sherpa-onnx` (Korean paragraph) | 0.42 | round-trip CER 4.5-8.6% | 2026-10-04 |
| Supertonic 3 | Raspberry Pi 5 (2.8 GHz) | Cortex-A76 CPU | INT8 | `sherpa-onnx` (Korean paragraph) | 0.61 | same set | 2026-10-04 |
