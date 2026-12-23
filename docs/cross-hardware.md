# Cross-hardware comparison

Side-by-side results collected directly by Xylolabs across Tenstorrent Blackhole, NVIDIA H200, NVIDIA DGX Spark GB10, Apple Silicon (M5 Max, M4, iPad M5/M4), Intel Arc B390, Qualcomm Snapdragon 8 Elite Gen 5, QCS6490 DragonWing, and Raspberry Pi 5. Mobilint MLA100 (ARIES) and DEEPX DX-M1 appear in the NPU charts; their tables are in [npu-comparison.md](npu-comparison.md).
Third-party and vendor claims are excluded; every cell below comes from in-house hardware runs. LLM decode is at batch size 1 with plain autoregressive decode (multi-token prediction off), except where a non-autoregressive block decoder is separated below.

Machine-readable data: [cross-hardware-llm.csv](../data/cross-hardware-llm.csv). NPU-only model-by-model tables: [npu-comparison.md](npu-comparison.md). Chart generator: [render_charts.py](../scripts/render_charts.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/cross-hardware-same-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/cross-hardware-same-model-light.png">
  <img alt="Same-model LLM decode throughput across hardware" src="../assets/charts/cross-hardware-same-model-light.png" width="100%">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/npu-only-vision-speech-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/npu-only-vision-speech-by-model-light.png">
  <img alt="NPU-only vision, driving, and speech recognition benchmarks by model" src="../assets/charts/npu-only-vision-speech-by-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/memory-bandwidth-efficiency-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/memory-bandwidth-efficiency-light.png">
  <img alt="Batch-1 decode memory bandwidth efficiency as percentage of theoretical peak" src="../assets/charts/memory-bandwidth-efficiency-light.png" width="100%">
</picture>

## Plain autoregressive LLM decode throughput (`tg128 @ d0`, tokens per second)

Blackhole selection rule: each Blackhole column reports the highest-throughput exact-mode variant whose KL divergence relative to BF16 does not trail GGUF Q4_K_M (where KL is recorded; otherwise the fastest exact-mode export). Precision tags appear in every Blackhole cell. Two-chip TP2 `--kernels` runs (`Nemotron-3-Nano-30B-A3B` at `185.6`, `gpt-oss-20b` at `183.6`, `Qwen4-35B-A3B` at `80.3`, `Gemma-4-12B` at `58.0`) are in [tenstorrent-blackhole.md](tenstorrent-blackhole.md) and `cross-hardware-llm.csv`. NVIDIA H200 and Apple M4 use `llama.cpp` GGUF Q4_K_M (`MXFP4` for `gpt-oss-20b` on Apple Silicon); Apple M5 Max reports both `llama.cpp` Metal GGUF Q4_K_M and `mlx-lm 0.32.3.dev27` 4-bit.

| Model | Blackhole 1c (TT-NN ops) | Blackhole 1c (`--kernels`) | Blackhole 4c TP4 (`--kernels`) | Apple M4 (GGUF) | Apple M5 Max (GGUF) | Apple M5 Max (MLX 4-bit) | NVIDIA H200 (GGUF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 44.9 (`bfp4-mlp-packed`) | - | - | 36.4 | 161.2 | 182.4 | 329.6 |
| Qwen3-8B | 30.9 (`bfp4`) | 68.9 (`bfp4-packed`) | 86.5 (`bfp4-packed`) | 20.4 | 86.0 | 108.3 | 258.1 |
| Qwen3-14B | 19.5 (`bfp4`) | - | 74.5 (`bfp4-packed`) | - | - | - | - |
| Qwen3-32B | 9.2 (`bfp4`) | - | 45.3 (`bfp4`) | - | - | - | - |
| Qwen3.5-0.8B | 46.0 (`bfp4`) | - | - | - | - | 556.8 | - |
| Qwen3.5-2B | 41.3 (`bfp4`) | - | - | 65.0 | 247.5 | 337.1 | 493.0 |
| Qwen3.5-4B | 30.6 (`bfp8`) | - | - | - | - | 168.3 | 293.6 |
| Qwen3.5-9B | 24.8 (`bfp4`) | 37.5 (`bfp4-packed`) | 124.1 (`bfp4-packed`) | - | 76.8 | 91.9 | 234.8 |
| Qwen3.5-27B | 9.4 (`bfp4`) | - | 51.3 (`bfp4-packed`) | 5.8 | 26.0 | 33.1 | 84.0 |
| Qwen3.6-35B-A3B | 12.3 (`bfp4`) | - | 97.9 (`bfp4-packed`) | 29.3 | 118.5 | 127.9 | 256.7 |
| Qwen3.8-27B | 9.7 (`bfp4-packed`) | - | 51.6 (`bfp4-packed`) | - | 26.6 | 33.8 | - |
| Qwen4-35B-A3B | 7.6 (`bfp4`) | 74.4 (`bfp4`) | 75.4 (`bfp4`) | - | 89.6 | 75.9 | - |
| Gemma-4-E2B | 41.2 (`bfp4`) | 80.3 (`bfp4-packed`) | - | - | 162.8 | 174.1 | 344.4 |
| Gemma-4-E4B | - | 52.9 (`bfp4-packed`) | - | - | 89.4 | 106.5 | 233.0 |
| Gemma-4-12B | 18.5 (`bfp4-packed`) | 45.5 (`bfp4-packed`) | 37.6 (`bfp8`) | 13.2 | 54.0 | 63.2 | 156.8 |
| Gemma-4-26B-A4B | 19.0 (`bfp4-packed`) | 51.9 (`bfp4-mlp-packed`) | - | 31.0 | 119.1 | 130.0 | 242.0 |
| Gemma-4-31B | 9.8 (`bfp4`) | 14.3 (`bfp4`) | 35.6 (`bfp4`) | 4.9 | 22.7 | 25.3 | 80.5 |
| Llama-3.1-8B-Instruct | 33.7 (`bfp4`) | 57.0 (`bfp4-packed`) | 106.0 (`bfp8-packed`) | 20.6 | 88.7 | 111.8 | 271.0 |
| Mistral-7B-Instruct-v0.3 | 35.1 (`bfp4-packed`) | - | 124.1 (`bfp4-packed`) | 22.0 | 94.3 | 116.0 | 283.5 |
| Phi-4 | 21.6 (`bfp4`) | 30.6 (`bfp4-packed`) | 65.2 (`bfp4-packed`) | 11.2 | 49.8 | - | 174.4 |
| Phi-4-mini-instruct | 50.2 (`bfp4-packed`) | - | - | 37.1 | 143.2 | 165.9 | - |
| Nanbeige4.3-33B | 10.1 (`bfp4`) | - | - | 4.9 | - | 28.6 | 83.5 |
| GLM-4.7-Flash | - | - | 56.5 (`bfp4`) | 32.2 | 104.0 | 98.7 | - |
| gpt-oss-20b | 3.8 (`bfp8`) | 127.6 (`bfp4-packed`) | 180.2 (`bfp8-packed`) | 36.1 | 156.7 | 165.0 | 322.0 |
| Granite-4.2-8B | 31.8 (`bfp4-packed`) | - | - | 18.7 | 77.9 | 77.4 | 237.2 |
| Granite-4.2-30B | 10.2 (`bfp4`) | - | - | 5.6 | 27.2 | - | 87.5 |
| Ornith-1.5-35B-A3B | 13.3 (`text-bfp4`) | - | - | 33.7 | 143.2 | 125.5 | - |

Blackhole four-chip TP4 runs (`tensix-runner` before v0.2.0) use a raised 180 W/chip TDP limit (`1,350 MHz`), except stock 125 W `Gemma-4-31B` (`35.6` d0; 180 W Ring reaches `37.9` sustained `tg256`). Of the single-chip `--kernels` runs, `Qwen3-8B`, `Qwen4-35B-A3B`, `Gemma-4-12B` and `gpt-oss-20b` use 180 W and the other seven 125 W.

## Plain autoregressive LLM prompt prefill throughput (`pp512 @ d0`, tokens per second)

| Model | Blackhole 1c (TT-NN ops) | Blackhole 1c (`--kernels`) | Blackhole 4c TP4 (`--kernels`) | Apple M4 (GGUF) | Apple M5 Max (GGUF) | Apple M5 Max (MLX 4-bit) | NVIDIA H200 (GGUF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 7,197.0 (`bfp4-mlp-packed`) | - | - | 400.4 | 5,085.9 | 6,163.6 | - |
| Qwen3-8B | 4,727.0 (`bfp4`) | 3,863.7 (`bfp4-packed`) | 7,859.3 (`bfp4-packed`) | 227.5 | 2,789.7 | 3,469.6 | - |
| Qwen3-14B | 2,835.0 (`bfp4`) | - | 4,923.5 (`bfp4-packed`) | - | - | - | - |
| Qwen3-32B | 1,219.0 (`bfp4`) | - | 2,462.2 (`bfp4`) | - | - | - | - |
| Qwen3.5-0.8B | 10,822.0 (`bfp4`) | - | - | - | - | 21,899.8 | - |
| Qwen3.5-2B | 8,628.0 (`bfp4`) | - | - | 996.4 | 9,841.9 | 12,943.6 | - |
| Qwen3.5-4B | 4,393.0 (`bfp8`) | - | - | - | - | 6,088.0 | - |
| Qwen3.5-9B | 3,291.0 (`bfp4`) | - | 5,667.3 (`bfp4-packed`) | - | 2,515.7 | 3,414.0 | 8,401.3 |
| Qwen3.5-27B | 1,168.0 (`bfp4`) | - | 2,158.0 (`bfp4-packed`) | 61.4 | 758.0 | 1,009.8 | 2,642.3 |
| Qwen3.6-35B-A3B | 1,534.0 (`bfp4`) | - | 2,947.4 (`bfp4-packed`) | 445.0 | 3,258.4 | 4,264.7 | - |
| Qwen3.8-27B | 1,174.0 (`bfp4-packed`) | - | 2,231.0 (`bfp4-packed`) | - | 711.5 | 1,034.9 | - |
| Qwen4-35B-A3B | 1,074.0 (`bfp4`) | 1,453.0 (`bfp4`) | 1,851.8 (`bfp4`) | - | 2,467.0 | 2,824.9 | - |
| Gemma-4-E2B | 7,856.0 (`bfp4`) | 3,679.8 (`bfp4-packed`) | - | - | 18,931.9 | 19,237.2 | - |
| Gemma-4-E4B | - | 2,891.5 (`bfp4-packed`) | - | - | 6,998.9 | 7,643.1 | - |
| Gemma-4-12B | 2,675.0 (`bfp4-packed`) | 2,188.7 (`bfp4-packed`) | 3,996.4 (`bfp8`) | 143.3 | 1,719.1 | 1,966.1 | - |
| Gemma-4-26B-A4B | 1,719.0 (`bfp4-packed`) | 2,274.5 (`bfp4-mlp-packed`) | - | 402.4 | 3,707.6 | 4,316.5 | 9,723.9 |
| Gemma-4-31B | 1,079.0 (`bfp4`) | 882.7 (`bfp4`) | 1,517.9 (`bfp4`) | 52.4 | 644.8 | 565.6 | - |
| Llama-3.1-8B-Instruct | 4,710.0 (`bfp4`) | 1,545.5 (`bfp4-packed`) | 7,014.8 (`bfp8-packed`) | 229.2 | 2,802.0 | 3,560.9 | 10,095.9 |
| Mistral-7B-Instruct-v0.3 | 4,819.0 (`bfp4-packed`) | - | 8,030.0 (`bfp4-packed`) | 229.2 | 2,808.8 | 3,538.6 | - |
| Phi-4 | 2,609.0 (`bfp4`) | 2,503.1 (`bfp4-packed`) | 4,381.8 (`bfp4-packed`) | 110.1 | 1,489.7 | - | - |
| Phi-4-mini-instruct | 8,389.0 (`bfp4-packed`) | - | - | 444.1 | 5,606.4 | 7,060.3 | - |
| Nanbeige4.3-33B | 672.0 (`bfp4`) | - | - | 51.7 | - | 768.4 | 2,449.1 |
| GLM-4.7-Flash | - | - | 616.4 (`bfp4`) | 343.4 | 2,903.9 | 3,500.2 | - |
| gpt-oss-20b | 141.0 (`bfp8`) | - | 996.6 (`bfp8-packed`) | 462.2 | 3,938.7 | 4,772.7 | 10,620.1 |
| Granite-4.2-8B | 4,176.0 (`bfp4-packed`) | - | - | 198.7 | 2,424.9 | 2,962.7 | 8,648.7 |
| Granite-4.2-30B | 1,338.0 (`bfp4`) | - | - | 55.1 | 725.5 | - | 2,697.3 |
| Ornith-1.5-35B-A3B | 1,519.0 (`text-bfp4`) | - | - | 432.1 | 3,211.1 | 4,167.0 | - |

### Non-autoregressive block-diffusion reference (FLUNG-8B)

`FLUNG-8B` uses a parallel block-diffusion decoder (`block 128/128`), not single-token autoregressive decode, so it is reported separately from the tables above.

| Model | Hardware | Precision | Runtime | pp512 (tok/s) | tg128 d0 (tok/s) | Date |
| --- | --- | --- | --- | ---: | ---: | --- |
| FLUNG-8B | Blackhole p300c (1 chip) | `bfp8` | `tensix-runner` before v0.2.0 (eager) | 75.0 | 230.4 | 2026-12-12 |
| FLUNG-8B | Apple M5 Max | MLX 4-bit | `flung_mlx.py`, MLX 0.32.5, Metal | 3,399.8 | 57.4 | 2026-12-06 |

## Decode power and energy per token (Blackhole chip Vcore vs NVIDIA H200 GPU board)

Power measurement scope: Blackhole p300c reports chip Vcore power (`TT-KMD hwmon power1_input` summed across active chips at 4 Hz over dedicated `tg512` or `tg256` windows), whereas NVIDIA H200 reports full GPU board power (`nvidia-smi power.draw.instant` via NVML at 100 ms / 10 Hz on the active GPU during `llama-bench tg128 d0 -r 10`). Because board power includes HBM, VRMs, and board overhead that chip Vcore omits, the two energy columns are not same-scope like-for-like comparisons; wall-plug power was not captured for either system. Power telemetry was not recorded on NVIDIA DGX Spark, Apple Silicon, Intel Arc B390, Snapdragon 8 Elite Gen 5, QCS6490 DragonWing, or Raspberry Pi 5.

| Model | Blackhole config | Blackhole tg128 d0 (tok/s) | Blackhole power-run tg (tok/s) | Blackhole chip power (W) | Blackhole chip energy (J/token) | NVIDIA H200 tg128 d0 (tok/s) | NVIDIA H200 board power (W) | NVIDIA H200 board energy (J/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 1 chip (`bfp4-mlp-packed`, 125 W TDP) | 44.90 | 43.72 | 64.3 | 1.470 | 329.63 | 380.1 | 1.153 |
| Qwen3-8B | 1 chip `--kernels` (`bfp4-packed`, 180 W TDP) | 63.14 | 67.52 | 82.2 | 1.218 | 258.10 | 469.5 | 1.819 |
| Qwen3-8B | 4 chips TP4 (`bfp4-packed`, 180 W TDP) | 86.46 | 98.67 | 207.8 | 2.106 | 258.10 | 469.5 | 1.819 |
| Qwen3.5-4B | 1 chip (`bfp8`, 125 W TDP) | 30.60 | 29.80 | 51.6 | 1.740 | 293.55 | 371.2 | 1.264 |
| Qwen3.5-27B | 4 chips TP4 (`bfp4-packed`, 180 W TDP) | 51.32 | 51.38 | 234.4 | 4.563 | 84.00 | 524.0 | 6.239 |
| Qwen3.5-27B | 1 chip (`bfp4`, 125 W TDP) | 9.40 | 9.37 | 61.7 | 6.590 | 84.00 | 524.0 | 6.239 |
| Qwen3.6-35B-A3B | 4 chips TP4 (`bfp4-packed`, 180 W TDP) | 97.86 | 97.67 | 167.2 | 1.712 | 256.68 | 283.3 | 1.104 |
| Gemma-4-E2B | 1 chip `--kernels` (`bfp4-packed`, 125 W TDP) | 80.28 | 81.65 | 46.3 | 0.567 | 344.45 | 258.6 | 0.751 |
| Gemma-4-E4B | 1 chip `--kernels` (`bfp4-packed`, 125 W TDP) | 52.87 | 53.04 | 56.4 | 1.071 | 232.97 | 334.2 | 1.434 |
| Gemma-4-12B | 1 chip `--kernels` (`bfp4-packed`, 180 W TDP) | 45.53 | 46.67 | 74.1 | 1.587 | 156.80 | 462.8 | 2.952 |
| Gemma-4-12B | 2 chips TP2 (`bfp4-packed`, 180 W TDP) | 58.04 | 60.34 | 116.7 | 1.934 | 156.80 | 462.8 | 2.952 |
| Gemma-4-26B-A4B | 1 chip `--kernels` (`bfp4-mlp-packed`, 125 W TDP) | 51.85 | 53.24 | 48.0 | 0.902 | 242.02 | 324.8 | 1.342 |
| Gemma-4-31B | 1 chip `--kernels` (`bfp4`, 125 W TDP) | 14.26 | 14.55 | 75.6 | 5.199 | 80.53 | 557.6 | 6.925 |
| Gemma-4-31B | 4 chips TP4 (`bfp4`, 125 W TDP) | 35.65 | 35.37 | 248.0 | 7.010 | 80.53 | 557.6 | 6.925 |
| Mistral-7B-Instruct-v0.3 | 4 chips TP4 (`bfp4-packed`, 180 W TDP) | 124.11 | 126.84 | 208.0 | 1.640 | 283.48 | 479.2 | 1.690 |
| Phi-4 | 1 chip `--kernels` (`bfp4-packed`, 125 W TDP) | 30.55 | 31.27 | 67.4 | 2.155 | 174.38 | 581.8 | 3.336 |
| Phi-4 | 4 chips TP4 (`bfp4-packed`, 180 W TDP) | 65.25 | 64.36 | 234.2 | 3.639 | 174.38 | 581.8 | 3.336 |
| Nanbeige4.3-33B | 1 chip (`bfp4`, 125 W TDP) | 10.10 | 10.08 | 62.9 | 6.240 | 83.52 | 581.7 | 6.964 |
| Granite-4.2-30B | 1 chip (`bfp4`, 125 W TDP) | 10.20 | 10.17 | 65.2 | 6.410 | 87.50 | 562.9 | 6.432 |

## NVIDIA DGX Spark (GB10, 128 GB unified memory)

Measured on single-node GB10 and dual-node GB10 x2 (tensor parallel) at batch size 1 with roughly 4K-token prompts and 512-token generation (plain decode, MTP off; power not instrumented).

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

## Mobile, tablet, embedded CPU, and integrated GPU baselines

Measured by Xylolabs on Intel Arc B390 (`llama.cpp b12503` / `b13070` Vulkan), Apple iPad M4 and M5 (`PocketPal 1.24.0` `llama.rn` Metal), Qualcomm Snapdragon 8 Elite Gen 5 (`GenieX 0.10.0` `llama_cpp 19cce69` Hexagon NPU and Adreno GPU), and QCS6490 DragonWing (`llama.cpp b13171` and `b9acf13` Kryo CPU, `onnxruntime-qnn 2.9.0` Hexagon NPU; power not instrumented).

| Model | Platform | Accelerator | Engine | Precision | Runtime | Test coordinate | Prefill (tok/s) | Decode (tok/s) | Date |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| Gemma-4-31B | Intel | Arc B390 | GPU | Q4_K_M | llama.cpp b12503 Vulkan | pp512 / tg128 d0 | 160.8 | 5.67 | 2026-11-19 |
| Gemma-4-E2B | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 1,851.9 | 40.59 | 2026-11-28 |
| Gemma-4-E2B | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 5,308.3 | 58.84 | 2026-11-28 |
| Gemma-4-E4B | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 516.9 | 24.48 | 2026-11-28 |
| Gemma-4-E4B | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 1,586.8 | 33.48 | 2026-11-28 |
| Llama-3.1-8B-Instruct | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 171.3 | 19.56 | 2026-11-28 |
| Llama-3.1-8B-Instruct | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 576.6 | 26.10 | 2026-11-28 |
| Qwen3-4B | Qualcomm Snapdragon | Snapdragon 8 Elite Gen 5 (SM8850) | GPU | GGUF Q4_0 / Q4_1 / Q6_K | GenieX 0.10.0 llama_cpp 19cce69 GPUOpenCL Adreno840v2 | pp512 d0 / tg128 d512 | 289.2 | 22.41 | 2026-11-12 |
| Qwen3-4B | Qualcomm Snapdragon | Snapdragon 8 Elite Gen 5 (SM8850) | NPU | GGUF Q4_0 / Q4_1 / Q6_K | GenieX 0.10.0 llama_cpp 19cce69 HTP0 Hexagonv81 sustained_high_performance | pp512 d0 / tg128 d512 | 1,330.1 | 18.64 | 2026-11-12 |
| Qwen3.5-4B | Apple iPad | Apple iPad M4 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 325.3 | 30.80 | 2026-11-28 |
| Qwen3.5-4B | Apple iPad | Apple iPad M5 | GPU | GGUF Q4_K_M | PocketPal 1.24.0 (llama.rn) | pp512 / tg128 d0 | 1,007.0 | 40.76 | 2026-11-28 |
| Qwen3.8-27B | Intel | Arc B390 | GPU | Q4_K_M | llama.cpp b13070 Vulkan | pp512 / tg128 d0 | 175.2 | 5.78 | 2026-12-08 |
| Qwen4-35B-A3B | Intel | Arc B390 | GPU | Q4_K_M | llama.cpp b13070 Vulkan | pp512 / tg128 d0 | 413.4 | 23.39 | 2026-12-08 |
| Sico-GUI-9B | Intel | Arc B390 | GPU | Q4_K_M | llama.cpp b13070 Vulkan | pp512 / tg128 d0 | 670.6 | 20.22 | 2026-12-08 |
| Qwen3.5-0.8B | QCS6490 DragonWing | QCS6490 DragonWing (Kryo CPU, 3 big cores) | CPU | GGUF Q4_0 | llama.cpp b9acf13 (dotprod + KleidiAI) | llama-bench default tg / short-prompt pp | 124-154 | 18.90 | 2026-10-08 |
| Qwen3.5-2B | QCS6490 DragonWing | QCS6490 DragonWing (Kryo CPU, 3 big cores) | CPU | GGUF Q4_0 | llama.cpp b9acf13 (dotprod + KleidiAI) | llama-bench default tg / short-prompt pp | 61-78 | 8.80 | 2026-10-08 |
| Kanana-2-o-1.3b | QCS6490 DragonWing | QCS6490 DragonWing (Kryo CPU, 4 big cores) | CPU | GGUF Q4_K_M | llama.cpp b13171 | pp128 / tg32 d0 | 86.4 | 19.71 | 2026-12-13 |
| Kanana-2-o-1.3b | QCS6490 DragonWing | QCS6490 DragonWing (Hexagon HTP v68 NPU) | NPU | W4A16 + UINT8 KV + W8 head | onnxruntime-qnn 2.9.0 (QNN 2.53.0, burst) | pp128 / tg32 d0 (ctx 1024) | 130.5 | 6.95 | 2026-12-13 |
| Kanana-2-o-1.3b | QCS6490 DragonWing | QCS6490 DragonWing (Hexagon HTP v68 NPU) | NPU | W4A16 + UINT16 KV + W8 head | onnxruntime-qnn 2.9.0 (QNN 2.53.0, burst) | pp128 / tg32 d0 (ctx 1024) | 132.5 | 5.92 | 2026-12-13 |
| Nanbeige4.3-3B | QCS6490 DragonWing | QCS6490 DragonWing (Kryo CPU, 4 big cores) | CPU | GGUF Q4_K_M | llama.cpp b13171 | pp128 / tg32 d0 | 18.6 | 4.24 | 2026-12-13 |
| Nanbeige4.3-3B | QCS6490 DragonWing | QCS6490 DragonWing (Hexagon HTP v68 NPU) | NPU | QuaRot + W4A16 + L1/L20/L21-W8 + UINT8 KV | onnxruntime-qnn 2.9.0 (QNN 2.53.0, burst) | pp128 / tg32 d0 (ctx 1024, 22Lx2 looped) | 58.4 | 2.84 | 2026-12-13 |

## Speech and audio workloads across platforms

Cross-hardware speech recognition, audio encoding, and speech synthesis speeds collected by Xylolabs (lower RTF is faster; RTF below 1.0 runs faster than real time). Rows use different evaluation datasets and clip durations as tagged in the `Dataset / audio length` column and should only be compared across identical datasets.

### Speech recognition (ASR) and audio encoders

| Model | Hardware | Engine | Precision | Runtime | Dataset / audio length | RTF | Quality / fidelity | Date |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| Whisper-large-v3-turbo | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4-packed` | `tensix-runner` + `tensix-kernels` (traced) | 2 warm 30 s windows | 0.0200 | exact token IDs vs eager (41.7 W chip) | 2026-12-13 |
| Whisper-large-v3-turbo | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp8-packed` | `tensix-runner` (eager) | 40 LibriSpeech test-clean clips (362 s EN) | 0.0229 | WER 1.38% | 2026-12-19 |
| Whisper-large-v3-turbo | Apple M5 Max | GPU | FP16 | `mlx-audio` 0.6.5 | English ASR test set | 0.0231 | WER 2.84% | 2026-12-07 |
| Whisper-large-v3-turbo | Apple M5 Max | GPU | FP16 | `mlx-audio` 0.6.5 | Korean ASR test set | 0.0179 | CER 2.47% | 2026-12-07 |
| Whisper-large-v3-turbo | Apple M4 | GPU | FP16 | `whisper.cpp` Metal | Korean / English ASR sets | 0.1751 / 0.2444 | CER 2.24% / WER 2.27% | 2026-11-23 |
| Whisper-large-v3-turbo | QCS6490 DragonWing | NPU (HTP v68) | AI Hub `w8a16` (vendor-prebuilt) | `onnxruntime-qnn` 2.6.0 (`burst`) | 40 Korean utterances (~1.7 s mean) | 0.90 | CER 3.1% (63 C) | 2026-10-04 |
| Whisper-large-v3 | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp8-packed` | `tensix-runner` + `tensix-kernels` (traced) | 2 warm 30 s windows | 0.0723 | exact token IDs vs eager (42.8 W chip) | 2026-12-13 |
| Whisper-large-v3 | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4-packed` | `tensix-runner` (eager) | 40 LibriSpeech test-clean clips (362 s EN) | 0.0751 | WER 1.16% | 2026-12-19 |
| Whisper-large-v3 | Apple M4 | GPU | FP16 | `whisper.cpp` Metal | Korean / English ASR sets | 0.3107 / 0.3969 | CER 1.35% / WER 2.84% | 2026-11-23 |
| Kanana-2-o-1.3b Audio Tower v2 | QCS6490 DragonWing | NPU (HTP v68) | Custom QNN `W8A16` | `onnxruntime-qnn` 2.9.0 (QNN 2.53.0) | 5.12 s audio window | 0.0125 | cosine 0.9907 vs FP32 (63.9 ms, 48.9 C) | 2026-12-13 |
| SenseVoice-Small | QCS6490 DragonWing | Kryo CPU (4 big) | INT8 | `sherpa-onnx` 1.13.8 | 40 Korean utterances (~1.7 s mean) | 0.046 | CER 8.9% (79 ms) | 2026-10-04 |
| SenseVoice-Small | Raspberry Pi 5 (2.8 GHz) | Cortex-A76 CPU (4 thr) | INT8 | `sherpa-onnx` | 40 Korean utterances (~1.7 s mean) | 0.069 | same set (119 ms) | 2026-10-04 |

### Text-to-speech (TTS)

| Model | Hardware | Engine | Precision | Runtime | Dataset / audio length | RTF | Quality / fidelity | Date |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4` | `tensix-runner` + `tensix-kernels` (traced) | English prompt (7.60 s audio) | 0.312 | bit-exact vs eager (47.2 W chip) | 2026-12-13 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | Tenstorrent Blackhole p300c (1 chip) | NPU | `bfp4` | `tensix-runner` + `tensix-kernels` (traced) | English prompt (6.24 s audio) | 0.421 | bit-exact vs eager (45.9 W chip) | 2026-12-13 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | Apple M4 | GPU | BF16 | `mlx-audio` 0.6.7 | Korean / English TTS set | 0.905 | CER 5.48% | 2026-11-24 |
| Supertonic 3 | QCS6490 DragonWing | Kryo CPU (4 big) | INT8 | `sherpa-onnx` | Korean 4-sentence paragraph (13.3 s) | 0.42 | round-trip CER 4.5-8.6% | 2026-10-04 |
| Supertonic 3 | Raspberry Pi 5 (2.8 GHz) | Cortex-A76 CPU | INT8 | `sherpa-onnx` | Korean 4-sentence paragraph (13.3 s) | 0.61 | same set | 2026-10-04 |
