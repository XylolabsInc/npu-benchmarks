# Measurement Methodology and Hardware Specifications

Every table and CSV in `XylolabsInc/npu-benchmarks` records physical measurements collected directly on Xylolabs hardware. Vendor claims, theoretical projections, and third-party community numbers are omitted from data files.

## Execution rules

1. Plain autoregressive decode (batch size 1, multi-token prediction disabled) is used for all headline LLM rows so platforms compare on identical token-generation semantics.
2. Standard prompt and generation coordinates follow `llama-bench` conventions: `pp512` (512-token prompt prefill from depth 0), `tg128 d0` (128 generated tokens from depth 0), and `tg128 d4096` (128 generated tokens at a 4,096-token KV cache depth). Where a serving engine or model uses a different prompt or generation length (such as DGX Spark 4K-prompt `tg512` runs), the exact coordinate is stated in the row.
3. On Tenstorrent Blackhole, all headline tables use exact decode accumulation (`TENSIX_DECODE_PROGRAM=exact`, the default in `tensix-runner`). Uncalibrated fast-mode accumulation (`TENSIX_DECODE_PROGRAM=fast`) is excluded.
4. On-device execution keeps embeddings, transformer blocks, LM head, argmax, and MoE routing on the accelerator; the host performs only tokenization, scheduling, and I/O.
5. Only models compiled, ported, or quantized by Xylolabs (or standard open runtimes evaluated directly on our own machines) are reported. Precompiled third-party binaries on DEEPX DX-M1 are excluded.

## Power and energy telemetry

| Platform | Telemetry source | Sampling & calculation |
| --- | --- | --- |
| Tenstorrent Blackhole p300c | TT-KMD `hwmon` `power1_input` summed across active chips | Polled at 4 Hz over dedicated steady-state decode windows (`1,536` tokens on 1c/2c/stock-4c; `768` tokens on 4c `--kernels`); `Decode power (W) = total_energy_j / decode_seconds`, `Energy (J/token) = total_energy_j / tokens` |
| NVIDIA H200 | NVML GPU board power | Polled during `llama-bench` steady-state decode and prefill windows; `Energy (J/token) = mean_power_w / tok_s` |
| Qualcomm QCS6490 | Thermal zones & RSS | SoC thermal peak (C) and process resident set size (GB) recorded per run; board power not instrumented |

## Accuracy and parity protocols

| Workload | Accuracy and parity checks |
| --- | --- |
| Tenstorrent Blackhole LLMs (exact baseline & 4c stock) | 3-layer PCC (`layers 0, mid, last`) and 32-step teacher-forced greedy parity (`tensix-runner pcc --greedy 32`) against a CPU FP32 `transformers` reference built from the identical quantized weights (ties counted when the top two BF16 logits lie within one BF16 step). Model-card KL divergence and top-1 agreement use BF16 and GGUF Q4_K_M references. |
| Tenstorrent Blackhole LLMs (`--kernels` 1c Wave 3 & 4c TP4) | 32/32 eager-versus-traced token parity on device plus qualitative completion sanity checks; runs with degenerate outputs are excluded. |
| Tenstorrent Blackhole experimental 4c MoE (100B to 320B) | Multi-layer hidden-state PCC and final logits PCC / top-1 / top-5 overlap against PyTorch FP32 reference; full-model KL and answer evaluations remain pending and rows are explicitly labeled experimental. |
| Whisper ASR | Word error rate (WER) on 40 LibriSpeech test-clean clips (362.0 s, 945 words) on Blackhole; character error rate (CER) on 40 Korean utterances on QCS6490; traced Blackhole runs confirm bit-exact token IDs against eager mode. |
| Qwen3-TTS & Korean TTS | Warm real-time factor (RTF = synthesis wall time / audio duration), bit-exact audio-code parity vs eager mode on Blackhole, and round-trip ASR CER on QCS6490. |
| GR00T-N1.7-3B VLA | Paired closed-loop task success rate in MuJoCo 3.3.1 EGL across 100 LIBERO-Spatial and 50 LIBERO-10 Long episodes per arm (1,350 total episodes) with identical seeds and flow-matching noise per chunk, plus open-loop action nRMSE and end-effector trajectory drift. |

## Hardware specifications

| Platform | Compute hardware | Memory | Host / OS & software stack |
| --- | --- | --- | --- |
| Tenstorrent TT-QuietBox 2 | 4 x Blackhole p300c (2 dual-chip boards, 11 x 10 Tensix cores/chip, 2 x 400G links/ring edge) | 32 GB GDDR6/chip (128 GB total, ~512 GB per second/chip) | x86-64 Linux (32 threads, 249 GiB RAM, Ubuntu 24.04.5 LTS, kernel `7.0.0-44-generic`), TT-KMD 2.12.0, firmware 19.15.0, TT-NN 0.83.0, SFPI 7.96.0 |
| Qualcomm QCS6490 (Radxa Dragon Q6A) | Hexagon HTP v68 NPU (12 TOPS), 4 x Cortex-A78 (2.4 to 2.71 GHz) + 4 x Cortex-A55 (1.96 GHz) | 12 GB RAM, 128 GB UFS | Radxa OS R2 (Ubuntu 24.04.4 LTS, kernel `6.18.2-3-qcom`), `onnxruntime-qnn` 2.6.0 (QAIRT 2.50.40), `sherpa-onnx` 1.13.8, `llama.cpp` `b9acf13` |
| DEEPX DX-M1 | M.2 2280 NPU (25 TOPS INT8, 3 cores at 1,000 MHz, PCIe Gen3 x4) | 3.92 GiB LPDDR5 | x86-64 Linux, DX-RT v3.5.0, firmware v2.7.6, `dx-com` v2.5.1 (custom Xylolabs ports in progress) |
| NVIDIA H200 | 1 x NVIDIA H200 SXM GPU | 141 GB HBM3e | Linux x86-64, CUDA, `llama.cpp` (`b12360` / `cd959ba`) |
| NVIDIA DGX Spark | 1 x or 2 x NVIDIA GB10 Grace Blackwell Superchip | 128 GB unified LPDDR5X per node | Linux ARM64, `vLLM` 0.32.0, `SGLang` 0.5.22, `llama.cpp` `b11960` |
| Apple M5 Max / M4 | Apple Silicon integrated GPU (Metal) | Unified memory | macOS, `llama.cpp` Metal, `mlx-lm` 0.32.x, `mlx-audio` 0.6.x, `whisper.cpp` Metal |
| Apple iPad M5 / M4 | Apple Silicon mobile GPU (Metal) | Unified memory | iPadOS, `llama.cpp` Metal |
| Intel Arc B390 | Integrated Xe GPU (Vulkan) | Shared system memory | Linux, `llama.cpp` Vulkan |
| Qualcomm Snapdragon 8 Elite Gen 5 | Hexagon NPU & Adreno GPU (`SM8850`) | Mobile LPDDR5X | Android, GenieX 0.10.0 `llama.cpp` |
| Raspberry Pi 5 | 4 x Cortex-A76 CPU (2.8 GHz overclock) | 8 GB LPDDR4X | Debian 13 ARM64, `sherpa-onnx`, `whisper.cpp`, `onnxruntime` |
