# Measurement methodology and hardware specifications

Every table and CSV in `XylolabsInc/npu-benchmarks` records measurements collected directly on Xylolabs hardware (plus the explicitly labeled MuJoCo quantization-grid simulation for GR00T-N1.7-LIBERO). One set of vendor-published numbers appears beside our own: DEEPX's figures for its DX-M1 LLM Software v0.4.3 alpha, from [DEEPX's community post](https://community.deepx.ai/t/dx-m1-llm-vlm-benchmark-results-alpha-dx-m1-llm-software-v0-4-3/88), measured by DEEPX on a different host. In `data/stock-vs-ours.csv` they are the `stock_value` of 51 rows whose `stock_stack` names v0.4.3, with `same_host` and `like_for_like` set to `no`, and they are not charted. In `data/deepx-dx-m1-open-runtime.csv`, 47 rows quote them in `conditions` as `DEEPX v0.4.3`; the measured columns hold only our results. Projections and community numbers are left out.

## Execution rules

1. Plain autoregressive decode (batch size 1, multi-token prediction disabled) is used for all headline LLM rows so platforms compare on identical token-generation semantics. Non-autoregressive block-diffusion decoders (`flung-8b`) are separated from autoregressive comparison tables.
2. Standard prompt and generation coordinates follow `llama-bench` conventions: `pp512` (512-token prompt prefill from depth 0), `tg128 d0` (128 generated tokens from depth 0), and `tg128 d4096` (128 generated tokens at a 4,096-token KV cache depth). Where a serving engine or embedded baseline uses a different prompt or generation length (such as DGX Spark 4K-prompt `tg512` or QCS6490 DragonWing `pp128 / tg32 d0`), the exact coordinate is stated in the row.
3. On Tenstorrent Blackhole, all tables use exact decode accumulation (`TENSIX_DECODE_PROGRAM=exact`, the default in `tensix-runner`). Fast-mode accumulation (`TENSIX_DECODE_PROGRAM=fast`) is excluded, except in three marked rows of the experimental four-chip table (NemoChonk-Nano-95B, NemoChonk-Flash-422B and Devstral-2-123B), which use the default settings of their `tt-strata` runners.
4. On-device execution keeps embeddings, transformer blocks, LM head, argmax, and MoE routing on the accelerator; the host performs only tokenization, scheduling, and I/O.
5. Primary accelerator entries cover models compiled, ported, or quantized by Xylolabs (or standard open runtimes evaluated directly on our own machines). Precompiled third-party SDK binaries are excluded as primary entries (including on DEEPX DX-M1); where a vendor-prebuilt SDK binary is kept alongside custom ports as a speech baseline on QCS6490 DragonWing (Qualcomm AI Hub Whisper `w8a16`), it is separated into its own labeled reference subsection rather than headlined as a Xylolabs port.

## Power and energy telemetry

Power scopes differ across platforms and are tagged per row in `cross-hardware-llm.csv` (`power_scope`). Chip Vcore power and full GPU board power are not like-for-like scopes because board telemetry includes memory, VRMs, and board overhead that chip Vcore excludes.

| Platform | Power scope | Telemetry source | Sampling & calculation |
| --- | --- | --- | --- |
| Tenstorrent Blackhole p300c | Chip Vcore (`chip_vcore_hwmon_4hz`) | TT-KMD `hwmon` `power1_input` summed across active chips | Polled at 4 Hz (10 Hz for Devstral-2-123B and the 2026-12-14/15 rows of the experimental four-chip table, over their `tg128` runs) over dedicated steady-state decode windows (`1,536` tokens via `--pp 32 --tg 512 --repeat 3` on 1c/2c/stock-4c; `768` tokens via `tg256 --repeat 3` on 4c `--kernels`); `Chip power (W) = total_energy_j / decode_seconds`, `Chip energy (J/token) = total_energy_j / tokens` |
| Mobilint MLA100 (ARIES) | Card total (`card_total_hwmon`) | `aries_open` / driver `hwmon` 12V rail telemetry | Polled at 10 Hz; the sensor refreshes about once a second. A figure is the mean of the readings that appeared during timed decode (LLM and audio rows) or during the timed run (openpilot), without the first second, and needs at least three of them. Runs with fewer are blank (`too_few_readings`), and so are older runs whose average was not decode-only and whose samples were not kept (`window_mixed`) |
| NVIDIA H200 | Full GPU board (`gpu_board_nvml_10hz`) | `nvidia-smi power.draw.instant` (NVML, active GPU only) | Polled at 100 ms (10 Hz) during `llama-bench` steady-state decode (`-p 0 -n 128 -d 0 -r 10`) and prefill windows; `Board energy (J/token) = mean_power_w / tok_s` |
| DEEPX DX-M1 | Not measured (`not_measured`) | NPU thermal sensor & NPU DRAM | Driver/runtime reports allocated NPU DRAM in bytes, converted to MiB. Temperature is included where available. |
| QCS6490 DragonWing | Not measured (`not_measured`) | SoC thermal zones & RSS | Thermal peak (C) and process resident set size (GB) recorded where available; board power not instrumented |
| DGX Spark, Apple Silicon, iPad, Intel Arc B390, Snapdragon 8 Elite Gen 5, Pi 5 | Not measured (`not_measured`) | None | Throughput only; power telemetry not instrumented (`power_w` left blank in CSVs) |

## Accuracy and parity protocols

| Workload | Accuracy and parity checks |
| --- | --- |
| Tenstorrent Blackhole LLMs (exact baseline & 4c stock) | 3-layer PCC (`layers 0, mid, last`) and 32-step teacher-forced greedy parity (`tensix-runner pcc --greedy 32`) relative to a CPU FP32 `transformers` reference built from identical quantized weights. Model-card KL divergence and top-1 agreement use BF16 and GGUF Q4_K_M references. |
| Tenstorrent Blackhole LLMs (`--kernels` 1c & 4c TP4) | 32/32 eager-versus-traced token parity on device plus qualitative completion sanity checks; runs with degenerate outputs are excluded. |
| Tenstorrent Blackhole experimental 4c MoE (100B to 320B) | Multi-layer hidden-state PCC and final logits PCC / top-1 / top-5 overlap relative to PyTorch FP32 reference; full-model KL and answer evaluations remain pending and rows are explicitly labeled experimental. |
| QCS6490 DragonWing custom NPU models | Greedy KO/EN/math token parity relative to PyTorch BF16 for full HTP v68 LLMs (`disable_cpu_ep_fallback=1`) and cosine similarity relative to FP32 ONNX reference tensors for vision/audio towers. |
| DEEPX DX-M1 openpilot and LLMs | [Per-model results](deepx-dx-m1.md) compare each distinct openpilot binary with its FP16 ONNX graph on 30 held-out Kia EV6 frames (with a separate 200-frame self-fed Springbock replay). DX-M1 LLMs execute all linear projections and tied LM-head shards on the NPU (`NPU 1 / CPU 0`) with C++20 host embeddings, norms, short-conv state, RoPE, cached FP32 attention, and sampling; teacher-forced logits are compared against PyTorch FP32 and match byte for byte (`max_abs_diff = 0.000000`) between `dx-open-runtime` and vendor DX-RT. |
| Mobilint MLA100 (ARIES) | [MLA100 results](mobilint-mla100.md) verify `17/17` bit-exact `mxcc` DMA/GEMM micro-probes plus `14/14` Layer-0 `skt/A.X-3.1-Light` W4A8/W8A8 projections (`max_err = 0`, `cos = 1.000000`), KL divergence and top-1 agreement relative to BF16 for LLMs, 8-answer greedy checks, and cosine similarity relative to FP32 ONNX for the openpilot graphs. |
| Whisper ASR | Word error rate (WER) on 40 LibriSpeech test-clean clips (362.0 s, 945 words) on Blackhole; character error rate (CER) on 40 Korean utterances on QCS6490 DragonWing; traced Blackhole runs confirm bit-exact token IDs relative to eager mode. |
| Qwen3-TTS & Korean TTS | Warm real-time factor (`RTF = synthesis wall time / audio duration`), bit-exact audio-code parity relative to eager mode on Blackhole, and round-trip ASR CER on QCS6490 DragonWing. |
| GR00T-N1.7-3B VLA (simulation) | Paired closed-loop task success rate in MuJoCo 3.3.1 EGL across 100 LIBERO-Spatial and 50 LIBERO-10 Long episodes per arm (1,350 total episodes) with identical seeds and initial flow-matching noise per chunk, reported with 95% Wilson confidence intervals and two-sided exact McNemar p-values relative to BF16, plus open-loop action nRMSE and end-effector trajectory drift. |

## Hardware specifications

Exact software build tags and commits recorded per run appear in the CSV `runtime` and `runner_commit` columns.

| Platform | Compute hardware | Memory | Host / OS & pinned software stack |
| --- | --- | --- | --- |
| Tenstorrent Blackhole | 4 x Blackhole p300c (2 dual-chip boards, 11 x 10 Tensix cores/chip, 2 x 400G links/ring edge) | 32 GB GDDR6/chip (128 GB total, ~512 GB per second/chip) | x86-64 Linux (32 threads, 249 GiB RAM, Ubuntu 24.04.5 LTS, kernel `7.0.0-44-generic`), TT-KMD 2.12.0, firmware 19.15.0, TT-NN 0.83.0, SFPI 7.96.0, `tensix-runner` and `tensix-kernels` before v0.2.0 |
| QCS6490 DragonWing (Radxa Dragon Q6A) | Hexagon HTP v68 NPU (12 TOPS), 4 x Cortex-A78 (2.4 to 2.71 GHz) + 4 x Cortex-A55 (1.96 GHz) | 12 GB RAM, 128 GB UFS | Radxa OS R2 (Ubuntu 24.04.4 LTS, kernel `6.18.2-3-qcom`), `onnxruntime` 1.27.0 + `onnxruntime-qnn` 2.9.0 (QNN 2.53.0, custom ports) and 2.6.0 (QAIRT 2.50.40, AI Hub speech ref), `sherpa-onnx` 1.13.8, `llama.cpp` `b9acf13`, `11fe021`, and `b13171` |
| DEEPX DX-M1 | M.2 2280 NPU (4 GB, 25 TOPS INT8, 3 cores at 1,000 MHz, PCIe 3.0 x4 8 GT/s) | 3.92 GiB usable LPDDR5 | AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux `7.0.0-48-generic`), `dx-open-compiler` (`dxcc`), `dx-open-runtime` on `dxm1-open 3.0.0` to `3.2.2`, firmware 2.7.6, cool-start thermal gate (`<= 70 C` start, `< 85 C` & `1,000 MHz` end), vendor DX-RT v3.5.1 reference, `dx-com` 2.5.1 |
| Mobilint MLA100 (ARIES) | PCIe 4.0 x8 (16 GT/s) NPU (2 clusters, 8 local cores + 2 global cores, 1,250 MHz NPU / 1,000 MHz NoC active) | 16 GiB LPDDR4X (4 x 4 GiB banks) | AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (`7.0.0-48-generic`), IOMMU `DMA`, firmware `1.2.8`, `aries-open-driver` `1.15.0` (before v0.1.0), `aries-open-runtime` (development builds before v0.1.0, from 2026-12-15), `aries-open-compiler` (development build before v0.1.0, 2026-12-16) |
| NVIDIA H200 | 1 x NVIDIA H200 SXM GPU | 141 GB HBM3e | Linux x86-64, CUDA 12.8, `llama.cpp` `b12360` (`2d8a325`) and `cd959ba` |
| NVIDIA DGX Spark | 1 x or 2 x NVIDIA GB10 Grace Blackwell Superchip | 128 GB unified LPDDR5X per node | Linux ARM64, `vLLM` 0.32.0, `SGLang` 0.5.22, `llama.cpp` `b11960` (`8642541b2`, CUDA 13.4) |
| Apple M5 Max / M4 | Apple Silicon integrated GPU (Metal) | Unified memory | macOS, `llama.cpp` `llama-bench` `0.9.0` (`cd959bae9`) and `a105b1924` Metal, `mlx-lm` `0.32.3.dev27` (`PR #2140`), `MLX` `0.32.5`, `mlx-audio` `0.6.5` / `0.6.7`, `whisper.cpp` Metal |
| Apple iPad M5 / M4 | Apple Silicon mobile GPU (Metal) | Unified memory | iPadOS, `PocketPal` `1.24.0` (`llama.rn`, Metal) |
| Intel Arc B390 | Integrated Xe GPU (Vulkan) | Shared system memory | Linux, `llama.cpp` `b12503` and `b13070` Vulkan |
| Qualcomm Snapdragon 8 Elite Gen 5 | Hexagon HTP v81 NPU & Adreno 840 GPU (`SM8850`) | Mobile LPDDR5X | Android, `GenieX` `0.10.0` (`llama_cpp` `19cce69`, `GPUOpenCL Adreno840v2` and `HTP0 Hexagonv81 sustained_high_performance`) |
| Raspberry Pi 5 | 4 x Cortex-A76 CPU (2.8 GHz overclock) | 8 GB LPDDR4X | Debian 13 ARM64, `sherpa-onnx`, `whisper.cpp`, `onnxruntime` |

## Memory bandwidth efficiency

The bandwidth efficiency chart ([render_charts.py](../scripts/render_charts.py)) computes batch-1 decode weight bandwidth utilization as:

```text
Effective BW (GB/s) = Active decoder weight bytes per token (decimal GB) * Decode throughput (tokens/s)
Efficiency (%)      = 100 * Effective BW / Official theoretical peak DRAM bandwidth
```

Active decoder weight bytes come from published safetensors headers and GGUF sizes, excluding unused vision/audio/MTP towers and untied input embedding tables (tied embeddings are counted once for the output head). KV-cache reads at `d0` are omitted, making the reported percentage a conservative lower bound on total memory traffic.

| Platform | Memory interface | Theoretical peak (GB/s) |
| --- | --- | ---: |
| NVIDIA H200 SXM (1 GPU) | 141 GB HBM3e | 4,800.0 |
| Tenstorrent Blackhole p300c | 8ch x 32-bit GDDR6-16G per chip (`1c / 2c / 4c`) | 512.0 / 1,024.0 / 2,048.0 |
| Apple M5 Max (40-core GPU, 128 GB) | Unified LPDDR5X | 614.0 |
| NVIDIA DGX Spark GB10 | 256-bit LPDDR5X (`1x / 2x TP2`) | 273.0 / 546.0 |
| Apple iPad M5 | Unified LPDDR5X | 153.0 |
| Apple M4 / iPad M4 | Unified LPDDR5X | 120.0 |
| Qualcomm Snapdragon 8 Elite Gen 5 | 64-bit LPDDR5X-10667 | 84.8 |
| DEEPX DX-M1 | 64-bit LPDDR5-5600 | 44.8 |
| QCS6490 DragonWing | 32-bit LPDDR5-6400 | 25.6 |

## Numbers that are not in the CSV

These table values are known to appear only on a page.

| Page | Value | Source |
| --- | --- | --- |
| [Blackhole](tenstorrent-blackhole.md), multi-chip isolation check | Not in the CSV: the whole table (three `Qwen3-4B` rows) | Our Blackhole run of 2026-12-12 |
| [DX-M1](deepx-dx-m1.md), multimodal decode | Not in the CSV: decoder TTFT with one-token prefill for `Qwen3.5-4B` (18,868.9 / 19,009.4 ms) and `Gemma-4-E4B` (28,346.6 / 28,524.4 ms image, 7,342.1 / 20,903.2 ms audio) | Our DX-M1 runs, added to the page on 2026-12-18 |
| [DX-M1](deepx-dx-m1.md), text LLMs | Not in the CSV: TTFT of 9,763.5 ms for `kanana-2-3b-instruct` | Our DX-M1 run, added to the page on 2026-12-21 |
| [DX-M1](deepx-dx-m1.md), Springbock closed-loop replay | Not in the CSV: frame 199 cosine (0.99406) and the `lead` and `lane_lines` cosines (0.99806 / 0.97257) | Our 200-frame replay of 2026-12-13 |
| [DX-M1](deepx-dx-m1.md), single-stream vision and openpilot replay | Not in the CSV: the driver 2.7.0 times for DX-RT 3.5.0 and our v2 runtime | Our runs of 2026-12-14 |
| [NPU comparison](npu-comparison.md), vision | Not in the CSV: QCS6490 `W8A8` rates for MobileNetV2 (678.3 FPS), ResNet-50 (346.7 FPS) and YOLO11n (68.7 FPS) | Our December 2026 runs on the QCS6490 board |
| [NPU comparison](npu-comparison.md), LLM decode | Not in the CSV: QCS6490 decode of `Qwen2.5-0.5B-Instruct` (25.5 tokens/s), `SmolLM2-135M-Instruct` (57.4) and the `Qwen3-ASR-0.6B` decoder (17.3) | Our December 2026 runs on the QCS6490 board |
| [Cross-hardware](cross-hardware.md), speech recognition | Not in the CSV: English RTF of 0.3969 for Whisper-large-v3 on an Apple M4 | Our `whisper.cpp` run of 2026-11-23 |

`scripts/check_doc_tables.py` compares the Blackhole speed and speech tables with their CSVs row by row. The other pages have had one looser pass, which looked for each decimal anywhere in the CSVs, so a chance match can hide another such value.

## Glossary

| Term | Meaning |
| --- | --- |
| `Greedy-32` (`a+b/32`) | 32-step teacher-forced greedy next-token parity on device relative to a CPU FP32 reference built from the same quantized weights (`a` exact top-1 matches; `b` BF16 near-ties within one BF16 ULP). |
| `KL vs Q4_K_M` (`at least as good` / `trails`) | Full-model KL divergence relative to BF16 compared with GGUF Q4_K_M on the same evaluation corpus (`at least as good`: KL <= Q4_K_M; `trails`: higher KL than Q4_K_M). |
| `BFP4` / `BFP8` / `BFP4_R` | Native Tenstorrent Tensix block floating-point weight formats sharing one 8-bit exponent per 16 elements (4-bit or 8-bit mantissa+sign); `BFP4_R` adds row-wise rescaling for MoE expert matrices. |
| `GPTQ+CD` | Hessian-informed block weight quantization refined with coordinate descent over the native `bfloat4_b` grid. |
| `Spec-CD` | Data-free spectral coordinate-descent weight quantization (no calibration corpus). |
| `MCKP_2.60` | Multiple-choice knapsack mixed-precision expert allocation averaging 2.60 bits per weight across MoE layers. |
| `INT4-b32 PLE` | 4-bit symmetric per-32-element block quantization applied to per-layer embedding (`PLE`) tables. |
| 95% Wilson CI & McNemar exact `p` | Wilson score binomial 95% confidence interval for episode success rates, paired with the two-sided exact McNemar test on discordant episode outcomes relative to BF16. |
