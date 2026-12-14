# DEEPX DX-M1

Measurements on DEEPX DX-M1 M.2 2280 cards (PCIe Gen3 x4, 3 NPU cores at 1,000 MHz, 3.92 GiB LPDDR5, firmware 2.7.6) use our open C++20 runtime and `dxm1-open 3.0.0` Linux driver (`exec_abi=3`, [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime)). Every compiled DXNN v9 graph runs with one NPU partition and zero CPU fallback (`NPU 1 / CPU 0`).

[LFM3-1.7B weights](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) · [Nanbeige4.3-3B weights](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DX-M1) · [Qwen3-0.6B weights](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1) · [Qwen2.5-0.5B weights](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-DX-M1) · [Qwen3.5-0.8B weights](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DX-M1) · [Qwen3.5-2B weights](https://huggingface.co/Xylolabs/Qwen3.5-2B-DX-M1) · [Qwen3-VL-2B weights](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DX-M1) · [kanana-2-o-1.3b weights](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DX-M1) · [Qwen3-ASR-0.6B weights](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-DX-M1) · [LFM3-VL-2B Vision weights](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DX-M1) · [Qwen3-Embedding-0.6B weights](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-DX-M1) · [openpilot weights](https://huggingface.co/Xylolabs/openpilot-DX-M1) · [Open runtime](https://github.com/XylolabsInc/dx-open-runtime) · [openpilot compiler](https://github.com/XylolabsInc/dx-openpilot) · [Open-runtime CSV](../data/deepx-dx-m1-open-runtime.csv) · [openpilot catalog CSV](../data/deepx-dx-m1.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/edge-npu-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/edge-npu-summary-light.png">
  <img alt="Edge NPU benchmarks for DEEPX DX-M1 and QCS6490 DragonWing" src="../assets/charts/edge-npu-summary-light.png" width="100%">
</picture>

## LLM decoding (`dxm1-open 3.0.0`)

All linear projections and tied vocabulary LM-head shards stay resident in DX-M1 LPDDR5 (`NPU 1 / CPU 0`), while token embedding lookup, RMSNorm, short-convolution state, RoPE, cached FP32 attention, and sampling run in C++20 on the host with zero `libdxrt.so` linkage. Runs below use `dx-open-runtime` (`EXEC_BATCH`) on `dxm1-open 3.0.0` (`exec_abi=3`); speedups and bit-exact checks compare against stock vendor DX-RT (`DX-RT 3.5.1` for LFM3-1.7B; earlier stock vendor DX-RT baseline for Qwen3-0.6B and SmolLM2-135M).

| Model | Graphs | Resident LPDDR5 | Open runtime (ms/token) | Open runtime (tokens/s) | Speedup vs vendor DX-RT | Parity vs vendor DX-RT |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) (trace) | 114 | 1.62 GiB | 56.279 | 17.77 | 1.43x | `max_abs_diff = 0.000000` (38,656,000 logits) |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) (greedy) | 114 | 1.62 GiB | 56.324 | 17.75 | 1.43x | `max_abs_diff = 0.000000` (8/8 identical) |
| Qwen3-0.6B | 131 | 574.5 MiB | 27.503 | 36.36 | 1.55x | `max_abs_diff = 0.000000` (18,840,064 logits) |
| SmolLM2-135M-Instruct | 126 | 131.8 MiB | 15.701 | 63.69 | 1.77x | `max_abs_diff = 0.000000` (6,782,976 logits) |
| [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DX-M1) (22Lx2 Looped, `fwht256_all`) | 109 | 3.421 GiB | 233.487 | 4.28 | - | Wiki KL `0.01291` (`0.191x` `Q4_K_M`), Chat KL `0.00674` (`0.141x`), `31/33` answer check vs `Q4_K_M` `30/33` |

LFM3-1.7B timings span 106 decode steps across eight English, Korean, math, and code prompts (302 teacher-forced rows: `0.996870` mean cosine vs PyTorch FP32, `278/302` or `92.05%` top-1). Against stock vendor `DX-RT 3.5.1` (`80.341` ms/token, `12.45` tokens/s, load `2.73-3.40 s`), `dxm1-open 3.0.0` reaches `1.43x` decode speed and loads in `1.01 s`. At `ctx=1280` (1,060 prompt tokens + 16 decode steps, exercising the `W=256` sliding window and `L=7` short convolution), LFM3-1.7B reached `0.997446` mean cosine (`15/16` top-1), `17.76` prefill tokens per second (`56.303` ms per token), and `14.61` decode tokens per second (`68.448` ms per token). Qwen3-0.6B and SmolLM2-135M-Instruct timings span 36 and 44 greedy steps with a 2,048-token cache; full rows are in [deepx-dx-m1-open-runtime.csv](../data/deepx-dx-m1-open-runtime.csv).

## Multimodal, ASR, vision towers, and embeddings (`S=16` batched open runtime)

Multimodal omnimodal decoders, speech recognition pipelines, vision towers, and dense text encoders execute every linear projection (and the fused 3-layer Conv2d frontend of `Qwen3-ASR-0.6B`) as `NPU 1 / CPU 0` DXNN v9 graphs resident in DX-M1 LPDDR5, with norms, RoPE, causal convolutions, and attention in C++20 on the host.

| Workload | Driver | Graphs | Resident LPDDR5 | Median latency / throughput | NPU FW (ms) | FP32 / Q4_K_M parity |
| --- | --- | ---: | ---: | --- | ---: | --- |
| [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-DX-M1) (11.065 s E2E) | `dxm1-open 3.0.0` | 319 | 1.156 GiB | `1,891.62` ms (real-time factor `0.1710`, `35.47` decode tokens per second) | 1,022.95 | `36/36` exact tokens (`0.00%` WER vs FP32 & truth); audio cos `0.993000` |
| [kakaocorp/kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DX-M1) (Text `fwht128_down`, 128 in / 128 out) | Stock `v2.7.0` | 272 | 2.269 GiB (`1.212` decode) | TTFT `840.68` ms, `52.303` ms per token (`19.12` tokens per second) | 37.319 / tok | Wiki KL `0.00564` (`0.122x` `Q4_K_M`), Chat KL `0.00551` (`0.074x`), `28/33` answer check (`0` reg) |
| [kakaocorp/kanana-2-o-1.3b Vision](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DX-M1) (`384x384` -> `144` tokens) | Stock `v2.7.0` | 75 | 102.2 MiB | `1,221.33` ms | 121.54 | `0.989223` mean cosine (4 COCO images); E2E silicon caption matches FP32 |
| [kakaocorp/kanana-2-o-1.3b Audio](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DX-M1) (11.065 s -> `139` tokens) | Stock `v2.7.0` | 84 | 109.6 MiB | `1,755.15` ms (real-time factor `0.159`) | 34.591 | `0.999251` mean cosine (`0.997831` min); E2E silicon transcript `0.00%` WER |
| [LiquidAI/LFM3-VL-2B Vision + Projector](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DX-M1) (`384x384` -> `144` tokens) | `dxm1-open 3.0.0` | 59 | 182.7 MiB | `879.238` ms | 186.726 | `0.996611` mean cosine (4 COCO images, 576 tokens) |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-DX-M1) (128 tokens) | Stock `v2.7.0` | 112 | 424.7 MiB | `427.441` ms (`299.5` tokens per second) | 100.839 | `0.996603` mean cosine, `8/8` EN/KO/code top-1 retrieval |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DX-M1) (128 in / 128 out) | `dxm1-open 3.1.0` | 224 | 1.18 GiB (`0.71` decode) | TTFT `518.6` ms (`3.0.0`: `462.2` ms), `30.49` ms per token (`32.79` tokens per second; decode-only `33.01`) | 30.72 / tok | Wiki KL `0.00984` (`0.32x` `Q4_K_M`), Chat KL `0.00814` (`0.18x`), `21/33` answer check (`0` reg) |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DX-M1) (128 in / 128 out) | `dxm1-open 3.1.0` | 224 | 3.05 GiB (`1.77` decode) | TTFT `800.7` ms (`3.0.0`: `731.8` ms), `60.79` ms per token (`16.45` tokens per second) | 71.38 / tok | Wiki KL `0.01288` (`0.61x` `Q4_K_M`), Chat KL `0.00892` (`0.52x`), `20/33` answer check (`0` reg) |
| [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DX-M1) (Text `k=8` outliers, 128 in / 128 out) | `dxm1-open 3.1.0` | 256 | 2.94 GiB | TTFT `882.0` ms, `60.66` ms per token (`16.49` tokens per second; decode-only `16.63`) | 58.05 / tok | Wiki KL `0.00699` (`0.11x` `Q4_K_M`), Chat KL `0.01441` (`0.11x`), `29/33` answer check (`0` reg) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1) (128 in / 128 out, Rust `dx_open_llm`) | `dxm1-open 3.1.0` | 243 | 0.97 GiB (`0.56` decode) | TTFT `318.2` ms, `25.36` ms per token (`39.44` tokens per second) | 22.72 / tok | Wiki KL `0.01591` (`0.13x` `Q4_K_M`), Chat KL `0.04170` (`0.15x`), `21/33` answer check (`0` reg; `Q4_K_M` `18/33`) |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-DX-M1) (128 in / 128 out, Rust `dx_open_llm`) | `dxm1-open 3.1.0` | 211 | 0.80 GiB (`0.46` decode) | TTFT `159.5` ms, `20.60` ms per token (`48.54` tokens per second) | 19.06 / tok | Wiki KL `0.02094` (`0.49x` `Q4_K_M`), Chat KL `0.05716` (`0.19x`), `19/33` answer check (`0` reg; BF16 `18/33`) |

## Speech recognition (`dxm1-open 3.1.0`, 11/11 Whisper + SenseVoice)

All ten OpenAI Whisper checkpoints and SenseVoice-Small run end-to-end on `dxm1-open 3.1.0` (`exec_abi=3`, 6 host threads with AVX2/FMA/F16C host math, LibriSpeech test-clean `6930-75918-0004`, 11.065 s clip, median of 10 timed runs after 2 warmups). Every model emits the exact PyTorch FP32 token sequence (`0.00%` WER difference vs FP32, `3.23%` WER vs reference) and outperforms the published DEEPX v0.4.3 alpha PC reference across all 11 models.

| Model | Graphs | Resident LPDDR5 | Encoder (s) | Transcribe (s) | Real-time factor | DEEPX v0.4.3 (s) | Speedup | Parity vs PyTorch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `openai/whisper-tiny` | 41 | 114.0 MiB | 0.0869 | 0.2038 | 0.0184 | 0.21 | 1.030x | `42/42` exact tokens (`0.00%` WER diff) |
| `openai/whisper-tiny.en` | 41 | 113.9 MiB | 0.0899 | 0.2064 | 0.0187 | 0.21 | 1.018x | `39/39` exact tokens (`0.00%` WER diff) |
| `openai/whisper-base` | 57 | 176.0 MiB | 0.1794 | 0.3725 | 0.0337 | 0.40 | 1.074x | `42/42` exact tokens (`0.00%` WER diff) |
| `openai/whisper-base.en` | 57 | 175.9 MiB | 0.1796 | 0.3736 | 0.0338 | 0.38 | 1.017x | `39/39` exact tokens (`0.00%` WER diff) |
| `openai/whisper-small` | 105 | 409.6 MiB | 0.5380 | 1.0262 | 0.0927 | 1.10 | 1.072x | `42/42` exact tokens (`0.00%` WER diff) |
| `openai/whisper-small.en` | 105 | 409.8 MiB | 0.5334 | 1.0058 | 0.0909 | 1.08 | 1.074x | `39/39` exact tokens (`0.00%` WER diff) |
| `openai/whisper-medium` | 202 | 1,049.0 MiB | 1.4882 | 2.8293 | 0.2557 | 2.98 | 1.053x | `42/42` exact tokens (`0.00%` WER diff) |
| `openai/whisper-medium.en` | 202 | 1,049.6 MiB | 1.4776 | 2.7504 | 0.2486 | 2.84 | 1.033x | `40/40` exact tokens (`0.00%` WER diff) |
| `openai/whisper-large-v3` | 267 | 1,885.6 MiB | 2.6256 | 4.5896 | 0.4148 | 5.24 | 1.142x | `38/38` exact tokens (`0.00%` WER diff) |
| `openai/whisper-large-v3-turbo` | 97 | 1,061.7 MiB | 2.6694 | 2.9754 | 0.2689 | 3.06 | 1.028x | `38/38` exact tokens (`0.00%` WER diff) |
| `FunAudioLLM/SenseVoiceSmall` | 211 | 273.0 MiB | 0.1476 | 0.1643 | 0.0148 | 0.17 | 1.035x | `39/39` exact tokens (`0.00%` WER diff) |

## Vision and openpilot replay (`dxm1-open 3.0.0`)

Single-stream C++20 timings on `dxm1-open 3.0.0` repeat frame zero 100 times after 10 warmups (packing, DMA transfers, NPU execution, and unpacking; excludes file I/O and load). All 145 distinct replay frames produced byte-identical FP32 outputs (`max_abs_diff = 0.000000`) relative to vendor DX-RT.

| Workload | Open runtime (ms) | Open runtime (FPS) | NPU FW (ms) | Speedup vs stock DX-RT Python | Replay frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 2.155 | 464.04 | 1.998 | 1.12x | 40 |
| MobileNetV2 | 0.810 | 1,234.32 | 0.656 | 1.25x | 40 |
| YOLO11n | 10.413 | 96.03 | 6.985 | 1.30x | 5 |
| Springbock driving | 10.456 | 95.64 | 6.985 | 1.20x | 30 |
| Super Leicht 2 driver monitoring | 10.157 | 98.46 | 1.314 | 1.24x | 30 |

## openpilot codename catalog

Single-stream timings on `dxm1-open 3.0.0` for Springbock (`95.64` FPS) and Super Leicht 2 (`98.46` FPS) are reported above. The catalog below records per-codename held-out Kia EV6 accuracy, DRAM footprint, and 3-core async throughput across all 13 openpilot models (originally measured on stock driver 2.7.0, DX-RT 3.5.0, and firmware 2.7.6). DX-COM 2.5.1 compiled each INT8 graph at `opt_level=1` with one NPU group and zero CPU groups.

**For offline evaluation only.** Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 produced the same low agreement with FP16 on the EV6 route. Their shared binary scored 0.807546 cosine, with 9.49 m longitudinal and 0.211 m lateral MAE over 0-3 s. Do not use these builds to control a vehicle.

| Model Codename | Build | NPU nodes | DRAM (MiB) | NPU (ms) | E2E (ms) | Single FPS | Async FPS | EV6 cosine | Lateral MAE (m) | Head MAE (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Springbock | IQR-300 | 420 | 152.90 | 6.990 | 12.939 | 77.01 | 240.51 | 0.997109 | 0.0697 | - |
| Springbock | MinMax-300 | 420 | 152.90 | 6.995 | 11.952 | 83.46 | 240.55 | 0.997062 | 0.0714 | - |
| Crumbly Cheddar | IQR-300 | 420 | 152.90 | 6.990 | 12.939 | 77.01 | 240.51 | 0.997109 | 0.0697 | - |
| Smoked Cheddar | IQR-300 | 420 | 152.90 | 6.994 | 11.933 | 83.59 | 240.44 | 0.997175 | 0.0682 | - |
| Fairy Tale | IQR-300 | 420 | 152.90 | 6.994 | 11.990 | 83.19 | 240.86 | 0.991358 | 0.1181 | - |
| Light-speed 2 | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| Flip Flop | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| MD v3 | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| Mountain Dew | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| Cinque v3 | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| Super Leicht 2 | EMA-300 | 248 | 162.14 | 1.314 | 12.983 | 76.76 | 130.20 | 0.991424 | - | 1.28 |
| Super Leicht | EMA-300 | 248 | 162.14 | 1.314 | 13.155 | 75.82 | 133.09 | 0.991083 | - | 2.33 |
| Le Mans GT3 | EMA-300 | 222 | 161.88 | 1.283 | 12.700 | 78.57 | 124.62 | 0.988466 | - | 1.30 |

Springbock and Crumbly Cheddar share one ONNX file. Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 share another. Each group uses one IQR binary and one set of measurements across its download paths.

The DX-M1 ran 100 sequential requests and 200 asynchronous requests after 10 warmups per mode. NPU and end-to-end times are arithmetic means for sequential requests. Single FPS is the harmonic mean of the 100 per-request rates. Async FPS is the measured throughput across three cores. DRAM comes from the DX-RT task field `NPU memory usage`, converted from bytes to MiB.

Each score compares 30 held-out Kia EV6 frames against the corresponding original FP16 graph in ONNX Runtime. Cosine uses the flattened outputs. Lateral MAE averages absolute plan y differences over the 18 trajectory samples at or before 3 s. Head MAE averages the absolute differences in the three left-hand-drive head angles. These metrics measure agreement with the source graph.

## Springbock closed-loop replay (`springbock_minmax300.dxnn`)

Kia EV6 frames 0-199 (10.0 s @ 20 Hz), self-fed INT8 `hidden_state` and `action` without FP32 resets:

| Metric (Frames 140-199) | Value |
|---|---|
| E2E latency (`dx_closed_loop`, 200 frames) | min 11.31 ms, med 11.97 ms, mean 12.17 ms, p95 13.78 ms (82.15 Hz) |
| Finite outputs | 200 / 200 |
| Raw `[60, 2580]` cosine vs closed-loop FP32 | 0.99401 |
| Frame 199 raw cosine | 0.99406 |
| `plan` / `lead` / `lane_lines` cosine | 0.99711 / 0.99806 / 0.97257 |
| 0-3s plan MAE | 0.673 m x / 0.065 m y |
| Ego velocity (`t = 0`) | 12.71 vs 12.75 m/s FP32 (0.736 m/s MAE) |
| `lane_lines` / `road_edges` y MAE | 0.569 m / 0.720 m |

`driving_springbock_iqr300.dxnn` 200-frame closed-loop timing: min 11.35 ms, med 11.79 ms, mean 12.02 ms, p95 13.75 ms (83.17 Hz).
