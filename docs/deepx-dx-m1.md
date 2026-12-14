# DEEPX DX-M1

Measurements on DEEPX DX-M1 M.2 2280 cards (PCIe Gen3 x4, 3 NPU cores at 1,000 MHz, 3.92 GiB LPDDR5, firmware 2.7.6) cover both our open C++20 runtime and enhanced Linux driver (`exec_abi=3`, [dxm1-open-runtime](https://github.com/XylolabsInc/dxm1-open-runtime)) and the stock vendor stack (driver 2.7.0, DX-RT 3.5.0 / 3.5.1). Every compiled DXNN v9 graph runs with one NPU partition and zero CPU fallback (`NPU 1 / CPU 0`).

[LFM3-1.7B weights](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) · [openpilot weights](https://huggingface.co/Xylolabs/openpilot-DX-M1) · [Open runtime](https://github.com/XylolabsInc/dxm1-open-runtime) · [openpilot compiler](https://github.com/XylolabsInc/dxm1-openpilot) · [Open-runtime CSV](../data/deepx-dx-m1-open-runtime.csv) · [Stock openpilot CSV](../data/deepx-dx-m1.csv)

## LLM decoding (open runtime v3 vs v2 vs stock DX-RT)

All linear projections and tied vocabulary LM-head shards stay resident in DX-M1 LPDDR5 (`NPU 1 / CPU 0`), while token embedding lookup, RMSNorm, short-convolution state, RoPE, cached FP32 attention, and sampling run in C++20 on the host with zero `libdxrt.so` linkage. Stock DX-RT (3.5.0 for SmolLM2 and Qwen3, 3.5.1 for LFM3) and open v2 ran on stock driver 2.7.0; open v3 (`EXEC_BATCH`) ran on the patched Linux kernel driver (`exec_abi=3`).

| Model | Graphs | Resident LPDDR5 | Stock DX-RT (ms/token) | Stock DX-RT (tokens/s) | Stock open v2 (tokens/s) | Enhanced open v3 (ms/token) | Enhanced open v3 (tokens/s) | Speedup vs stock DX-RT | Parity vs stock DX-RT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) (trace) | 114 | 1.62 GiB | 80.341 | 12.45 | 14.74 | 56.279 | 17.77 | 1.43x | `max_abs_diff = 0.000000` (38,656,000 logits) |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) (greedy) | 114 | 1.62 GiB | 80.341 | 12.45 | 14.74 | 56.324 | 17.75 | 1.43x | `max_abs_diff = 0.000000` (8/8 identical) |
| Qwen3-0.6B | 131 | 574.5 MiB | 42.535 | 23.51 | 32.02 | 27.503 | 36.36 | 1.55x | `max_abs_diff = 0.000000` (18,840,064 logits) |
| SmolLM2-135M-Instruct | 126 | 131.8 MiB | 27.826 | 35.94 | 55.00 | 15.701 | 63.69 | 1.77x | `max_abs_diff = 0.000000` (6,782,976 logits) |

LFM3-1.7B timings span 106 decode steps across eight English, Korean, math, and code prompts (302 teacher-forced rows: `0.996870` mean cosine vs PyTorch FP32, `278/302` or `92.05%` top-1, load time `1.01 s` on open v3 vs `2.73-3.40 s` on vendor DX-RT 3.5.1). At `ctx=1280` (1,060 prompt tokens + 16 decode steps, exercising the `W=256` sliding window and `L=7` short convolution), LFM3-1.7B reached `0.997446` mean cosine (`15/16` top-1), `17.76` prefill tokens per second (`56.303` ms per token), and `14.61` decode tokens per second (`68.448` ms per token). Qwen3-0.6B and SmolLM2-135M-Instruct timings span 36 and 44 greedy steps with a 2,048-token cache; full 4-way driver/runtime rows are in [deepx-dx-m1-open-runtime.csv](../data/deepx-dx-m1-open-runtime.csv).

## Vision and openpilot replay (open runtime v3 vs v2 vs stock DX-RT)

Single-stream timings repeat frame zero 100 times after 10 warmups (packing, DMA transfers, NPU execution, and unpacking; excludes file I/O and load). Stock DX-RT 3.5.0 timings include the stock Python binding (`dx_engine` + `dxrtd`); open v2 and v3 use C++20. All 145 distinct replay frames produced byte-identical FP32 outputs (`max_abs_diff = 0.000000`) across every driver and runtime combination.

| Workload | Stock DX-RT (ms) | Stock DX-RT (FPS) | Stock open v2 (FPS) | Enhanced open v3 (ms) | Enhanced open v3 (FPS) | NPU FW (ms) | Replay frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 2.405 | 415.72 | 444.75 | 2.155 | 464.04 | 1.998 | 40 |
| MobileNetV2 | 1.013 | 987.04 | 1,052.82 | 0.810 | 1,234.32 | 0.656 | 40 |
| YOLO11n | 13.561 | 73.74 | 85.87 | 10.413 | 96.03 | 6.985 | 5 |
| Springbock driving | 12.582 | 79.48 | 83.33 | 10.456 | 95.64 | 6.985 | 30 |
| Super Leicht 2 driver monitoring | 12.571 | 79.55 | 96.98 | 10.157 | 98.46 | 1.314 | 30 |

## Stock DX-RT openpilot codename catalog

The stock openpilot catalog below used PCIe Gen3 x4, DX-RT 3.5.0, driver 2.7.0 and firmware 2.7.6. DX-COM 2.5.1 compiled each INT8 graph at `opt_level=1` with one NPU group and zero CPU groups.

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

## Earlier Springbock closed-loop replay (`springbock_minmax300.dxnn`)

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
