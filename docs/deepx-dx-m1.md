# DEEPX DX-M1

x86-64 Linux host with PCIe Gen3 x4 DEEPX DX-M1 M.2 2280 (25 TOPS INT8, 3 cores at 1,000 MHz, 3.92 GiB LPDDR5), DX-RT `v3.5.0`, firmware `v2.7.6`, driver `v2.7.0`, `dx-com` `2.5.1` (`opt_level=1`), 2026-12-13.
Reproduced across two DX-M1 cards (primary card: 100 single / 200 async / 10 warmup; board power not measured; precompiled third-party SDK binaries excluded).

Data: [deepx-dx-m1.csv](../data/deepx-dx-m1.csv).

## Openpilot v0.11.2 latency, throughput, and memory (100% NPU)

| Model | Variant | Params (M) | `.dxnn` (MiB) | NPU nodes (CPU) | NPU DRAM (MB) | NPU (ms) | E2E single (ms) | Single FPS | Async 3-core FPS | Temp (C) | Date |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `driving_supercombo` | `3-route Tight-Mask NormIn IQR-300` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | 6.993 | 11.674 | 85.46 | 240.61 | 46 to 50 | 2026-12-13 |
| `driving_supercombo` | `3-route Tight-Mask MinMax-300` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | 7.39 | - | - | - | - | 2026-12-13 |
| `driving_supercombo` (closed-loop C++) | `3-route Tight-Mask NormIn IQR-300` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | - | 11.79 (med) | 83.17 (Hz) | - | 50 | 2026-12-13 |
| `driving_supercombo` (published) | `driving_supercombo_minmax300.dxnn` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | 7.00 | 11.97 (med) | 82.15 (Hz) | 239.04 | 50 | 2026-12-13 |
| `dmonitoring_model` | `3-route EMA-300` | 3.62 | 4.0 | 248/248 (0 CPU) | 162.1 | 1.312 | 12.013 | 83.17 | 134.05 | 46 to 50 | 2026-12-13 |
| Combined dual-model | `NormIn IQR-300` + `EMA-300` | 37.92 | 97.0 | 668/668 (0 CPU) | 363.0 | 8.305 | 23.69 | - | - | 50 | 2026-12-13 |

- 200-frame C++ closed-loop `IQR-300` (10 s at 20 Hz, self-fed recurrent state): `11.79 ms` median, `12.02 ms` mean, `13.75 ms` p95 (`83.17 Hz`, 50 C).
- Combined sequential dual-model: `23.69 ms` (`>2.1x` inside the 50 ms / 20 Hz budget), `363.0 MB` NPU DRAM (`9.0%` of 3.92 GiB).

## Held-out accuracy on 30 unseen Kia EV6 frames (vs FP16 ORT)

| Model | Variant | Overall cos | Per-head metrics vs FP16 ORT | Date |
| --- | --- | ---: | --- | --- |
| `driving_supercombo` | `3-route Tight-Mask NormIn IQR-300` | 0.99711 | `plan` cos 0.99837; 0-3 s MAE 0.322 m (x) / 0.060 m (y); `lead` cos 0.99922; `lane_lines` y MAE 0.599 m | 2026-12-13 |
| `driving_supercombo` | `3-route Tight-Mask MinMax-300` | 0.99718 | `plan` cos 0.99853; 0-3 s MAE 0.318 m (x) / 0.065 m (y); ego vel MAE 0.393 m/s; `lead` cos 0.99931; `action` cos 0.8689 | 2026-12-13 |
| `driving_supercombo` (published) | `driving_supercombo_minmax300.dxnn` | 0.99706 (30f) / 0.99401 (200f) | 200-frame self-fed closed-loop EV6 cos 0.99401 (200/200 finite); 30-frame open-loop EV6 cos 0.99706 | 2026-12-13 |
| `dmonitoring_model` | `3-route EMA-300` | 0.99142 | `face_descs` cos 0.99987; head orientation MAE 1.28 deg; `face_prob` MAE 0.0033; `sleep_prob` MAE 0.0003 | 2026-12-13 |

## Graph transforms for 100% NPU lowering

1. FP16-to-FP32 conversion before INT8 calibration and `dx-com` compilation.
2. Finite per-layer causal attention masks in `driving_supercombo`, rescuing 177 Transformer nodes from `-inf` taint.
3. Luma 4x4 space-to-depth lift and single-output tail `Gemm` padding in `dmonitoring_model`, cutting NPU compute `30x` (`39.35 ms` to `1.312 ms`).

## Artifacts

- Compiler & C++ runner: [XylolabsInc/dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot) (`8bf2e848`)
- DXNN v9 runtime and Thunderbolt driver patch in [dxm1-open-runtime](https://github.com/XylolabsInc/dxm1-open-runtime)
- Pre-compiled `.dxnn` weights: [Xylolabs/openpilot-v0.11.2-DX-M1](https://huggingface.co/Xylolabs/openpilot-v0.11.2-DX-M1) (`55f1a14d`)
- Collection: [DEEPX DX-M1](https://huggingface.co/collections/Xylolabs/deepx-dx-m1-6b1e5fb272765c22db796cf5)
