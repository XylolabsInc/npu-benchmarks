# DEEPX DX-M1

Measured on an x86-64 Linux host with a DEEPX DX-M1 M.2 2280 NPU (25 TOPS INT8, 3 NPU cores at 1,000 MHz, 3.92 GiB LPDDR5, PCIe Gen3 x4) running DX-RT `v3.5.0`, firmware `v2.7.6`, kernel driver `v2.7.0`, and `dx-com` `2.5.1` (`opt_level=1`) on 2026-12-13.
Both `commaai/openpilot v0.11.2` models were compiled directly from upstream ONNX into 100% NPU (0 CPU groups) `.dxnn` binaries by Xylolabs and reproduced across two independent DX-M1 cards (primary card timings below use 100 single-stream iterations, 200 async iterations, and 10 warmup runs). Board power is not instrumented (`not_measured`); NPU temperature and NPU DRAM usage are recorded. Precompiled third-party SDK binaries are excluded.

Machine-readable data: [deepx-dx-m1.csv](../data/deepx-dx-m1.csv).

## Openpilot v0.11.2 latency, throughput, and memory (100% NPU)

| Model | Variant | Params (M) | `.dxnn` (MiB) | NPU nodes (CPU groups) | NPU DRAM (MB) | NPU compute (ms) | E2E single (ms) | Single FPS | Async 3-core FPS | Temp (C) | Date |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `driving_supercombo` (Vision + 5L Transformer) | `3-route Tight-Mask NormIn IQR-300` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | 6.993 | 11.674 | 85.46 | 240.61 | 46 to 50 | 2026-12-13 |
| `driving_supercombo` (Vision + 5L Transformer) | `3-route Tight-Mask MinMax-300` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | 7.39 | - | - | - | - | 2026-12-13 |
| `driving_supercombo` (200-frame closed-loop C++) | `3-route Tight-Mask NormIn IQR-300` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | - | 11.79 (median) | 83.17 (Hz) | - | 50 | 2026-12-13 |
| `driving_supercombo` (published closed-loop) | `driving_supercombo_minmax300.dxnn` | 34.30 | 93.0 | 420/420 (0 CPU) | 200.9 | 7.00 | 11.97 (median) | 82.15 (Hz) | 239.04 | 50 | 2026-12-13 |
| `dmonitoring_model` (Cabin DMS) | `3-route EMA-300` | 3.62 | 4.0 | 248/248 (0 CPU) | 162.1 | 1.312 | 12.013 | 83.17 | 134.05 | 46 to 50 | 2026-12-13 |
| Combined sequential dual-model | `NormIn IQR-300` + `EMA-300` | 37.92 | 97.0 | 668/668 (0 CPU) | 363.0 | 8.305 | 23.69 | - | - | 50 | 2026-12-13 |

- The 200-frame C++ closed-loop run executes 10 s at 20 Hz with self-fed recurrent state on DX-RT `v3.5.0`: `11.79 ms` median, `12.02 ms` mean, `13.75 ms` p95 (`83.17 Hz`, 50 C).
- Combined sequential execution of both models totals `23.69 ms` (over `2.1x` faster than the 50 ms budget at 20 Hz) and `363.0 MB` of NPU DRAM (`9.0%` of the 3.92 GiB LPDDR5 capacity).

## Accuracy on 30 held-out unseen Kia EV6 frames

Evaluated live on DX-M1 silicon relative to FP16 ONNX Runtime on 30 strictly held-out unseen Kia EV6 (`comma 3X`) frames.

| Model | Variant | Overall cosine | Head metrics vs FP16 ORT | Date |
| --- | --- | ---: | --- | --- |
| `driving_supercombo` | `3-route Tight-Mask NormIn IQR-300` | 0.99711 | `plan` cos 0.99837; 0-3 s `plan` MAE 0.322 m (x) / 0.060 m (y); `lead` cos 0.99922; `lane_lines` y MAE 0.599 m | 2026-12-13 |
| `driving_supercombo` | `3-route Tight-Mask MinMax-300` | 0.99718 | `plan` cos 0.99853; 0-3 s `plan` MAE 0.318 m (x) / 0.065 m (y); ego velocity MAE 0.393 m/s; `lead` cos 0.99931; `action` cos 0.8689 | 2026-12-13 |
| `driving_supercombo` (published) | `driving_supercombo_minmax300.dxnn` | 0.99706 (30f) / 0.99401 (200f) | 200-frame self-fed closed-loop EV6 cosine 0.99401 (200/200 finite outputs); 30-frame open-loop EV6 cosine 0.99706 | 2026-12-13 |
| `dmonitoring_model` | `3-route EMA-300` | 0.99142 | `face_descs` cos 0.99987; head orientation MAE 1.28 deg; `face_prob` MAE 0.0033; `sleep_prob` MAE 0.0003 | 2026-12-13 |

## Compiler graph transforms for 100% NPU lowering

Three graph rewrites enabled full NPU lowering (`0` CPU fallback groups) in `dx-com` `2.5.1` without altering upstream model semantics:

1. **FP16-to-FP32 graph conversion**: converts upstream FP16 ONNX inputs and weights into FP32 prior to INT8 calibration and `dx-com` compilation.
2. **Finite per-layer causal attention masks**: replaces `-inf` mask entries with finite per-layer values in `driving_supercombo`, rescuing 177 Transformer nodes from `-inf` calibration taint and CPU fallback.
3. **Luma 4x4 space-to-depth lift and tail Gemm padding**: lifts the 4x4 luma space-to-depth reshape and pads single-output tail `Gemm` layers in `dmonitoring_model`, cutting NPU compute latency `30x` from `39.35 ms` down to `1.312 ms`.

## Published artifacts and source code

- Compiler pipeline and C++ DX-RT runner: [XylolabsInc/dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot) (`8bf2e848`).
- Compiled `.dxnn` binaries: [Xylolabs/openpilot-v0.11.2-DX-M1](https://huggingface.co/Xylolabs/openpilot-v0.11.2-DX-M1) (`55f1a14d`).
- Model collection: [DEEPX DX-M1 on Hugging Face](https://huggingface.co/collections/Xylolabs/deepx-dx-m1-6b1e5fb272765c22db796cf5).
