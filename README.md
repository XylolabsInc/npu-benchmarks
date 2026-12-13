<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>npu-benchmarks</h1>

</div>

On-device AI benchmarks collected by Xylolabs on Tenstorrent Blackhole, DEEPX DX-M1, Qualcomm QCS6490, and GPU/CPU reference platforms (batch 1, plain decode, MTP off).

## Hardware coverage

| Platform | Accelerator | Dataset | Docs | Data |
| --- | --- | --- | --- | --- |
| Tenstorrent Blackhole | 4 x Blackhole p300c (128 GB GDDR6) | 152 LLM/VLM rows (14 TP4, 21 1c `--kernels`, 114 1c/2c, 3 MoE) + 41 task rows | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [llm.csv](data/tenstorrent-blackhole-llm.csv), [tasks.csv](data/tenstorrent-blackhole-tasks.csv) |
| DEEPX DX-M1 | M.2 2280 NPU (25 TOPS INT8, 3.92 GiB LPDDR5) | 16 rows covering 12 openpilot codenames | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | [deepx-dx-m1.csv](data/deepx-dx-m1.csv) |
| Qualcomm QCS6490 (Dragon Q6A) | Hexagon HTP v68 NPU + Kryo CPU | 35 rows (100% HTP v68 full LLMs + towers, ASR, TTS, CPU LLM, Pi 5) | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490.csv](data/qualcomm-qcs6490.csv) |
| Cross-hardware baselines | NVIDIA H200, GB10, Apple Silicon, Arc B390, Snapdragon, Pi 5 | 172 LLM rows + speech tables | [cross-hardware.md](docs/cross-hardware.md) | [cross-hardware-llm.csv](data/cross-hardware-llm.csv) |

## Headline measurements

Physical hardware results (batch 1, MTP off). Blackhole chip power (`hwmon`) and energy come from the sustained decode window in `Energy window`.

| Platform | Model | Precision / Variant | TDP / chip (W) | Metric | Result | Telemetry | Energy window | Date |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| Blackhole p300c (4c TP4) | gpt-oss-20b | `bfp8-packed` | 180 | tg128 d0 (tok/s) | 173.04 | 195.7 W (1.185 J/token) | tg256 (165.16) | 2026-12-13 |
| Blackhole p300c (4c TP4) | gpt-oss-20b | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 171.65 | 187.9 W (1.065 J/token) | tg256 (176.43) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3.5-9B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 124.11 | 202.3 W (1.707 J/token) | tg256 (118.53) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 124.11 | 208.0 W (1.640 J/token) | tg256 (126.84) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Llama-3.1-8B | `bfp8-packed` | 180 | tg128 d0 (tok/s) | 105.97 | 224.1 W (2.147 J/token) | tg256 (104.39) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3-14B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 74.51 | 212.6 W (3.331 J/token) | tg256 (63.82) | 2026-12-13 |
| Blackhole p300c (4c TP4) | Qwen3.8-27B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 51.56 | 231.6 W (4.781 J/token) | tg256 (48.45) | 2026-12-13 |
| Blackhole p300c (4c TP4) | gemma-4-31B | `bfp4` | 125 | tg128 d0 (tok/s) | 35.65 | 248.0 W (7.010 J/token) | tg256 (35.37) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Qwen3-0.6B | `bfp4-packed` | 125 | tg128 d0 (tok/s) | 248.14 | 41.8 W (0.160 J/token) | tg512 (261.33) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Nemotron-3-Nano-30B-A3B | `bfp4` | 125 | tg128 d0 (tok/s) | 76.46 | 49.9 W (0.669 J/token) | tg512 (76.29) | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Whisper-large-v3-turbo | `bfp4-packed` | 125 | ASR RTF (2-window) | 0.0200 | 41.7 W | warm traced | 2026-12-13 |
| Blackhole p300c (1c `--kernels`) | Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | 125 | Warm TTS RTF | 0.312 | 47.2 W | warm traced | 2026-12-13 |
| DEEPX DX-M1 (PCIe Gen3 x4) | openpilot Springbock | INT8 (IQR-300, 100% NPU) | - | Single / 3-core async (FPS) | 77.01 / 240.51 | 6.990 ms NPU (cos 0.997109) | - | 2026-12-13 |
| DEEPX DX-M1 (PCIe Gen3 x4) | openpilot Super Leicht 2 | INT8 (EMA-300, 100% NPU) | - | Single / 3-core async (FPS) | 76.76 / 130.20 | 1.314 ms NPU (cos 0.991424) | - | 2026-12-13 |
| Qualcomm QCS6490 (HTP v68) | `kanana-2-o-1.3b` (32L Text) | `W4A16 + UINT8 KV + W8 head` | - | pp128 / tg32 (tok/s) | 130.54 / 6.95 | 1.51x CPU pp, 230 MB RSS, 50.8 C | - | 2026-12-13 |
| Qualcomm QCS6490 (HTP v68) | `Nanbeige4.3-3B` (22Lx2 Looped) | `QuaRot + W4A16 + UINT8 KV` | - | pp128 / tg32 (tok/s) | 58.38 / 2.84 | 3.14x CPU pp, 426 MB RSS, 58.3 C | - | 2026-12-13 |
| Qualcomm QCS6490 (HTP v68) | `kanana-2-o-1.3b` Audio Tower v2 | Custom QNN `W8A16` | - | Audio RTF (5.12 s) | 0.0125 | 63.9 ms (cos 0.9907, 48.9 C) | - | 2026-12-13 |
| Qualcomm QCS6490 (HTP v68) | `kanana-2-o-1.3b` Vision Tower v2 | Custom QNN `W8A16` | - | Latency (ms, 384x384) | 748.3 | cos 0.9860 vs FP32 (48.9 C) | - | 2026-12-13 |
| Qualcomm QCS6490 (Kryo 4 big) | SenseVoice-Small | INT8 (`sherpa-onnx`) | - | ASR RTF (Korean) | 0.046 | 69 C (CER 8.9%, 79 ms) | - | 2026-10-04 |
| Qualcomm QCS6490 (Kryo 4 big) | `kanana-2-o-1.3b` | GGUF `Q4_K_M` (`b13171`) | - | pp128 / tg32 (tok/s) | 86.38 / 19.71 | 4 big Cortex-A78 cores | - | 2026-12-13 |

## openpilot on DEEPX DX-M1

| Task | Model Codename |
|---|---|
| Driving | Springbock, Crumbly Cheddar, Smoked Cheddar, Fairy Tale, Light-speed 2, Flip Flop, MD v3, Mountain Dew, Cinque v3 |
| Driver monitoring | Super Leicht 2, Super Leicht, Le Mans GT3 |

[DX-M1 measurements](docs/deepx-dx-m1.md) include latency, throughput, memory and held-out Kia EV6 accuracy for each distinct binary.

## Quantization-grid simulation (MuJoCo EGL)

Closed-loop MuJoCo 3.3.1 EGL simulation using TT-NN `bfloat4_b` / `bfloat8_b` weight grids (150 paired episodes/arm: 100 LIBERO-Spatial + 50 LIBERO-10; not executed on Blackhole silicon). The 146/150 vs 143/150 difference is within noise (`McNemar p = 0.4531`), indicating BF16 parity; full 9-arm table in [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md#robotics-policy-quantization-grid-simulation-gr00t-n17-3b-mujoco-libero).

| Model | Precision arm | Success (%) | Episodes | 95% Wilson CI (%) | McNemar p vs BF16 | Date |
| --- | --- | ---: | --- | --- | ---: | --- |
| GR00T-N1.7-LIBERO | BF16 reference | 95.33 | 143/150 | 90.68 to 97.72 | reference | 2026-12-13 |
| GR00T-N1.7-LIBERO | Uniform `bfloat8_b` (RTN) | 95.33 | 143/150 | 90.68 to 97.72 | 1.0000 | 2026-12-13 |
| GR00T-N1.7-LIBERO | Uniform `bfloat4_b` (native GPTQ+CD) | 97.33 | 146/150 | 93.34 to 98.96 | 0.4531 | 2026-12-13 |

## Links

- Methodology, power scopes, glossary, hardware specs: [docs/methodology.md](docs/methodology.md)
- Tenstorrent stack: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), [oTensix](https://github.com/XylolabsInc/oTensix)
- DEEPX DX-M1 openpilot: [dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot), [openpilot-DX-M1](https://huggingface.co/Xylolabs/openpilot-DX-M1), [dxm1-open-runtime](https://github.com/XylolabsInc/dxm1-open-runtime), [DEEPX DX-M1 collection](https://huggingface.co/collections/Xylolabs/deepx-dx-m1-6b1e5fb272765c22db796cf5)
- Models: [huggingface.co/Xylolabs](https://huggingface.co/Xylolabs)
- License: MIT ([LICENSE](LICENSE))
