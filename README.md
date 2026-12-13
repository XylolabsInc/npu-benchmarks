<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <img class="mx-auto" alt="Xylolabs" src="assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>npu-benchmarks</h1>

</div>

On-device AI benchmark measurements collected by Xylolabs on Tenstorrent Blackhole, DEEPX DX-M1, Qualcomm QCS6490, and reference GPU, Apple Silicon, and ARM CPU platforms.
All LLM headlines use batch size 1 and plain autoregressive decode with multi-token prediction off, paired with machine-readable CSV datasets recording per-run software builds, precision, and power conditions.

## Hardware coverage

| Platform | Accelerator | Dataset summary | Documentation | Data |
| --- | --- | --- | --- | --- |
| Tenstorrent TT-QuietBox 2 | 4 x Blackhole p300c (128 GB GDDR6) | 152 LLM/VLM rows (14 four-chip TP4: 12 `--kernels` + 2 stock; 21 single-chip `--kernels`; 114 exact 1c/2c catalog; 3 experimental 100B-320B MoE) plus 41 task rows (8 ASR, 14 TTS, 10 forecasting, 9 LIBERO simulation) | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [tenstorrent-blackhole-llm.csv](data/tenstorrent-blackhole-llm.csv), [tenstorrent-blackhole-tasks.csv](data/tenstorrent-blackhole-tasks.csv) |
| DEEPX DX-M1 | M.2 2280 NPU (25 TOPS INT8, 3 cores, 3.92 GiB LPDDR5, PCIe Gen3 x4) | 6 rows (`commaai/openpilot v0.11.2` `driving_supercombo` 34.30M + `dmonitoring_model` 3.62M compiled 100% NPU / 0 CPU groups, 200-frame closed-loop C++ + accuracy, dual-model budget) | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | [deepx-dx-m1.csv](data/deepx-dx-m1.csv) |
| Qualcomm QCS6490 (Radxa Dragon Q6A) | Hexagon HTP v68 NPU + 8-core Kryo CPU | 32 rows (2 custom NPU towers, 3 AI Hub NPU speech references, 13 CPU ASR, 3 CPU TTS, 6 CPU LLM, 5 Raspberry Pi 5 speech comparisons) | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490.csv](data/qualcomm-qcs6490.csv) |
| Cross-hardware baselines | NVIDIA H200, DGX Spark GB10, Apple M5 Max/M4, iPad M5/M4, Intel Arc B390, Snapdragon 8 Elite Gen 5, QCS6490, Pi 5 | 169 in-house LLM rows plus cross-platform speech tables | [cross-hardware.md](docs/cross-hardware.md) | [cross-hardware-llm.csv](data/cross-hardware-llm.csv) |

## Headline measurements (physical hardware)

Selected plain-decode (batch 1, MTP off) and multimodal/speech highlights recorded directly on physical accelerators. On Blackhole p300c, chip power (`hwmon power1_input`) and energy per token come from the dedicated sustained decode window (`tg256` on four-chip `--kernels`, `tg512` on single-chip `--kernels`), not from dividing power by the `tg128 d0` rate shown in the `Result` column.

| Platform | Model | Precision / Variant | TDP / chip (W) | Metric | Result | Chip power / Telemetry | Energy window | Date |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| Blackhole p300c (4 chips TP4) | gpt-oss-20b | `bfp8-packed` | 180 | tg128 d0 (tok/s) | 173.04 | 195.7 W (1.185 J/token) | tg256 sustained (165.16) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | gpt-oss-20b | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 171.65 | 187.9 W (1.065 J/token) | tg256 sustained (176.43) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Qwen3.5-9B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 124.11 | 202.3 W (1.707 J/token) | tg256 sustained (118.53) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 124.11 | 208.0 W (1.640 J/token) | tg256 sustained (126.84) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Llama-3.1-8B | `bfp8-packed` | 180 | tg128 d0 (tok/s) | 105.97 | 224.1 W (2.147 J/token) | tg256 sustained (104.39) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Qwen3-14B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 74.51 | 212.6 W (3.331 J/token) | tg256 sustained (63.82) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Qwen3.8-27B | `bfp4-packed` | 180 | tg128 d0 (tok/s) | 51.56 | 231.6 W (4.781 J/token) | tg256 sustained (48.45) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | gemma-4-31B | `bfp4` | 125 | tg128 d0 (tok/s) | 35.65 | 248.0 W (7.010 J/token) | tg256 sustained (35.37) | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Qwen3-0.6B | `bfp4-packed` | 125 | tg128 d0 (tok/s) | 248.14 | 41.8 W (0.160 J/token) | tg512 sustained (261.33) | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Nemotron-3-Nano-30B-A3B | `bfp4` | 125 | tg128 d0 (tok/s) | 76.46 | 49.9 W (0.669 J/token) | tg512 sustained (76.29) | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Whisper-large-v3-turbo | `bfp4-packed` | 125 | ASR RTF (2-window) | 0.0200 | 41.7 W | warm traced | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | 125 | Warm TTS RTF | 0.312 | 47.2 W | warm traced | 2026-12-13 |
| DEEPX DX-M1 (PCIe Gen3 x4) | openpilot v0.11.2 `driving_supercombo` | INT8 (`dx-com` 2.5.1, 100% NPU) | - | Single / 3-core async (FPS) | 85.46 / 240.61 | 6.993 ms NPU (cos 0.99711, 50 C) | - | 2026-12-13 |
| DEEPX DX-M1 (PCIe Gen3 x4) | openpilot v0.11.2 `dmonitoring_model` | INT8 (`dx-com` 2.5.1, 100% NPU) | - | Single / 3-core async (FPS) | 83.17 / 134.05 | 1.312 ms NPU (cos 0.99142, 50 C) | - | 2026-12-13 |
| Qualcomm QCS6490 (Hexagon HTP v68) | Kanana-2-o-1.3b Audio Tower | Custom QNN `W8A16` | - | Audio RTF (5.12 s) | 0.0124 | 63.6 ms (cosine 0.9899 vs FP32) | - | 2026-12-13 |
| Qualcomm QCS6490 (Hexagon HTP v68) | Kanana-2-o-1.3b Vision Tower | Custom QNN `W8A16` | - | Latency (ms, 384x384) | 797.7 | cosine 0.9881 vs FP32 | - | 2026-12-13 |
| Qualcomm QCS6490 (Kryo CPU, 4 big) | SenseVoice-Small | INT8 (`sherpa-onnx`) | - | ASR RTF (Korean) | 0.046 | 69 C (CER 8.9%, 79 ms) | - | 2026-10-04 |
| Qualcomm QCS6490 (Kryo CPU, 4 big) | Kanana-2-o-1.3b | GGUF `Q4_K_M` (`b13171`) | - | tg32 d0 (tok/s) | 19.71 | pp128 at 86.38 | - | 2026-12-13 |

## Quantization-grid simulation (MuJoCo EGL)

Closed-loop robotics policy evaluations using exact TT-NN `bfloat4_b` and `bfloat8_b` weight quantization grids simulated in MuJoCo 3.3.1 EGL (not executed on Blackhole silicon). Each precision arm ran 150 paired episodes (100 LIBERO-Spatial + 50 LIBERO-10 Long) with identical seeds and initial flow-matching noise. The 3-episode margin between `bfloat4_b` GPTQ+CD (146/150) and BF16 (143/150) lies well within sampling noise (`McNemar exact p = 0.4531`) and indicates parity with BF16 rather than superiority. Full 9-arm breakdown: [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md#robotics-policy-quantization-grid-simulation-gr00t-n17-3b-mujoco-libero).

| Model | Precision arm | Combined success (%) | Episodes | 95% Wilson CI (%) | McNemar exact p vs BF16 | Date |
| --- | --- | ---: | --- | --- | ---: | --- |
| GR00T-N1.7-LIBERO | BF16 reference | 95.33 | 143/150 | 90.68 to 97.72 | reference | 2026-12-13 |
| GR00T-N1.7-LIBERO | Uniform `bfloat8_b` (RTN) | 95.33 | 143/150 | 90.68 to 97.72 | 1.0000 | 2026-12-13 |
| GR00T-N1.7-LIBERO | Uniform `bfloat4_b` (native GPTQ+CD) | 97.33 | 146/150 | 93.34 to 98.96 | 0.4531 | 2026-12-13 |

## Methodology and open-source stack

- Measurement rules, power telemetry scopes, accuracy protocols, glossary, and hardware specs: [docs/methodology.md](docs/methodology.md).
- Tenstorrent open-source runtime, kernels, and quantizer: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), and [oTensix](https://github.com/XylolabsInc/oTensix).
- DEEPX DX-M1 open-source compiler pipeline and `.dxnn` weights: [dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot), [openpilot-v0.11.2-DX-M1](https://huggingface.co/Xylolabs/openpilot-v0.11.2-DX-M1), and [DEEPX DX-M1 collection](https://huggingface.co/collections/Xylolabs/deepx-dx-m1-6b1e5fb272765c22db796cf5).
- Quantized model weights and per-model accuracy evaluations: [huggingface.co/Xylolabs](https://huggingface.co/Xylolabs).

## License

MIT ([LICENSE](LICENSE)).
