<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>npu-benchmarks</h1>

</div>

On-device AI benchmark measurements collected by Xylolabs on Tenstorrent Blackhole, Qualcomm QCS6490, and reference GPU, Apple Silicon, and ARM CPU platforms.
All LLM headlines use batch size 1 and plain decode with multi-token prediction off, paired with machine-readable CSV datasets and exact software, precision, and power conditions.

## Hardware coverage

| Platform | Accelerator | Workloads measured | Documentation | Data |
| --- | --- | --- | --- | --- |
| Tenstorrent TT-QuietBox 2 | 4 x Blackhole p300c (128 GB GDDR6) | 114 exact 1c/2c LLM/VLM runs, 21 single-chip `--kernels` runs, 12 four-chip TP4 runs, 3 experimental 100B-320B MoE runs, Whisper ASR, Qwen3-TTS, Chronos-3, Z-Image/Ming-Image, GR00T LIBERO | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [tenstorrent-blackhole-llm.csv](data/tenstorrent-blackhole-llm.csv), [tenstorrent-blackhole-tasks.csv](data/tenstorrent-blackhole-tasks.csv) |
| Qualcomm QCS6490 (Radxa Dragon Q6A) | Hexagon HTP v68 NPU + 8-core Kryo CPU | 28 speech (Whisper, SenseVoice, Qwen3-ASR, Piper, Supertonic 3), local LLM, 25-min soak, and Raspberry Pi 5 comparison rows | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490.csv](data/qualcomm-qcs6490.csv) |
| DEEPX DX-M1 | M.2 2280 NPU (25 TOPS INT8, 3.92 GiB LPDDR5) | Custom Xylolabs `dx-com` ports in progress (precompiled third-party binaries excluded) | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | pending custom silicon runs |
| Cross-hardware baselines | NVIDIA H200, DGX Spark GB10, Apple M5 Max/M4, iPad M5/M4, Intel Arc B390, Snapdragon 8 Elite Gen 5, Pi 5 | 166 in-house LLM rows plus cross-platform speech comparisons | [cross-hardware.md](docs/cross-hardware.md) | [cross-hardware-llm.csv](data/cross-hardware-llm.csv) |

## Headline measurements

Selected plain-decode (batch 1, MTP off) and real-time speech highlights from physical hardware.

| Platform | Model | Precision / Variant | Metric | Result | Power / Temp | Date |
| --- | --- | --- | --- | ---: | --- | --- |
| Blackhole p300c (4 chips TP4) | gpt-oss-20b | `bfp8-packed` | tg128 d0 (tok/s) | 173.04 | 195.7 W (1.185 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | gpt-oss-20b | `bfp4-packed` | tg128 d0 (tok/s) | 171.65 | 187.9 W (1.065 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Qwen3.5-9B | `bfp4-packed` | tg128 d0 (tok/s) | 124.11 | 202.3 W (1.707 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Mistral-7B-Instruct-v0.3 | `bfp4-packed` | tg128 d0 (tok/s) | 124.11 | 208.0 W (1.640 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Llama-3.1-8B | `bfp8-packed` | tg128 d0 (tok/s) | 105.97 | 224.1 W (2.147 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Qwen3-14B | `bfp4-packed` | tg128 d0 (tok/s) | 74.51 | 212.6 W (3.331 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | Qwen3.8-27B | `bfp4-packed` | tg128 d0 (tok/s) | 51.56 | 231.6 W (4.781 J/token) | 2026-12-13 |
| Blackhole p300c (4 chips TP4) | gemma-4-31B | `bfp4` | tg128 d0 (tok/s) | 35.65 | 248.0 W (7.010 J/token) | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Qwen3-0.6B | `bfp4-packed` | tg128 d0 (tok/s) | 248.14 | 41.8 W (0.160 J/token) | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Nemotron-3-Nano-30B-A3B | `bfp4` | tg128 d0 (tok/s) | 76.46 | 49.9 W (0.669 J/token) | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Whisper-large-v3-turbo | `bfp4-packed` | ASR RTF | 0.0200 | 41.7 W | 2026-12-13 |
| Blackhole p300c (1 chip, `--kernels`) | Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | Warm TTS RTF | 0.312 | 47.2 W | 2026-12-13 |
| Blackhole TT-NN BFP4 grid (LIBERO) | GR00T-N1.7-LIBERO | `bfloat4_b` GPTQ+CD | Closed-loop success (%) | 97.33 | 146/150 episodes (BF16: 95.33%) | 2026-12-13 |
| Qualcomm QCS6490 (Hexagon HTP v68) | Whisper-large-v3-turbo | AI Hub `w8a16` | ASR RTF (Korean) | 0.90 | 63 C (CER 3.1%, 1546 ms) | 2026-10-04 |
| Qualcomm QCS6490 (Kryo CPU, 4 big) | SenseVoice-Small | INT8 (`sherpa-onnx`) | ASR RTF (Korean) | 0.046 | 69 C (CER 8.9%, 79 ms) | 2026-10-04 |

## Methodology and open-source stack

- Measurement rules, power telemetry, accuracy protocols, and hardware specs: [docs/methodology.md](docs/methodology.md).
- Tenstorrent open-source runtime, kernels, and quantizer: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), and [oTensix](https://github.com/XylolabsInc/oTensix).
- Quantized model weights and per-model accuracy evaluations: [huggingface.co/Xylolabs](https://huggingface.co/Xylolabs).

## License

MIT ([LICENSE](LICENSE)).
