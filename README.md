<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu-benchmarks</h1>

<p align="center"><b>Measured speed and power of on-device AI on NPUs</b></p>

<p align="center">
  <a href="docs/methodology.md">Methodology</a> ·
  <a href="docs/npu-comparison.md">NPU comparison</a> ·
  <a href="docs/cross-hardware.md">Cross-hardware</a> ·
  <a href="https://huggingface.co/Xylolabs">Hugging Face</a>
</p>

Batch-1 plain-decode (MTP off) speed, power, and accuracy data across Tenstorrent Blackhole, DEEPX DX-M1, Mobilint MLA100 (ARIES), Qualcomm Hexagon (QCS6490 DragonWing), and GPU/CPU baselines.

## Platforms and data

x86 PCIe NPU host (DX-M1 and MLA100): AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic).

| Platform | Hardware | Dataset | Report | CSV |
| --- | --- | --- | --- | --- |
| Tenstorrent Blackhole | 4 x Blackhole p300c (128 GB GDDR6) | 580 LLM/VLM rows (1c/2c/4c, up to 422B) + 74 ASR/TTS/vision/MuJoCo rows | [tenstorrent-blackhole.md](docs/tenstorrent-blackhole.md) | [llm](data/tenstorrent-blackhole-llm.csv), [tasks](data/tenstorrent-blackhole-tasks.csv) |
| DEEPX DX-M1 | DX-M1 (4 GB LPDDR5, PCIe 3.0 x4 8 GT/s, fw 2.7.6, `dxm1-open 3.2.2`) | 110 open-stack rows (`dxcc` + `dx-com` LLMs, VLMs, ASR, TTS, vision) + 16 openpilot rows | [deepx-dx-m1.md](docs/deepx-dx-m1.md) | [open-runtime](data/deepx-dx-m1-open-runtime.csv), [deepx-dx-m1](data/deepx-dx-m1.csv) |
| Mobilint MLA100 (ARIES) | MLA100 (PCIe 4.0 x8 16 GT/s, 8 local + 2 global cores, 16 GiB LPDDR4X, fw `1.2.8`) | 65 open-stack rows (`aries-open-runtime` + `mxcc`) + 1,779 `qbruntime 1.6.0` rows | [mobilint-mla100.md](docs/mobilint-mla100.md) | [mobilint-mla100](data/mobilint-mla100.csv), [official](data/mobilint-mla100-official.csv) |
| Qualcomm (QCS6490 DragonWing) | Hexagon HTP v68 NPU + Kryo CPU | 106 rows across 62 `-QC` repos + Kryo CPU baselines | [qualcomm-qcs6490.md](docs/qualcomm-qcs6490.md) | [qualcomm-qcs6490](data/qualcomm-qcs6490.csv) |
| Cross-hardware | NVIDIA H200, GB10, Apple Silicon, Arc B390, Snapdragon, Pi 5 | 233 LLM rows + speech tables | [cross-hardware.md](docs/cross-hardware.md), [npu-comparison.md](docs/npu-comparison.md) | [cross-hardware-llm](data/cross-hardware-llm.csv) |

## Charts

Generated from `data/*.csv` with [scripts/render_charts.py](scripts/render_charts.py). Scaling, edge NPU, vision/speech, bandwidth efficiency, and runtime comparison charts live in [docs/npu-comparison.md](docs/npu-comparison.md), [docs/cross-hardware.md](docs/cross-hardware.md), [docs/deepx-dx-m1.md](docs/deepx-dx-m1.md), and [docs/mobilint-mla100.md](docs/mobilint-mla100.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/cross-hardware-same-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/cross-hardware-same-model-light.png">
  <img alt="Same-model LLM decode throughput across hardware" src="assets/charts/cross-hardware-same-model-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/npu-only-llm-by-model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/charts/npu-only-llm-by-model-light.png">
  <img alt="NPU-only LLM and VLM decode throughput by model across all four dedicated NPUs" src="assets/charts/npu-only-llm-by-model-light.png" width="100%">
</picture>

## Snapshot (batch 1, MTP off)

Full tables (power, TTFT, KL, vision, speech, openpilot, and GR00T MuJoCo simulation) live in `docs/`.

| Platform | Model | Config | Decode (tok/s) | Notes |
| --- | --- | --- | ---: | --- |
| Blackhole p300c (1c) | Llama-3.2-1B-Instruct | `bfp4-packed`, `--kernels` | 279.54 | `tg128 d0`, 65.6 W (0.205 J/tok) |
| Blackhole p300c (4c TP4) | Qwen3.6-35B-A3B | `bfp4-packed`, `--kernels` | 97.86 | `tg128 d0`, 167.2 W (1.712 J/tok) |
| Mobilint MLA100 | Qwen2.5-0.5B-Instruct | MXQv8, `aries-open` | 137.84 | TTFT 10.72 ms, 1.59 GiB DDR |
| Mobilint MLA100 | A.X-3.1-Light (7.26B) | W4A8 4-core, `mxcc` | 14.70 | 3.42 GiB DDR, `--mmap-imem` |
| DEEPX DX-M1 | Qwen2.5-0.5B-Instruct | INT8 DXNN v9, `dxcc` | 61.75 | TTFT 144.0 ms, Wiki KL 0.0160 |
| DEEPX DX-M1 | Gemma-4-E2B-it | INT8 DXNN v9, `dxcc` | 15.77 | TTFT 378.0 ms, ViT + Audio on NPU |
| QCS6490 DragonWing | MiniCPM5-1B | `W4A16`, HTP v68 | 22.04 | `tg32` (`pp128` 611.27), 176 MB RSS |
| QCS6490 DragonWing | Gemma-4-E2B-it | `W4A16` + INT8 PLE, HTP v68 | 7.52 | `tg32` (`pp128` 218.46), 488 MB RSS |

## Related repositories

- Tenstorrent: [tensix-runner](https://github.com/XylolabsInc/tensix-runner), [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq), [tt-strata](https://github.com/XylolabsInc/tt-strata), [oTensix](https://github.com/XylolabsInc/oTensix), [tensix-video](https://github.com/XylolabsInc/tensix-video)
- DEEPX: [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot), [HF DEEPX](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5)
- Mobilint: [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite), [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler)
- Qualcomm: [HF QC NPU](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87)

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
