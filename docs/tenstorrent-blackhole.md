# Tenstorrent Blackhole

The single-user `tensix-runner` results are from a system with four Blackhole p300c chips across two dual-chip boards (32 GB GDDR6 per chip, 128 GB total, 11 x 10 Tensix core grid per chip) on Ubuntu 24.04.5 LTS with TT-NN 0.83.0, TT-KMD 2.12.0, and firmware 19.15.0. They use batch size 1 and plain autoregressive decode with multi-token prediction off, with `flung-8b` marked as a block-diffusion decoder. Three rows of the experimental four-chip table use `TENSIX_DECODE_PROGRAM=fast`.

Machine-readable data: [LLM and VLM](../data/tenstorrent-blackhole-llm.csv), [multi-user decode](../data/tenstorrent-blackhole-batch.csv), and [other tasks](../data/tenstorrent-blackhole-tasks.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/blackhole-scaling-and-energy-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/blackhole-scaling-and-energy-light.png">
  <img alt="Tenstorrent Blackhole p300c multi-chip scaling and chip energy efficiency" src="../assets/charts/blackhole-scaling-and-energy-light.png" width="100%">
</picture>

## Four-chip tensor-parallel LLM results (`--chips 4 --kernels`)

Recorded across four Blackhole p300c chips over a 1 x 4 `FABRIC_1D_RING` mesh (2 active 400G links per edge) using `tensix-runner` before v0.2.0 and `tensix-kernels`, traced plain decode, batch 1, mean of 3 runs.
Chip Vcore power is sampled at 4 Hz from TT-KMD `hwmon` `power1_input` summed across four chips over sustained decode windows (`tg256` / `tg512`). Per-chip TDP limit is 180 W (`1,350 MHz`) except the two stock 125 W `gemma-4-31B` runs.

| Model | Variant | TDP / chip (W) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Sustained tg (tok/s) | Chip power (W) | Chip energy (J/token) | Parity | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| gpt-oss-20b | `bfp8-packed` | 180 | 996.6 | 180.24 | 164.77 | 177.84 | 197.8 | 1.112 | eager==traced 32/32 | 2026-12-13 |
| gpt-oss-20b | `bfp4-packed` | 180 | 670.5 | 171.65 | 162.62 | 176.43 | 187.9 | 1.065 | eager==traced 32/32 | 2026-12-13 |
| Qwen3.5-4B | `bfp4-packed` | 180 | 5,188.8 | 160.00 | 156.02 | 178.04 | 207.0 | 1.163 | greedy-32 32/32, min layer PCC 0.999966 | 2026-12-17 |
| Qwen3-4B | `bfp4-packed` | 180 | 7,816.1 | 146.50 | 124.83 | 160.19 | 199.4 | 1.245 | greedy-32 31+1/32, min layer PCC 0.999991 | 2026-12-17 |
| Nemotron-3-Nano-30B-A3B | `bfp4` | 180 | 501.1 | 127.17 | 127.11 | - | 177.8 | 1.398 | eager==traced 32/32 (grouped pp512: 1036.5) | 2026-12-13 |
| Mistral-7B-v0.3 | `bfp4-packed` | 180 | 8,946.9 | 125.83 | 111.72 | 134.58 | 227.7 | 1.692 | greedy-32 32/32, min layer PCC 0.999991 | 2026-12-17 |
| Qwen3.5-9B | `bfp4-packed` | 180 | 5,667.3 | 124.11 | 120.57 | 118.53 | 202.3 | 1.707 | eager==traced 32/32 | 2026-12-13 |
| Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | 8,030.0 | 124.11 | 119.51 | 126.84 | 208.0 | 1.640 | eager==traced 32/32 | 2026-12-13 |
| Ornith-1.5-9B | `bfp4-packed` | 180 | 5,554.3 | 119.62 | 118.19 | 130.67 | 236.2 | 1.807 | greedy-32 31+1/32, min layer PCC 0.999974 | 2026-12-17 |
| clef-flash | `bfp4-packed` | 180 | 5,112.7 | 118.95 | 109.09 | 131.99 | 236.9 | 1.794 | greedy-32 31+1/32, min layer PCC 0.999951 | 2026-12-17 |
| Llama-3.1-8B-Instruct | `bfp4-packed` | 180 | 8,335.4 | 114.31 | 102.41 | 121.75 | 245.8 | 2.019 | greedy-32 32/32, min layer PCC 0.999983 | 2026-12-17 |
| Sico-GUI-9B | `bfp4_obs_v2-packed` | 180 | 3,049.6 | 112.81 | 107.92 | 129.95 | 233.3 | 1.796 | greedy-32 32/32, min layer PCC 0.999992 | 2026-12-17 |
| Llama-3.1-8B | `bfp8-packed` | 180 | 7,014.8 | 105.97 | 91.01 | 104.39 | 224.1 | 2.147 | eager==traced 32/32 | 2026-12-13 |
| medgemma-2-26B-A4B-it | `bfp4-packed` | 180 | 3,491.9 | 105.77 | 101.41 | 115.58 | 196.4 | 1.699 | eager==traced 32/32 (min layer PCC 0.991663) | 2026-12-18 |
| Nanbeige4.3-3B | `bfp4-packed` | 180 | 6,373.2 | 104.87 | 89.29 | 114.97 | 229.0 | 1.992 | greedy-32 30+2/32, min layer PCC 0.999987 | 2026-12-17 |
| Qwen3.6-35B-A3B | `bfp4-packed` | 180 | 2,947.4 | 97.86 | 96.02 | 97.67 | 167.2 | 1.712 | eager==traced 32/32 | 2026-12-13 |
| medgemma-2-26B-A4B-it | `bfp8-packed` | 180 | 3,195.0 | 96.37 | 92.23 | 108.90 | 204.9 | 1.881 | eager==traced 32/32 (min layer PCC 0.999243) | 2026-12-18 |
| gemma-4-26B-A4B-it | `bfp8-packed` | 180 | 3,218.7 | 96.00 | 92.03 | 108.94 | 205.5 | 1.887 | eager==traced 32/32 (min layer PCC 0.999788) | 2026-12-17 |
| Qwen3-8B | `bfp4-packed` | 180 | 7,859.3 | 86.46 | 93.51 | 98.67 | 207.8 | 2.106 | eager==traced 32/32 | 2026-12-13 |
| Phi-4-reasoning-plus | `bfp4-packed` | 180 | 4,210.7 | 79.44 | 65.80 | 84.38 | 263.4 | 3.122 | greedy-32 32/32, min layer PCC 0.999993 | 2026-12-17 |
| gemma-4-12B-it | `bfp4-packed` | 180 | 4,864.2 | 77.15 | 73.56 | 83.91 | 233.0 | 2.777 | greedy-32 32/32, min layer PCC 0.999984 | 2026-12-17 |
| gemma-4-E4B-it | `bfp4-packed` | 180 | 3,868.7 | 76.58 | 74.81 | 89.26 | 192.4 | 2.156 | greedy-32 32/32, min layer PCC 0.999980 | 2026-12-17 |
| medgemma-2-E4B-it | `bfp4-packed` | 180 | 3,912.4 | 76.20 | 74.17 | 88.77 | 190.2 | 2.143 | eager==traced 32/32, min layer PCC 0.999970 | 2026-12-17 |
| Qwen4-35B-A3B | `bfp4` | 180 | 1,851.8 | 75.38 | - | 75.42 | 178.3 | 2.364 | d1536: 74.93 | 2026-12-13 |
| Qwen3-14B | `bfp4-packed` | 180 | 4,923.5 | 74.51 | 70.45 | 63.82 | 212.6 | 3.331 | eager==traced 32/32 | 2026-12-13 |
| Qwen4-35B-A3B | `bfp4-packed` | 180 | 1,801.8 | 70.86 | - | 78.29 | 188.2 | 2.403 | eager==traced 32/32 | 2026-12-17 |
| gemma-4-12B-it-qat-q4_0-unquantized | `bfp4-gateup-packed` | 180 | 4,541.0 | 69.97 | 67.28 | 78.55 | 245.7 | 3.128 | greedy-32 31+1/32, min layer PCC 0.999985 | 2026-12-17 |
| clef-2 | `bfp4-packed` | 180 | 1,356.9 | 67.54 | - | 78.40 | 189.4 | 2.416 | eager==traced 32/32 (d1536: 68.55) | 2026-12-15 |
| phi-4 | `bfp4-packed` | 180 | 4,381.8 | 65.25 | 54.18 | 64.36 | 234.2 | 3.639 | eager==traced 32/32 | 2026-12-13 |
| GLM-4.7-Flash | `bfp4` | 180 | 616.4 | 56.52 | 46.78 | - | 164.3 | 2.926 | traced | 2026-12-13 |
| Qwen3.8-27B | `bfp4-packed` | 180 | 2,231.0 | 51.56 | 48.89 | 48.45 | 231.6 | 4.781 | eager==traced 32/32 | 2026-12-13 |
| Qwen3.5-27B | `bfp4-packed` | 180 | 2,158.0 | 51.32 | 50.77 | 51.38 | 234.4 | 4.563 | eager==traced 32/32 | 2026-12-13 |
| Nanbeige4.3-33B | `bfp4-packed` | 180 | 627.0 | 46.05 | 42.48 | 48.29 | 285.8 | 5.918 | greedy-32 30+2/32, min layer PCC 0.999993 | 2026-12-17 |
| medgemma-2-26B-A4B-it | `bfp4` | 180 | 1,102.0 | - | 44.85 | 45.86 | 167.2 | 3.645 | eager==traced 32/32 | 2026-12-13 |
| medgemma-2-26B-A4B-it | `bfp8` | 180 | 912.0 | 45.82 | 44.55 | - | 173.5 | 3.798 | eager==traced 32/32 | 2026-12-13 |
| AREX-2 | `bfp4-packed` | 180 | 1,785.2 | 45.73 | 45.41 | 52.70 | 264.6 | 5.020 | greedy-32 32/32, min layer PCC 0.999972 | 2026-12-17 |
| Qwen3.6-27B | `bfp4-packed` | 180 | 1,221.1 | 45.28 | 43.72 | 49.86 | 262.1 | 5.257 | greedy-32 32/32, min layer PCC 0.999976 | 2026-12-16 |
| Qwen3-32B | `bfp4` | 180 | 2,462.2 | 45.27 | 43.62 | 45.30 | 244.7 | 5.402 | eager==traced 32/32 | 2026-12-13 |
| Qwen3-32B | `bfp4-packed` | 180 | 2,392.8 | 42.90 | 39.28 | 45.40 | 271.7 | 5.984 | greedy-32 31+1/32 (min layer PCC 0.999947) | 2026-12-17 |
| Qwen3.8-27B | `bfp8-packed` | 180 | 2,054.6 | 38.72 | 38.07 | 38.53 | 252.9 | 6.564 | eager==traced 32/32 | 2026-12-13 |
| ETA0-27B | `bfp8-packed` | 180 | 2,019.2 | 38.15 | 37.76 | 38.92 | 271.3 | 6.972 | greedy-32 32/32 (min layer PCC 0.999992) | 2026-12-15 |
| gemma-4-31B | `bfp4 (ring)` | 180 | 987.6 | - | 36.28 | 37.86 | 256.5 | 6.773 | eager==traced 32/32 | 2026-12-13 |
| gemma-4-12B-it | `bfp8` | 180 | 3,996.4 | 37.61 | 36.12 | 37.15 | 205.7 | 5.537 | eager==traced 32/32 | 2026-12-13 |
| gemma-4-31B-it | `bfp4-mlp-packed` | 180 | 946.3 | 37.54 | 35.36 | 44.46 | 276.1 | 6.209 | greedy-32 32/32, min layer PCC 0.999982 | 2026-12-17 |
| gemma-4-31B | `bfp4` | 125 | 1,517.9 | 35.65 | 32.02 | 35.37 | 248.0 | 7.010 | eager==traced 32/32 | 2026-12-13 |
| gemma-4-31B-it-qat-q4_0-unquantized | `bfp4-gateup-packed` | 180 | 977.5 | 34.10 | 35.08 | 40.03 | 274.3 | 6.853 | greedy-32 32/32 | 2026-12-16 |
| gemma-4-31B | `bfp8-packed` | 180 | 741.9 | 30.13 | 28.30 | 34.78 | 278.9 | 8.019 | greedy-32 31+1/32, min layer PCC 0.999992 | 2026-12-16 |
| gemma-4-31B | `bfp8` | 125 | 1,537.4 | 29.99 | 27.39 | 29.71 | 249.0 | 8.380 | eager==traced 32/32 | 2026-12-13 |
| gemma-4-31B-it-qat-q4_0-unquantized | `bfp8-packed` | 180 | 598.2 | 28.90 | 28.18 | 34.59 | 273.9 | 7.920 | greedy-32 32/32 | 2026-12-16 |

- `Qwen3.5-9B` (`bfp4-packed`) and `Mistral-7B-Instruct-v0.3` (`bfp4-packed`) independently averaged `124.11` at `tg128 d0` (`124.14, 123.94, 124.24` vs `124.82, 121.84, 125.66`) while diverging at `d4096` (`120.57` vs `119.51`) and `tg256` (`118.53` vs `126.84`).
- `Qwen3-8B` (`bfp4-packed`) ramped across `d0` repeats (`81.06, 88.40, 89.91`, mean `86.46`), reaching `93.51` at `d4096` and `98.67` over `tg256`.
- `Nemotron-3-Nano-30B-A3B` (`bfp4`) reaches `1,036.5` tokens per second on grouped prefill (`501.1` ungrouped).

### Four chips with TT-NN's own ops (125 W)

Recorded on 2026-12-13 with `tensix-runner` before v0.2.0 and TT-NN's own ops (`--chips 4 --trace`, stock 125 W per-chip TDP limit) using three 512-token decode windows (`1,536` tokens) for chip power telemetry.

| Model | Variant | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Power-run tg512 (tok/s) | Chip power (W) | Chip energy (J/token) | Parity | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| gemma-4-31B | `bfp4` | 1,398.7 | 15.86 | 14.80 | 15.77 | 220.2 | 13.963 | 32/32 (min layer PCC 0.999990) | 2026-12-13 |
| gemma-4-31B | `bfp8` | 1,391.0 | 15.58 | 14.57 | 15.53 | 226.1 | 14.558 | 31+1/32 (min layer PCC 0.999991) | 2026-12-13 |

## Two-chip tensor-parallel custom-kernel results (`--chips 2 --kernels`)

Recorded across two Blackhole p300c chips on one dual-chip board (`180 W` per-chip TDP limit, `tensix-kernels`, `tensix-runner`, exact mode, traced plain decode, batch 1, MTP off). The `Qwen3-4B` speeds are from 2026-12-21; its power figures are from 2026-12-17. `Chip energy (J/token)` comes from the sustained `tg512` power window (`1,536` tokens).

| Model | Variant | TDP / chip (W) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Power-run tg512 (tok/s) | Chip power (W) | Chip energy (J/token) | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Llama-3.2-1B-Instruct | `bfp4-packed` | 180 | 19,007.1 | 382.47 | 325.38 | 427.12 | 111.90 | 0.262 | greedy-32 32/32 (min layer PCC 0.999986) |
| Llama-3.2-3B-Instruct | `bfp4-packed` | 180 | 11,122.4 | 201.32 | 166.23 | 221.31 | 128.60 | 0.581 | greedy-32 31+1/32 (min layer PCC 0.999985) |
| Nemotron-3-Nano-30B-A3B | `bfp4` | 180 | - | 185.60 | 182.76 | 185.36 | 111.06 | 0.599 | eager==traced 32/32 |
| gpt-oss-20b | `bfp4-packed` | 180 | 1,146.4 | 183.63 | 162.62 | 186.39 | 117.70 | 0.631 | eager==traced 32/32 |
| Phi-4-mini-instruct | `bfp4-packed` | 180 | 7,505.5 | 148.35 | 121.82 | 154.63 | 123.00 | 0.796 | greedy-32 32/32 (min layer PCC 0.999988) |
| Qwen3-4B-Instruct-2507 | `bfp4-packed` | 180 | 6,072.1 | 145.41 | 111.80 | 166.82 | 128.00 | 0.767 | greedy-32 31+1/32 (min layer PCC 0.999977) |
| Qwen3-4B | `bfp4-packed` | 180 | 8,440.1 | 151.93 | 126.96 | 163.65 | 120.20 | 0.735 | eager==traced 32/32 |
| Mistral-7B-v0.3 | `bfp4-packed` | 180 | 5,715.8 | 125.72 | 107.63 | 133.35 | 151.30 | 1.135 | greedy-32 32/32 (min layer PCC 0.999990) |
| Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | 5,706.7 | 125.54 | 108.36 | 133.62 | 149.30 | 1.118 | greedy-32 32/32 (min layer PCC 0.999991) |
| Phi-4-mini-reasoning | `bfp4-packed` | 180 | 2,732.2 | 123.62 | - | 177.48 | 130.70 | 0.736 | eager==traced 32/32 (min layer PCC 0.999986) |
| Qwen3.5-4B | `bfp4-packed` | 180 | 5,591.1 | 118.94 | 116.12 | 131.61 | 119.40 | 0.907 | greedy-32 32/32 (min layer PCC 0.999982) |
| medgemma-2-26B-A4B-it | `bfp4` | 180 | 2,935.6 | 113.92 | 108.83 | 114.85 | 100.67 | 0.877 | eager==traced 32/32 |
| medgemma-2-26B-A4B-it | `bfp4-packed` | 180 | 3,269.0 | 112.92 | 105.30 | 126.17 | 113.90 | 0.903 | eager==traced 32/32 (min layer PCC 0.991703) |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B | `bfp4-packed` | 180 | 1,022.4 | 110.59 | 110.94 | 116.21 | 113.50 | 0.977 | greedy-32 30+2/32 |
| Qwen3-8B | `bfp4-packed` | 180 | 5,553.6 | 109.79 | 94.84 | 116.87 | 147.90 | 1.266 | greedy-32 32/32 (min layer PCC 0.999991) |
| Qwen3-8B-Base | `bfp4-packed` | 180 | 4,742.5 | 106.51 | 89.02 | 117.57 | 141.90 | 1.207 | greedy-32 32/32 (min layer PCC 0.999956) |
| gemma-4-26B-A4B | `bfp4-packed` | 180 | 3,099.0 | 103.71 | 98.58 | 122.14 | 112.50 | 0.921 | greedy-32 32/32 |
| gemma-4-E2B-it | `bfp4-mlp-packed` | 180 | 5,141.8 | 99.42 | 89.32 | 117.97 | 101.20 | 0.858 | greedy-32 32/32 (min layer PCC 0.999977) |
| Llama-3.1-8B | `bfp4-packed` | 180 | 2,988.9 | 98.83 | 86.12 | 106.74 | 139.30 | 1.305 | greedy-32 32/32 (min layer PCC 0.999982) |
| Qwen3.6-35B-A3B | `bfp4-packed` | 180 | 2,521.3 | 97.85 | 95.80 | 108.28 | 103.10 | 0.952 | eager==traced 32/32 |
| medgemma-2-26B-A4B-it | `bfp8-packed` | 180 | 2,844.8 | 93.60 | 88.11 | 102.24 | 119.00 | 1.164 | greedy-32 31/32 (min layer PCC 0.999882) |
| gemma-4-26B-A4B-it | `bfp8-packed` | 180 | 2,873.8 | 93.38 | 88.02 | 102.04 | 118.60 | 1.162 | eager==traced 32/32 (min layer PCC 0.999774) |
| gemma-4-26B-A4B-it | `bfp4-packed` | 180 | 2,611.2 | 92.74 | 87.29 | 115.86 | 109.80 | 0.948 | eager==traced 32/32 (min layer PCC 0.999534) |
| clef-flash | `bfp4-packed` | 180 | 4,326.2 | 88.19 | 86.32 | 94.83 | 134.10 | 1.414 | greedy-32 31+1/32 (min layer PCC 0.999992) |
| Qwen3.5-9B-Base | `bfp4-packed` | 180 | 4,510.7 | 87.98 | 86.00 | 94.57 | 134.40 | 1.421 | greedy-32 32/32 (min layer PCC 0.999993) |
| Sico-GUI-9B | `bfp4_obs_v2-packed` | 180 | 4,504.3 | 87.80 | 85.89 | 94.37 | 131.40 | 1.392 | greedy-32 31+1/32 (min layer PCC 0.999991) |
| Nanbeige4.3-3B | `bfp4-packed` | 180 | 3,933.6 | 86.81 | 70.47 | 104.20 | 140.50 | 1.349 | greedy-32 31+1/32 (min layer PCC 0.999988) |
| Surogate3.7-35B-A3B | `bfp4-packed` | 180 | 2,460.8 | 86.60 | 85.11 | 95.89 | 102.90 | 1.073 | eager==traced 32/32 |
| Nanbeige4.3-3B | `bfp8-packed` | 180 | 4,716.5 | 85.16 | 73.12 | 88.48 | 140.40 | 1.588 | greedy-32 32/32 (min layer PCC 0.999988) |
| Llama-3.1-8B-Instruct | `bfp4-packed` | 180 | 3,630.2 | 83.80 | 80.26 | 104.43 | 148.30 | 1.420 | greedy-32 31+1/32 (min layer PCC 0.999984) |
| Qwen3.5-9B | `bfp4-packed` | 180 | 2,917.2 | 83.41 | 81.93 | 91.82 | 131.50 | 1.433 | greedy-32 32/32 (min layer PCC 0.999993) |
| clairic-flash | `bfp4-packed` | 180 | 4,267.8 | 81.02 | 79.52 | 86.69 | 136.50 | 1.575 | greedy-32 32/32 (min layer PCC 0.999994) |
| Qwen4-35B-A3B | `bfp4` | 180 | 1,519.0 | 80.29 | - | - | - | - | eager==traced 32/32 (d1536: 80.22) |
| medgemma-2-E4B-it | `bfp4-packed` | 180 | 4,287.6 | 77.84 | 75.98 | 88.93 | 111.90 | 1.258 | greedy-32 32/32 (min layer PCC 0.999968) |
| Ornith-1.5-9B | `bfp4-packed` | 180 | 2,920.0 | 77.74 | 77.68 | 88.70 | 131.70 | 1.485 | greedy-32 30+2/32 (min layer PCC 0.999993) |
| Llama-3.1-8B-Instruct | `bfp8-packed` | 180 | 3,847.9 | 77.30 | 66.96 | 88.10 | 150.60 | 1.710 | greedy-32 32/32 (min layer PCC 0.999986) |
| gemma-4-E4B | `bfp4-packed` | 180 | 3,448.8 | 74.98 | 71.49 | 87.91 | 106.60 | 1.212 | greedy-32 32/32 (min layer PCC 0.999975) |
| gemma-4-12B | `bfp4-packed` | 180 | 3,402.1 | 69.77 | 65.35 | 75.61 | 145.00 | 1.917 | greedy-32 32/32 (min layer PCC 0.999988) |
| Phi-4-reasoning-plus | `bfp4-packed` | 180 | 3,514.1 | 68.55 | 61.74 | 71.73 | 167.20 | 2.331 | greedy-32 32/32 (min layer PCC 0.999993) |
| gemma-4-E4B-it | `bfp4-packed` | 180 | 2,526.6 | 66.64 | 65.79 | 84.38 | 104.60 | 1.240 | greedy-32 32/32 (min layer PCC 0.999980) |
| Phi-4-reasoning | `bfp4-packed` | 180 | 3,425.9 | 65.48 | 58.80 | 70.28 | 165.20 | 2.351 | greedy-32 32/32 (min layer PCC 0.999992) |
| phi-4 | `bfp4-packed` | 180 | 3,433.6 | 61.64 | 58.84 | 67.15 | 159.20 | 2.371 | greedy-32 31+1/32 (min layer PCC 0.999992) |
| Qwen4-35B-A3B | `bfp4-packed` | 180 | 538.2 | 61.23 | - | 77.81 | 99.50 | 1.279 | eager==traced 32/32 |
| Qwen3-14B | `bfp4-packed` | 180 | 2,189.4 | 58.86 | 59.51 | 72.72 | 149.60 | 2.059 | greedy-32 32/32 (min layer PCC 0.999993) |
| gemma-4-12B-it | `bfp4-packed` | 180 | 2,969.1 | 58.04 | 53.08 | 60.34 | 116.67 | 1.934 | eager==traced 32/32 |
| gemma-4-12B-it-qat-q4_0-unquantized | `bfp4-gateup-packed` | 180 | 3,101.0 | 57.60 | 54.45 | 62.17 | 142.30 | 2.290 | greedy-32 31+1/32 (min layer PCC 0.999984) |
| Nanbeige4.3-33B | `bfp4-packed` | 180 | 702.2 | 37.48 | 34.59 | 38.51 | 167.50 | 4.350 | greedy-32 31+1/32 (min layer PCC 0.999987) |
| Qwen3-32B | `bfp4-packed` | 180 | 1,866.6 | 37.23 | 33.82 | 38.66 | 163.30 | 4.224 | greedy-32 30+2/32 (min layer PCC 0.999946) |
| Qwen3.8-27B | `bfp4-packed` | 180 | 1,600.9 | 31.92 | 31.42 | 33.60 | 142.90 | 4.251 | greedy-32 32/32 (min layer PCC 0.999978) |
| AREX-2 | `bfp4-packed` | 180 | 1,599.8 | 31.85 | 31.36 | 33.58 | 143.40 | 4.270 | greedy-32 32/32 (min layer PCC 0.999986) |
| Qwen3.6-27B | `bfp4-packed` | 180 | 1,166.7 | 31.32 | 30.68 | 33.15 | 143.00 | 4.314 | greedy-32 31+1/32 |
| Qwen3.5-27B | `bfp4-packed` | 180 | 1,472.4 | 30.60 | 30.05 | 33.08 | 142.20 | 4.299 | greedy-32 32/32 (min layer PCC 0.999988) |
| gemma-4-31B | `bfp4-packed` | 180 | 1,321.1 | 30.07 | 28.04 | 31.08 | 157.10 | 5.055 | greedy-32 31+1/32 |
| gemma-4-31B-it | `bfp4-mlp-packed` | 180 | 1,321.1 | 30.01 | 28.28 | 31.10 | 157.90 | 5.078 | greedy-32 32/32 (min layer PCC 0.999985) |
| Sophon-Realtime-32B-Flash | `bfp4d-packed` | 180 | 1,636.4 | 28.94 | 26.67 | 29.94 | 165.90 | 5.542 | greedy-32 32/32 (min layer PCC 0.999978) |
| gemma-4-31B-it-qat-q4_0-unquantized | `bfp4-gateup-packed` | 180 | 1,217.0 | 26.92 | 25.46 | 27.73 | 157.90 | 5.693 | greedy-32 32/32 |
| ETA0-27B | `bfp8-packed` | 180 | 1,351.0 | 23.06 | 22.79 | 23.98 | 142.80 | 5.957 | greedy-32 32/32 (min layer PCC 0.999993) |
| gemma-4-31B-it-qat-q4_0-unquantized | `bfp8-packed` | 180 | 1,107.2 | 22.92 | 21.92 | 23.52 | 153.20 | 6.513 | greedy-32 32/32 |
| gemma-4-31B | `bfp8-packed` | 180 | 679.2 | 22.39 | 21.36 | 23.27 | 152.60 | 6.559 | greedy-32 32/32 |

## Single-chip custom-kernel LLM and MoE results (`--kernels`)

Recorded on 2026-12-13 to 2026-12-21 on one Blackhole p300c chip (exact mode, plain decode except the block-diffusion decoder `flung-8b`, batch 1, MTP off; traced unless noted) with `tensix-runner` and custom `tensix-kernels`, both before v0.2.0, at 180 W TDP. The 125 W rows ran on an earlier build at the stock TDP. The CSV has the date of each row. The speeds of `flung-8b` are not comparable with those of the other models. `Chip energy (J/token)` comes from the `Power-run tg512` window (`1,536` tokens).

| Model | Variant | TDP / chip (W) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Power-run tg512 (tok/s) | Chip power (W) | Chip energy (J/token) | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MiniCPM5-1B | `bfp4` | 180 | 16,376.7 | 280.16 | 228.56 | 308.62 | 56.80 | 0.184 | greedy-32 31+1/32 |
| MiniCPM5-1B | `bfp8` | 180 | 17,133.5 | 253.79 | 210.17 | 277.45 | 60.00 | 0.216 | greedy-32 32/32 |
| Qwen3-0.6B | `bfp4-packed` | 180 | 6,950.6 | 250.23 | 192.24 | 308.01 | 54.10 | 0.176 | greedy-32 32/32 |
| Qwen3.5-0.8B | `bfp4-packed` | 180 | 6,981.1 | 225.63 | 185.49 | 252.74 | 47.50 | 0.188 | greedy-32 32/32 |
| Sico-GUI-0.8B | `bfp4` | 180 | 5,778.8 | 222.36 | 217.20 | 253.15 | 46.80 | 0.185 | greedy-32 32/32 |
| flung-8b | `bfp8` | 180 | 90.7 | 202.95 | 177.18 | 216.45 | 64.70 | 0.299 | flung-block 128/128 |
| Sico-GUI-0.8B | `bfp8` | 180 | 8,889.2 | 187.41 | 179.42 | 203.35 | 52.90 | 0.260 | greedy-32 32/32 |
| Qwen3-1.7B | `bfp4-packed` | 180 | 10,049.5 | 178.04 | 140.94 | 197.30 | 68.30 | 0.346 | greedy-32 32/32 |
| flung-8b | `bfp8-packed` | 180 | 101.1 | 177.51 | 151.79 | 154.17 | 57.80 | 0.487 | flung-block 128/128 |
| Sico-GUI-2B | `bfp4` | 180 | 5,928.4 | 164.61 | 158.74 | 185.06 | 65.80 | 0.356 | greedy-32 32/32 |
| Qwen3.5-2B | `bfp4-packed` | 180 | 5,418.0 | 158.64 | 159.07 | 183.68 | 59.30 | 0.323 | greedy-32 32/32 |
| Qwen3-1.7B | `bfp8-packed` | 180 | 6,411.9 | 158.44 | 131.13 | 172.67 | 69.60 | 0.403 | greedy-32 31+1/32 |
| Llama-3.2-3B-Instruct | `bfp4-packed` | 180 | 6,999.1 | 155.03 | 122.79 | 157.14 | 77.50 | 0.493 | greedy-32 31+1/32 |
| MiniCPM5-2B | `bfp4` | 180 | 8,115.1 | 151.48 | 123.96 | 164.36 | 63.30 | 0.385 | greedy-32 32/32 |
| Llama-3.2-3B | `bfp4-packed` | 180 | 4,355.0 | 136.73 | 113.53 | 161.29 | 81.00 | 0.503 | greedy-32 32/32 |
| Nemotron-3-Nano-30B-A3B | `bfp4` | 180 | - | 132.84 | 130.04 | 134.55 | 61.80 | 0.459 | eager==traced 32/32 |
| gpt-oss-20b | `bfp4-packed` | 180 | - | 127.61 | 115.05 | 126.56 | 64.65 | 0.511 | eager==traced 32/32 |
| MiniCPM5-2B | `bfp8` | 180 | 7,245.7 | 124.49 | 104.76 | 132.57 | 66.80 | 0.504 | greedy-32 32/32 |
| Phi-4-mini-reasoning | `bfp4-packed` | 180 | 5,876.4 | 117.64 | - | 118.11 | 77.20 | 0.653 | greedy-32 32/32 |
| Qwen3-4B-SafeRL | `bfp4-packed` | 180 | 5,492.3 | 114.62 | 93.73 | 119.87 | 74.50 | 0.622 | greedy-32 31+1/32 |
| Phi-4-mini-instruct | `bfp4-packed` | 180 | 5,399.7 | 114.34 | 95.85 | 120.48 | 75.60 | 0.629 | greedy-32 32/32 |
| Qwen3-4B-Base | `bfp4-packed` | 180 | 5,298.6 | 113.83 | 92.00 | 125.10 | 77.10 | 0.616 | greedy-32 32/32 |
| Qwen3-4B | `bfp4-packed` | 180 | 6,016.7 | 116.60 | 95.22 | 131.09 | 78.70 | 0.600 | eager==traced 32/32 |
| Llama-3.2-3B-Instruct | `bfp8-packed` | 180 | 5,845.9 | 103.03 | 91.61 | 114.56 | 76.20 | 0.665 | greedy-32 32/32 |
| Qwen3-4B-Instruct-2507 | `bfp4-packed` | 180 | 3,109.3 | 102.76 | 81.80 | 113.96 | 73.50 | 0.645 | greedy-32 32/32 |
| Sico-GUI-2B | `bfp8` | 180 | 6,493.2 | 102.71 | 101.59 | 110.24 | 63.00 | 0.571 | greedy-32 32/32 |
| Hy-MT3-1.8B | `bfp8` | 180 | 8,434.2 | 100.13 | 89.48 | 110.12 | 52.70 | 0.478 | greedy-32 32/32 |
| Qwen3-VL-4B-Instruct | `bfp4-packed` | 180 | 5,264.8 | 98.00 | 81.92 | 98.45 | 75.30 | 0.765 | greedy-32 32/32 |
| LFM3-1.7B | `bfp4` | 180 | 8,203.1 | 96.71 | 95.36 | 104.23 | 50.80 | 0.487 | greedy-32 31+1/32 |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B | `bfp4-packed` | 180 | 854.9 | 91.09 | 89.80 | 97.74 | 67.40 | 0.690 | greedy-32 31+1/32 |
| gpt-oss-20b | `bfp8-packed` | 180 | 687.0 | 91.05 | 90.63 | 86.61 | 70.50 | 0.814 | greedy-32 31+1/32 |
| gemma-4-E2B-it-qat | `bfp4-mlp-packed` | 180 | 3,984.3 | 90.61 | 89.79 | 105.68 | 53.00 | 0.502 | greedy-32 32/32 |
| Llama-3.2-3B | `bfp8-packed` | 180 | 3,437.3 | 90.25 | 81.56 | 112.12 | 74.70 | 0.667 | greedy-32 32/32 |
| gemma-4-E2B-it | `bfp4-mlp-packed` | 180 | 4,676.4 | 89.95 | 91.79 | 99.00 | 51.00 | 0.516 | greedy-32 32/32 |
| Sico-GUI-4B | `bfp4` | 180 | 3,790.5 | 89.78 | 86.37 | 98.97 | 64.90 | 0.655 | greedy-32 32/32 |
| gemma-4-26B-A4B | `bfp4-packed` | 180 | 2,519.7 | 89.28 | 80.54 | 101.85 | 62.40 | 0.612 | greedy-32 32/32 |
| gemma-4-26B-A4B-it | `bfp4-packed` | 180 | 2,675.6 | 88.67 | 79.07 | 98.52 | 65.20 | 0.662 | greedy-32 29+1/32 |
| Hy-MT3-1.8B | `bfp4` | 180 | 4,187.1 | 87.65 | 77.18 | 93.98 | 50.90 | 0.542 | greedy-32 32/32 |
| MiniCPM5-15B-A2.5B | `bfp8` | 180 | 419.7 | 87.11 | 81.79 | 87.94 | 54.10 | 0.615 | eager==traced 32/32 |
| Qwen3.5-4B | `bfp4-packed` | 180 | 3,759.6 | 87.10 | 83.13 | 92.52 | 69.60 | 0.752 | greedy-32 32/32 |
| gemma-4-E2B | `bfp4-packed` | 180 | 3,572.0 | 86.74 | 88.40 | 107.48 | 60.80 | 0.566 | greedy-32 32/32 |
| LFM3-1.7B | `bfp8` | 180 | 8,033.0 | 85.81 | 84.71 | 90.82 | 50.70 | 0.559 | greedy-32 31+1/32 |
| Qwen3-4B | `bfp8-packed` | 180 | 5,070.1 | 85.68 | 72.58 | 93.22 | 75.10 | 0.806 | eager==traced 32/32 |
| gemma-4-E2B | `bfp8-packed` | 180 | 5,122.0 | 85.16 | 82.19 | 99.97 | 55.60 | 0.556 | greedy-32 32/32 |
| Sophon-Realtime-4B-Flash | `bfp8` | 180 | 4,914.5 | 84.97 | 71.73 | 88.12 | 72.50 | 0.822 | greedy-32 32/32 |
| Qwen3-4B-Base | `bfp8-packed` | 180 | 4,116.1 | 84.53 | 64.85 | 88.64 | 80.90 | 0.913 | greedy-32 32/32 |
| Qwen3-4B-Instruct-2507 | `bfp8-packed` | 180 | 4,302.3 | 84.06 | 72.02 | 87.11 | 78.60 | 0.903 | greedy-32 32/32 |
| medgemma-2-26B-A4B-it | `bfp4` | 180 | 2,491.2 | 83.82 | 76.93 | 86.21 | 55.39 | 0.642 | eager==traced 32/32 |
| Qwen3-4B-SafeRL | `bfp8-packed` | 180 | 4,721.0 | 83.15 | 71.15 | 87.60 | 71.50 | 0.816 | greedy-32 32/32 |
| gemma-4-26B-A4B-it-qat | `bfp4-mlp-packed` | 180 | 2,323.9 | 80.96 | 73.83 | 88.35 | 63.30 | 0.716 | greedy-32 32/32 |
| Cosmos3-Nano | `text-bfp4-packed` | 180 | 4,247.5 | 80.96 | 69.32 | 84.71 | 83.10 | 0.981 | greedy-32 32/32 |
| Mistral-7B-v0.3 | `bfp4-packed` | 180 | 4,008.5 | 80.51 | 70.43 | 89.21 | 86.40 | 0.969 | greedy-32 32/32 |
| Qwen3.6-35B-A3B | `bfp4-packed` | 180 | 1,958.0 | 80.31 | 81.43 | 90.53 | 54.80 | 0.606 | eager==traced 32/32 |
| gemma-4-E2B | `bfp4-packed` | 125 | 3,679.8 | 80.28 | 80.42 | 81.65 | 46.33 | 0.567 | greedy-32 32/32 |
| gemma-4-E2B-it-qat | `bfp8-packed` | 180 | 4,523.0 | 79.37 | 83.24 | 98.59 | 63.80 | 0.647 | greedy-32 32/32 |
| Qwen3-4B-Thinking-2507 | `bfp8-packed` | 180 | 4,269.6 | 78.79 | 69.69 | 83.33 | 71.00 | 0.853 | greedy-32 31+1/32 |
| LFM3-Omni-2B | `bfp8` | 180 | 7,804.0 | 77.92 | 77.29 | 82.08 | 51.20 | 0.623 | greedy-32 31+1/32 |
| InternVL3.5-8B | `text-bfp4-packed` | 180 | 4,176.8 | 77.74 | 67.74 | 83.25 | 83.00 | 0.997 | greedy-32 32/32 |
| Qwen3-8B-Base | `bfp4-packed` | 180 | 3,960.5 | 75.26 | 64.97 | 81.09 | 83.90 | 1.034 | greedy-32 32/32 |
| Qwen4-35B-A3B | `bfp4` | 180 | 1,453.0 | 74.38 | - | 73.88 | 55.84 | 0.756 | eager==traced 32/32 (d1536: 72.79) |
| Ornith-1.5-35B-A3B | `text-bfp4-packed` | 180 | 1,926.8 | 73.79 | 71.62 | 80.12 | 63.70 | 0.796 | eager==traced 32/32 |
| gemma-4-E2B-it | `bfp8-packed` | 180 | 4,527.3 | 73.05 | 71.25 | 92.22 | 55.00 | 0.597 | greedy-32 32/32 |
| Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | 2,276.1 | 72.07 | 69.33 | 82.47 | 82.00 | 0.995 | greedy-32 31+1/32 |
| gemma-4-E2B | `bfp8-packed` | 125 | 4,289.1 | 71.71 | 70.10 | 71.52 | 55.10 | 0.770 | eager==traced 32/32 |
| Qwen3.5-4B-Base | `bfp4-packed` | 180 | 1,666.3 | 70.47 | 87.13 | 95.10 | 72.50 | 0.764 | greedy-32 32/32 |
| flung-8b | `bfp4-packed` | 180 | 135.5 | 70.14 | 130.20 | 154.94 | 57.70 | 0.373 | flung-block 128/128 |
| flung-8b | `bfp4` | 180 | 138.3 | 69.28 | 118.26 | 147.59 | 71.70 | 0.490 | flung-block 128/128 |
| Qwen3.5-4B-Base | `bfp8-packed` | 180 | 3,022.3 | 69.03 | 67.80 | 69.34 | 73.20 | 1.056 | greedy-32 31+1/32 |
| Qwen3-8B | `bfp4-packed` | 180 | 3,863.7 | 68.86 | 60.61 | 72.91 | 80.80 | 1.109 | greedy-32 32/32 |
| Surogate3.7-35B-A3B | `bfp4-packed` | 180 | 1,931.6 | 67.18 | 66.80 | 79.82 | 60.60 | 0.759 | eager==traced (silicon) |
| Nanbeige4.3-3B | `bfp4-packed` | 180 | 3,297.3 | 67.05 | 56.71 | 70.47 | 78.10 | 1.108 | greedy-32 32/32 |
| Qwen3-VL-8B-Instruct | `bfp4-packed` | 180 | 3,904.4 | 62.69 | 56.01 | 65.91 | 82.70 | 1.254 | greedy-32 31+1/32 |
| Qwen3.5-4B | `bfp8-packed` | 180 | 2,408.8 | 62.07 | 62.98 | 73.94 | 68.90 | 0.933 | greedy-32 32/32 |
| medgemma-2-E4B-it | `bfp4` | 180 | 2,473.7 | 61.79 | 60.26 | 75.85 | 65.30 | 0.861 | greedy-32 32/32 |
| medgemma-2-E4B-it | `bfp4-packed` | 180 | 2,884.2 | 60.98 | 59.75 | 75.34 | 61.90 | 0.822 | greedy-32 32/32 |
| Llama-3.1-8B-Instruct | `bfp4-packed` | 180 | 3,688.6 | 60.67 | 57.86 | 68.83 | 91.20 | 1.325 | greedy-32 31+1/32 |
| Qwen3.5-9B | `bfp4-packed` | 180 | 3,038.5 | 60.48 | 58.23 | 61.19 | 74.30 | 1.214 | greedy-32 32/32 |
| clef-flash | `bfp4-packed` | 180 | 3,032.3 | 60.01 | 59.52 | 64.13 | 69.90 | 1.090 | greedy-32 32/32 |
| Sico-GUI-9B | `bfp4_obs_v2-packed` | 180 | 2,880.8 | 59.07 | 59.29 | 55.67 | 71.80 | 1.291 | greedy-32 31+1/32 |
| gemma-4-E4B | `bfp4-packed` | 180 | 2,028.3 | 58.83 | 63.24 | 77.06 | 67.00 | 0.870 | greedy-32 32/32 |
| Ornith-1.5-9B | `bfp4-packed` | 180 | 2,999.1 | 58.05 | 55.41 | 62.42 | 77.70 | 1.246 | greedy-32 30+2/32 |
| Qwen2.5-7B | `bfp4-packed` | 180 | 4,296.3 | 57.82 | 53.67 | 58.27 | 70.30 | 1.206 | greedy-32 32/32 |
| Llama-3.1-8B | `bfp4-packed` | 180 | 2,767.9 | 57.48 | 57.13 | 72.53 | 79.80 | 1.101 | greedy-32 32/32 |
| Qwen2.5-7B-Instruct | `bfp4-packed` | 180 | 4,278.0 | 57.32 | 54.28 | 57.98 | 75.60 | 1.305 | greedy-32 31+1/32 |
| gemma-4-E4B-it | `bfp4-packed` | 180 | 1,605.4 | 57.03 | 59.19 | 72.56 | 65.80 | 0.907 | greedy-32 32/32 |
| Llama-3.1-8B | `bfp4-packed` | 125 | 1,545.5 | 56.96 | 52.74 | 58.02 | 74.22 | 1.279 | eager==traced 32/32 |
| Qwen3.5-9B-Base | `bfp4-packed` | 180 | 2,772.2 | 56.03 | 56.25 | 63.78 | 70.60 | 1.108 | greedy-32 32/32 |
| clairic-flash | `bfp4-packed` | 180 | 2,929.3 | 55.49 | 54.59 | 56.56 | 76.90 | 1.359 | greedy-32 32/32 |
| gemma-4-E4B | `bfp8-packed` | 180 | 3,174.2 | 54.84 | 54.40 | 59.08 | 64.40 | 1.091 | greedy-32 32/32 |
| gemma-4-E4B-it | `bfp8-packed` | 180 | 3,088.8 | 54.67 | 54.12 | 61.17 | 61.60 | 1.006 | greedy-32 32/32 |
| medgemma-2-E4B-it | `bfp8` | 180 | 2,822.1 | 54.57 | 53.91 | 62.92 | 60.40 | 0.960 | greedy-32 32/32 |
| Nanbeige4.3-3B | `bfp8-packed` | 180 | 2,812.6 | 54.18 | 47.47 | 55.77 | 76.90 | 1.380 | greedy-32 31+1/32 |
| Llama-3.1-8B | `bfp8-packed` | 180 | 3,594.5 | 54.05 | 46.19 | 54.03 | 84.40 | 1.564 | greedy-32 32/32 |
| gemma-4-E4B-it-qat | `bfp8-packed` | 180 | 3,074.9 | 53.77 | 52.63 | 60.84 | 66.20 | 1.088 | greedy-32 32/32 |
| gemma-4-E4B-it-qat-q4_0-unquantized | `bfp8-packed` | 180 | 3,074.9 | 53.77 | 52.63 | 60.84 | 66.20 | 1.088 | greedy-32 32/32 |
| Qwen3-8B | `bfp8-packed` | 180 | 3,593.8 | 53.64 | 48.27 | 54.51 | 81.90 | 1.503 | greedy-32 32/32 |
| Mistral-7B-v0.3 | `bfp8-packed` | 180 | 3,721.3 | 53.23 | 49.45 | 57.57 | 78.70 | 1.367 | greedy-32 32/32 |
| gemma-4-E4B-it | `bfp4-packed` | 125 | 2,891.5 | 52.87 | 51.73 | 53.04 | 56.39 | 1.071 | eager==traced 32/32 |
| medgemma-2-E4B-it | `bfp4` | 125 | 2,233.7 | 52.28 | 51.45 | 52.98 | 57.50 | 1.085 | eager==traced 32/32 |
| gemma-4-26B-A4B-it-qat | `bfp4-mlp-packed` | 125 | 2,274.5 | 51.85 | 50.15 | 53.24 | 48.00 | 0.902 | eager==traced 32/32 |
| Sico-GUI-9B | `bfp4_obs_v2` | 125 | 2,403.5 | 51.79 | 50.58 | 51.98 | 68.24 | 1.313 | eager==traced 32/32 |
| Cosmos3-Nano | `text-bfp8-packed` | 180 | 3,492.8 | 51.16 | 44.94 | 53.98 | 80.10 | 1.483 | greedy-32 31+1/32 |
| medgemma-2-E4B-it | `bfp8-packed` | 180 | 3,128.9 | 50.86 | 49.62 | 62.26 | 69.00 | 1.108 | greedy-32 32/32 |
| Qwen3-8B-Base | `bfp8-packed` | 180 | 3,303.1 | 50.73 | 45.23 | 53.71 | 87.40 | 1.628 | greedy-32 32/32 |
| Sico-GUI-4B | `bfp8` | 180 | 2,969.2 | 49.71 | 48.81 | 51.47 | 60.20 | 1.169 | greedy-32 32/32 |
| Llama-3.1-8B-Instruct | `bfp8-packed` | 180 | 3,152.7 | 49.35 | 49.31 | 56.59 | 88.70 | 1.568 | greedy-32 32/32 |
| gemma-4-12B | `bfp4-packed` | 180 | 2,475.9 | 46.30 | 42.04 | 48.56 | 81.90 | 1.687 | greedy-32 32/32 |
| gemma-4-12B-it | `bfp4-packed` | 180 | 2,188.7 | 45.53 | 44.23 | 46.67 | 74.06 | 1.587 | eager==traced 32/32 |
| clairic-flash | `bfp8-packed` | 180 | 2,786.3 | 45.31 | 44.41 | 45.61 | 74.60 | 1.637 | greedy-32 32/32 |
| Qwen2.5-7B-Instruct | `bfp8-packed` | 180 | 3,901.0 | 44.58 | 41.66 | 44.11 | 68.00 | 1.542 | greedy-32 32/32 |
| Mistral-7B-Instruct-v0.3 | `bfp8-packed` | 180 | 2,160.4 | 43.47 | 38.73 | 53.81 | 86.30 | 1.605 | greedy-32 32/32 |
| Qwen2.5-7B | `bfp8-packed` | 180 | 3,811.7 | 43.33 | 41.24 | 44.02 | 74.20 | 1.686 | greedy-32 32/32 |
| medgemma-2-E4B-it | `bfp8` | 125 | 2,944.5 | 42.39 | 42.04 | 42.91 | 60.83 | 1.418 | eager==traced 32/32 |
| Qwen3.5-9B | `bfp8-packed` | 180 | 2,711.9 | 41.37 | 41.63 | 45.94 | 74.70 | 1.625 | greedy-32 32/32 |
| Phi-4-reasoning-plus | `bfp4-packed` | 180 | 2,360.4 | 41.10 | 38.03 | 43.80 | 85.50 | 1.951 | greedy-32 32/32 |
| Qwen3.5-9B-Base | `bfp8-packed` | 180 | 1,602.3 | 40.95 | 42.34 | 45.62 | 74.00 | 1.622 | greedy-32 32/32 |
| phi-4 | `bfp4-packed` | 180 | 2,484.3 | 40.36 | 37.10 | 41.12 | 87.00 | 2.115 | greedy-32 31+1/32 |
| gemma-4-12B-it-qat | `bfp4-gateup-packed` | 180 | 2,172.9 | 38.85 | 36.67 | 39.93 | 81.60 | 2.045 | greedy-32 30+2/32 |
| Phi-4-reasoning | `bfp4-packed` | 180 | 1,587.1 | 38.85 | 35.96 | 41.60 | 91.20 | 2.194 | greedy-32 32/32 |
| gemma-4-12B-it-qat-q4_0-unquantized | `bfp4-gateup-packed` | 180 | 2,172.9 | 38.85 | 36.67 | 39.93 | 81.60 | 2.045 | greedy-32 30+2/32 |
| Qwen3.5-9B | `bfp4-packed` | 125 | - | 37.48 | 37.24 | 37.66 | 62.01 | 1.646 | eager==traced 32/32 |
| Hy-MT3-7B | `bfp4-packed` | 180 | 1,767.6 | 35.89 | 33.39 | 37.50 | 59.80 | 1.594 | greedy-32 32/32 |
| gemma-4-12B-it-qat | `bfp8-packed` | 180 | 2,016.1 | 32.48 | 30.99 | 33.08 | 82.50 | 2.493 | greedy-32 32/32 |
| gemma-4-12B-it-qat-q4_0-unquantized | `bfp8-packed` | 180 | 2,016.1 | 32.48 | 30.99 | 33.08 | 82.50 | 2.493 | greedy-32 32/32 |
| gemma-4-12B-it | `bfp8-packed` | 180 | 2,158.8 | 31.86 | 29.73 | 33.23 | 76.40 | 2.299 | greedy-32 32/32 |
| gemma-4-12B | `bfp8-packed` | 180 | 1,764.6 | 31.26 | 30.39 | 32.80 | 82.10 | 2.504 | greedy-32 32/32 |
| phi-4 | `bfp4-packed` | 125 | 2,503.1 | 30.55 | 28.61 | 31.27 | 67.40 | 2.155 | eager==traced 32/32 |
| phi-4 | `bfp8-packed` | 180 | 1,917.0 | 30.12 | 27.82 | 29.52 | 88.80 | 3.007 | greedy-32 32/32 |
| Sico-GUI-9B | `bfp8-packed` | 180 | 2,175.2 | 28.51 | 27.80 | 28.89 | 67.30 | 2.328 | greedy-32 32/32 |
| Qwen2.5-14B-Instruct | `bfp4-packed` | 180 | 2,176.3 | 28.08 | 25.81 | 27.89 | 78.30 | 2.809 | greedy-32 32/32 |
| Hy-MT3-7B | `bfp8-packed` | 180 | 1,622.6 | 28.07 | 25.88 | 28.47 | 53.20 | 1.868 | greedy-32 32/32 |
| gemma-4-12B-it-qat | `bfp4-gateup-packed` | 125 | 2,154.0 | 27.63 | 27.08 | 28.10 | 65.47 | 2.346 | eager==traced 32/32 |
| Qwen2.5-14B | `bfp4-packed` | 180 | 2,151.1 | 27.59 | 26.11 | 28.23 | 75.40 | 2.669 | greedy-32 32/32 |
| Sico-GUI-9B | `bfp4-packed` | 180 | 1,266.8 | 27.24 | 26.97 | 31.04 | 61.30 | 1.975 | greedy-32 31+1/32 |
| Sico-GUI-9B | `bfp4` | 125 | 2,251.8 | 26.72 | 26.49 | 26.95 | 60.25 | 2.236 | eager==traced 32/32 |
| Qwen2.5-14B | `bfp8-packed` | 180 | 2,144.0 | 24.17 | 22.57 | 24.22 | 70.50 | 2.913 | greedy-32 32/32 |
| Sico-GUI-9B | `bfp8` | 125 | 1,376.9 | 23.67 | 23.45 | 23.59 | 61.05 | 2.588 | eager==traced 32/32 |
| gemma-4-12B-it | `bfp8-packed` | 125 | 841.7 | 23.40 | 22.98 | 23.92 | 61.86 | 2.586 | eager==traced 32/32 |
| Qwen3-32B | `bfp4-packed` | 180 | 1,085.9 | 22.92 | 21.14 | 23.30 | 90.40 | 3.879 | greedy-32 31+1/32 |
| Nanbeige4.3-33B | `bfp4-packed` | 180 | 711.8 | 22.62 | 21.18 | 22.92 | 91.10 | 3.976 | greedy-32 30+2/32 |
| Qwen2.5-14B-Instruct | `bfp8-packed` | 180 | 1,881.5 | 22.55 | 21.73 | 23.46 | 70.30 | 2.996 | greedy-32 32/32 |
| AREX-2 | `bfp4-packed` | 180 | 1,008.1 | 21.45 | 20.99 | 22.08 | 77.90 | 3.529 | greedy-32 32/32 |
| Qwen3.5-27B | `bfp4-packed` | 180 | 1,010.0 | 21.28 | 20.72 | 21.90 | 82.90 | 3.784 | greedy-32 32/32 |
| Qwen3.8-27B | `bfp4-packed` | 180 | 1,007.7 | 21.26 | 18.08 | 21.93 | 77.80 | 3.550 | greedy-32 32/32 |
| ETA0-27B | `bfp4-packed` | 180 | 1,007.0 | 21.13 | 20.68 | 21.66 | 77.80 | 3.593 | greedy-32 32/32 |
| Qwen3.6-27B | `bfp4-packed` | 180 | 1,005.9 | 21.10 | 20.71 | 21.91 | 78.00 | 3.561 | greedy-32 31+1/32 |
| Arete-27B | `bfp4-packed` | 180 | 1,019.0 | 21.09 | 20.58 | 21.91 | 84.90 | 3.877 | greedy-32 32/32 |
| clef | `bfp4-packed` | 180 | 972.4 | 18.39 | 18.03 | 18.86 | 77.60 | 4.116 | greedy-32 32/32 |
| gemma-4-31B-it | `bfp4-mlp-packed` | 180 | 872.9 | 18.12 | 16.80 | 17.92 | 81.40 | 4.541 | greedy-32 32/32 |
| DaisyRose-27B | `bfp4-packed` | 180 | 973.3 | 18.08 | 17.47 | 18.88 | 83.70 | 4.431 | greedy-32 32/32 |
| clairic | `bfp4-packed` | 180 | 967.2 | 17.91 | 17.64 | 18.75 | 77.50 | 4.132 | greedy-32 32/32 |
| Sophon-Realtime-32B-Flash | `bfp4d-packed` | 180 | 950.7 | 17.31 | 16.28 | 17.47 | 88.90 | 5.086 | greedy-32 32/32 |
| gemma-4-31B | `bfp4-packed` | 180 | 696.5 | 17.27 | 16.22 | 18.23 | 83.60 | 4.585 | greedy-32 32/32 |
| gemma-4-31B | `bfp4` | 125 | 882.7 | 14.26 | 13.83 | 14.55 | 75.64 | 5.199 | greedy-32 32/32 |
| GLM-4.6V-Flash | `bfp4-mix-packed` (eager) | 180 | 3,933.7 | 11.57 | 11.58 | 12.79 | 50.00 | 3.931 | greedy-32 32/32 |
| GLM-4.7-Flash | `bfp4-packed` (traced) | 180 | 350.8 | 44.23 | 38.67 | - | - | - | eager==traced 32/32 |
| GLM-4.7-Flash | `bfp4-packed` (eager) | 180 | 352.7 | 8.53 | 7.22 | 10.12 | 39.30 | 3.885 | layer 0/23/46 PCC 0.999957 |
| GigaChat4-37B-A4B | `bfp4-experts-gptq` (eager) | 180 | 101.5 | 3.78 | 2.86 | 4.81 | 37.40 | 7.881 | eager |

## Single chip with TT-NN's own ops (125 W)

Reference runs without our kernels: `tensix-runner` before v0.2.0 with TT-NN's own ops, one Blackhole p300c chip at the stock 125 W TDP limit, exact mode, batch 1, plain decode, MTP off, 2026-12-11 to 2026-12-15. The `--kernels` runs above use a 180 W limit unless noted, so part of the difference comes from the power limit. `Chip energy (J/token)` is chip power divided by the speed of the separate `tg512` power run. The CSV has more models (`exact-baseline`).

| Model | Variant | Chips | Mode | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Power-run tg512 (tok/s) | Chip power (W) | Chip energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen3-0.6B | `bfp4` | 1 | traced | 24,109 | 113.9 | 96.2 | 106.10 | 45.1 | 0.42 | 31/32 | not measured | 2026-12-11 |
| Qwen3-0.6B | `bfp4-packed` | 1 | traced | 23,761 | 115.6 | 99.8 | 119.39 | 47.2 | 0.40 | 31/32 | not measured | 2026-12-12 |
| Qwen3-1.7B | `bfp4` | 1 | traced | 14,501 | 71.1 | 65.1 | 72.07 | 55.4 | 0.77 | 30+2/32 | not measured | 2026-12-12 |
| Qwen3-1.7B | `bfp8` | 1 | traced | 14,936 | 71.5 | 65.5 | 72.43 | 55.8 | 0.77 | 32/32 | not measured | 2026-12-12 |
| Qwen3-14B | `bfp4` | 1 | traced | 2,835 | 19.5 | 18.2 | 19.18 | 54.2 | 2.83 | 30+2/32 | not measured | 2026-12-12 |
| Qwen3-32B | `bfp4` | 1 | traced | 1,219 | 9.2 | 8.7 | 9.12 | 55.2 | 6.05 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B | `bfp4` | 1 | traced | 7,206 | 39.8 | 36.8 | 39.19 | 58.5 | 1.49 | 32/32 | trails (0.0711 vs 0.06581, 89.30 vs 89.61%) | 2026-12-11 |
| Qwen3-4B | `bfp4-mlp` | 1 | traced | 7,263 | 40.4 | 37.2 | 39.43 | 58.6 | 1.49 | 32/32 | at least as good | 2026-12-11 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | traced | 7,197 | 44.9 | 40.9 | 43.72 | 64.3 | 1.47 | 32/32 | at least as good | 2026-12-12 |
| Qwen3-4B | `bfp4-packed` | 1 | traced | 7,202 | 39.6 | 36.3 | 39.55 | 58.4 | 1.48 | 32/32 | trails (0.0711 vs 0.06581, 89.30 vs 89.61%) | 2026-12-12 |
| Qwen3-4B | `bfp8` | 1 | traced | 7,195 | 39.0 | 35.9 | 38.28 | 62.3 | 1.63 | 32/32 | at least as good | 2026-12-11 |
| Qwen3-4B | `bfp8-packed` | 1 | traced | 7,216 | 39.2 | 36.1 | 38.71 | 61.7 | 1.59 | 32/32 | at least as good | 2026-12-12 |
| Qwen3-4B-Base | `bfp4` | 1 | traced | 7,299 | 40.2 | 37.0 | 39.78 | 58.1 | 1.46 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B-Base | `bfp8` | 1 | traced | 7,197 | 39.1 | 36.1 | 38.65 | 60.1 | 1.55 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-Instruct-2507 | `bfp4` | 1 | traced | 7,330 | 40.1 | 36.9 | 39.78 | 56.7 | 1.43 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B-Instruct-2507 | `bfp8` | 1 | traced | 7,209 | 39.2 | 35.3 | 38.48 | 60.6 | 1.57 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-SafeRL | `bfp4` | 1 | traced | 7,285 | 40.1 | 37.0 | 39.75 | 54.3 | 1.37 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B-SafeRL | `bfp8` | 1 | traced | 7,201 | 39.1 | 36.1 | 38.75 | 61.9 | 1.60 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-Thinking-2507 | `bfp4` | 1 | traced | 7,288 | 40.2 | 37.1 | 39.74 | 54.2 | 1.36 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-Thinking-2507 | `bfp8` | 1 | traced | 7,190 | 38.3 | 35.6 | 37.12 | 56.9 | 1.53 | 32/32 | not measured | 2026-12-12 |
| Qwen3-8B | `bfp4` | 1 | traced | 4,727 | 30.9 | 28.7 | 30.30 | 59.5 | 1.96 | 32/32 | not measured | 2026-12-12 |
| Qwen3-8B | `bfp8` | 1 | traced | 4,559 | 27.5 | 26.0 | 27.63 | 63.4 | 2.29 | 31/32 | not measured | 2026-12-12 |
| Qwen3-8B-Base | `bfp4` | 1 | traced | 4,724 | 30.3 | 28.3 | 30.47 | 61.1 | 2.00 | 29+2/32 | not measured | 2026-12-12 |
| Qwen3-8B-Base | `bfp8` | 1 | traced | 4,553 | 27.6 | 26.5 | 27.95 | 67.3 | 2.41 | 31+1/32 | not measured | 2026-12-12 |
| gemma-4-E2B-it | `bfp4-mlp-packed` | 1 | traced | 7,725 | 43.7 | 42.5 | 43.18 | 45.9 | 1.063 | 32/32 | see model card | 2026-12-15 |

## Experimental four-chip runs (95B to 422B parameters)

Experimental runs on 4 x Blackhole p300c (`TP4+EP4` or `TP4` over `1x4 FABRIC_1D_RING`, stock 125 W per-chip TDP limit unless the row says 180 W, batch 1, traced plain decode, all layers resident on device). The 2026-12-13 runs record layer and logits PCC against PyTorch FP32 references; the 2026-12-14/15 runs and `Devstral-2-123B-Instruct-2512` (2026-12-22) record 32/32 eager-to-traced parity and 8/8 multi-domain prompt checks; `hydra-1-flash` (2026-12-17) records full 45-layer FP32 parity and 10/10 live OpenAI server prompt checks; `NemoChonk-Nano-95B` and `NemoChonk-Flash-422B` record 3-text BAR KL (3,060 tokens vs native MXFP4) and 10/10 live OpenAI server prompt checks, both in separate runs. The three fast-mode rows use the default settings of their `tt-strata` runners; speeds are means of two runs (NemoChonk-Flash: one run), power is from `tg128 d0`, and for `tg128 d4096` only Devstral-2 prefills all 4,096 tokens. Format abbreviations (`BFP4_R`, `INT4-b32 PLE`, `MCKP_2.60`) are defined in [methodology.md](methodology.md#glossary).

| Model | Format | DRAM / chip (GiB) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Chip power (W) | Chip energy (J/token) | Parity | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Ling-3.2-air (100B+, 42L) | `EP4 BFP4_R + BFP8 KDA/FlashMLA` | 17.50 | 578.46 | 86.45 | 84.52 | 189.6 | 2.19 | L41 PCC 0.990802; logits PCC 0.979565 (top-1 match, 5/5 overlap) | 2026-12-13 |
| Qwen3.8-Flash-Next (185B, 48L) | `EP4 BFP4_R + INT4-b32 PLE + BFP8 GDN/Attn` | 25.39 | 444.76 | 61.34 | 60.07 | 196.4 | 3.20 | L47 PCC 0.999005; logits PCC 0.993489 (top-1 match, 5/5 exact) | 2026-12-13 |
| Qwen3.5-122B-A10B (122B, 48L) | `EP4 BFP4_R (36 GDN + 12 FullAttn)` | 17.12 | 457.86 | 34.89 | 34.66 | 172.7 | 4.95 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| Solar-Open-100B (100B, 48L) | `EP4 BFP4_R` | 14.68 | 419.29 | 32.35 | 31.12 | 177.0 | 5.47 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| GLM-4.5-Air (106B, 46L) | `EP4 BFP4_R` | 15.29 | 464.80 | 31.84 | 30.36 | 174.8 | 5.49 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| GLM-5.3-Flash (320B, 45L) | `EP4 MCKP_2.60 + BFP8 KDA/FlashMLA` | 28.19 | 220.23 | 27.18 | 26.64 | 196.4 | 7.22 | L44 PCC 0.992492; logits PCC 0.994958 (top-1 match, 5/5 overlap) | 2026-12-13 |
| NemoChonk-Nano-95B-A7B-Preview (95B, 40B/72L) | `EP4 lossless BFP8 + BF16 trunk/LM head`, fast mode | 24.96 | 552.17 | 33.33 | 28.06 | 168.7 | 5.06 | 3-text KL 0.006132 vs MXFP4 (96.44% top-1, 100.00% top-5, PCC 0.9958; scored 2026-12-22 on device); 10/10 prompt checks | 2026-12-22 |
| hydra-1-flash (321B, 45L) | `EP4 MCKP_2.87 (s3_frac=0.62) + HiFi3/HiFi4 KDA/FlashMLA` | 30.25 | 216.26 | 25.65 | 25.51 | 199.6 | 7.78 | L44 PCC 0.994804; logits PCC 0.996162 (top-1 match, 4/5 overlap); 10/10 prompt checks | 2026-12-17 |
| Step-3.7-Flash (196B, 45L) | `EP4 MCKP 3.25` | 20.00 | 280.87 | 18.72 | 18.71 | 171.6 | 9.16 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| NemoChonk-Flash-422B-A24B-Preview (422B, 52B/92L) | `Strata S2_K, every expert split over the chips + gdp_bfp8 trunk`, fast mode, 180 W per chip | 31.35 | 221.20 | 18.00 | 15.62 | 184.2 | 10.24 | 3-text KL 0.564641 vs MXFP4 (72.94% top-1, 93.53% top-5, PCC 0.8301); 10/10 prompt checks | 2026-12-26 |
| Solar-Open2-250B (250B, 48L) | `EP4 MCKP 3.10 (36 KDA + 12 NoPE GQA)` | 24.50 | 221.35 | 17.00 | 16.94 | 173.0 | 10.17 | eager==traced 32/32; 8/8 prompt checks | 2026-12-15 |
| NVIDIA-Nemotron-3-Super-120B-A12B (120B, 88L) | `EP4 BFP4_R (40 Mamba-2 + 40 LatentMoE + 8 GQA)` | 17.70 | 328.51 | 14.65 | 14.57 | 175.4 | 11.98 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B (120B, 88L) | `EP4 BFP4_R (40 Mamba-2 + 40 LatentMoE + 8 GQA, text path)` | 17.70 | 325.02 | 14.62 | 14.58 | 170.1 | 11.63 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| Qwen3-235B-A22B-Instruct-2507 (235B, 94L) | `EP4 MCKP 3.25` | 24.11 | 140.80 | 10.96 | 10.65 | 168.4 | 15.36 | eager==traced 32/32; 8/8 prompt checks | 2026-12-14 |
| Devstral-2-123B-Instruct-2512 (123B, 88L) | `TP4 BFP4 (dense)`, fast mode | 17.61 | 671.33 | 13.34 | 12.81 | 252.1 | 18.90 | eager==traced 32/32; 8/8 prompt checks | 2026-12-22 |

## Four-chip Strata runs

| Model | Variant | Chips | TDP / chip (W) | Runner | Conditions | DRAM / chip (GiB) | TTFT (s) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Chip power (W) | Chip power d4096 (W) | Chip energy (J/token) | Checks | Date |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [Ling-3.2-flash](https://huggingface.co/Xylolabs/Ling-3.2-flash-Strata-tt-model/blob/58464ffca9e21809dd38cac9f32846f374c93516/README.md#L61) | Strata | 4 | 180 | `tt-strata v0.1.4` | TT-QuietBox 2, traced TP4+EP4, 1 user, 512 English prose tokens in, 128 out, Ryzen 9 9950X at 4.3 GHz (boost off) | 31.57 | 17.3 | 29.5 | 10.40 | 10.36 | 153.7 | 159.9 | 14.79 | - | - |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Strata-tt-model/blob/b4184f3f9b51ed24e6129fb8883979fb6079db04/README.md#L60) | Strata | 4 | 180 | `tt-strata v0.1.4` | TT-QuietBox 2, traced TP4+EP4, 1 user, 512 English prose tokens in, 128 out, MTP off, Engram on host, Ryzen 9 9950X at 4.3 GHz (boost off) | 31.41 | 12.5 | 41.0 | 7.27 | - | 149.1 | - | 20.50 | [10/10 answer checks](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Strata/blob/5c355bf080bb94211db84c26342eba8ec445a659/README.md#L63) | - |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Strata-tt-model/blob/e0ddd0da58aea8d8e137c54b6ec43662db6a02ff/README.md#L59) | Strata | 4 | 180 | `tt-strata v0.1.4` | TT-QuietBox 2, traced TP4+EP4, 1 user, 512 English prose tokens in, 128 out, Ryzen 9 9950X at 4.3 GHz (boost off) | 6.12 | 2.53 | 202.4 | 16.30 | - | 190.5 | - | 11.69 | - | - |
| [INTELLECT-4](https://huggingface.co/Xylolabs/INTELLECT-4-Strata-tt-model/blob/7c17eaa9b0fab74fb7127823768d2820d154bfab/README.md#L63) | Strata | 4 | 180 | `tt-strata v0.1.4` | TT-QuietBox 2, traced TP4+EP4, 1 user, 512 English prose tokens in, 128 out, Ryzen 9 9950X at 4.3 GHz (boost off) | 27.30 | 1.88 | 271.6 | 10.22 | - | 157.6 | - | 15.42 | [18/18 answer checks](https://huggingface.co/Xylolabs/INTELLECT-4-Strata-tt-model/blob/7c17eaa9b0fab74fb7127823768d2820d154bfab/BENCHMARKS.md) (v0.1.5) | 2026-12-27 |

## Several users at once

[Runner results](https://github.com/XylolabsInc/tensix-runner/blob/v0.3.0/README.md#several-users-at-once).

| Model | Variant | Chips | TDP / chip (W) | Runner | Users | Context per user (tokens) | Decode per user (tokens) | Power meter | Conditions | All users (tok/s) | Each user (tok/s) | Energy (J/token) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 8 | 512 | 393-510 | on | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off) | 438 | 55 | 0.128 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 16 | 512 | 393-510 | on | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off) | 671 | 42 | 0.081 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 32 | 512 | 393-510 | on | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off) | 1045 | 33 | 0.055 |

### Fused attention head preparation and joining

| Model | Variant | Chips | TDP / chip (W) | Runner | Users | Prompt per user (tokens) | Decode per user (tokens) | Power meter | Conditions | Separate ops (tok/s) | Fused kernels (tok/s) | Change (%) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 2 | 512 | 128 | off | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off), `TENSIX_BATCH_QKV_PREP=0` for separate ops | 109.0 | 119.0 | +9.2 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 4 | 512 | 128 | off | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off), `TENSIX_BATCH_QKV_PREP=0` for separate ops | 213.9 | 233.9 | +9.3 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 8 | 512 | 128 | off | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off), `TENSIX_BATCH_QKV_PREP=0` for separate ops | 396.6 | 431.2 | +8.7 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 16 | 512 | 128 | off | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off), `TENSIX_BATCH_QKV_PREP=0` for separate ops | 683.0 | 730.0 | +6.9 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | 180 | `tensix-runner v0.3.0` | 32 | 512 | 128 | off | TT-QuietBox 2, tensix-kernels, traced, MTP off, Ryzen 9 9950X (boost off), `TENSIX_BATCH_QKV_PREP=0` for separate ops | 1052.5 | 1106.7 | +5.2 |

## Speech recognition (ASR)

Single Blackhole p300c chip. LibriSpeech runs evaluate 40 `test-clean` clips (362.0 s total English audio). Whisper `traced --kernels (40-clip)` rows time the 40 clips; plain `traced --kernels` rows time a warm decode of 30 s windows with 4 Hz chip power. Parakeet TDT and Granite Speech rows report pass-2 steady-state cached execution (pass 1 warms variable-length program cache) with `hwmon` chip power.

| Model | Variant | Mode | RTF | WER (%) | Load (s) | Chip power (W) | Date | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| parakeet-tdt-0.6b-v3 | `fp32-rne9` | 1-chip steady state | 0.0093 | 2.00 | 6.55 | 41.8 | 2026-12-20 | 40 LibriSpeech test-clean clips (362.0 s); pass 2 warm cached (pass 1 with cold compile 1.1089) |
| Cohere-Transcribe-2.0-Nano | `components-bfp8` | 1-chip steady state | 0.0174 | 1.16 | 0.26 | 38.9 | 2026-12-17 | 40 LibriSpeech test-clean clips (362.0 s); 6.31 s warm wall (57.36x RT, 0.678 J/audio-s) |
| Cohere-Transcribe-2.0 | `components-bfp8` | 1-chip steady state | 0.0304 | 1.69 | 0.78 | 38.6 | 2026-12-17 | 40 LibriSpeech test-clean clips (362.0 s); 11.00 s warm wall (32.89x RT, 1.172 J/audio-s) |
| granite-speech-4.1-2b | `bfp8` | 1-chip steady state | 0.0641 | 1.69 | 17.64 | 47.4 | 2026-12-20 | 40 LibriSpeech test-clean clips (362.0 s); pass 2 warm cached (pass 1 with cold compile 1.2796) |
| whisper-tiny | `bfp8-packed` | traced --kernels (40-clip) | 0.0136 | 5.50 | 14.97 | 38.0 | 2026-12-16 | 40 LibriSpeech test-clean clips (362.0 s); 4.93 s wall; token IDs match eager |
| whisper-base | `bfp8-packed` | traced --kernels (40-clip) | 0.0182 | 3.70 | 197.11 | 38.3 | 2026-12-16 | 40 LibriSpeech test-clean clips (362.0 s); 6.58 s wall; token IDs match eager |
| whisper-large-v3-turbo | `bfp4-packed` | traced --kernels (40-clip) | 0.0257 | 1.38 | 5.92 | 63.0 | 2026-12-20 | 40 LibriSpeech test-clean clips (362.0 s); 9.29 s wall; warm 30 s window RTF of 0.0140 (0.420 s); token IDs match eager |
| whisper-large-v3-turbo | `bfp8-packed` | traced --kernels (40-clip) | 0.0265 | 1.38 | 5.82 | 59.9 | 2026-12-20 | 40 LibriSpeech test-clean clips (362.0 s); 9.58 s wall; warm 30 s window RTF of 0.0144 (0.433 s); token IDs match eager |
| whisper-small | `bfp8-packed` | traced --kernels (40-clip) | 0.0377 | 2.54 | 576.41 | 41.9 | 2026-12-16 | 40 LibriSpeech test-clean clips (362.0 s); 13.63 s wall; token IDs match eager |
| whisper-medium | `bfp8-packed` | traced --kernels (40-clip) | 0.0707 | 1.80 | 1250.4 | 44.0 | 2026-12-16 | 40 LibriSpeech test-clean clips (362.0 s); 25.59 s wall; token IDs match eager |
| whisper-large-v3 | `bfp4-packed` | traced --kernels (40-clip) | 0.0850 | 1.16 | 16.46 | 49.1 | 2026-12-20 | 40 LibriSpeech test-clean clips (362.0 s); 30.78 s wall; warm 30 s window RTF of 0.0649 (1.947 s); token IDs match eager |
| whisper-large-v3 | `bfp8-packed` | traced --kernels (40-clip) | 0.0869 | 1.16 | 16.34 | 45.0 | 2026-12-20 | 40 LibriSpeech test-clean clips (362.0 s); 31.44 s wall; warm 30 s window RTF of 0.0651 (1.953 s); token IDs match eager |
| whisper-large-v3-turbo | `bfp4-packed` | eager baseline | 0.0227 | 1.48 | 3.3 | 39.5 | 2026-12-19 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3-turbo | `bfp8-packed` | eager baseline | 0.0229 | 1.38 | 3.6 | 47.0 | 2026-12-19 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3 | `bfp4-packed` | eager baseline | 0.0751 | 1.16 | 6.6 | 44.7 | 2026-12-19 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3 | `bfp8-packed` | eager baseline | 0.0764 | 1.16 | 5.8 | 45.5 | 2026-12-19 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-tiny | `bfp8-packed` | traced --kernels | 0.0078 | - | - | 38.0 | 2026-12-16 | 0.234 s warm (96 tokens); token IDs match eager |
| whisper-base | `bfp8-packed` | traced --kernels | 0.0112 | - | - | 38.3 | 2026-12-16 | 0.336 s warm (89 tokens); token IDs match eager |
| whisper-large-v3-turbo | `bfp4-packed` | traced --kernels | 0.0200 | - | - | 41.7 | 2026-12-13 | 0.594 s warm (95 tokens); exact token IDs across 2 windows |
| whisper-large-v3-turbo | `bfp8-packed` | traced --kernels | 0.0209 | - | - | 43.7 | 2026-12-13 | 0.620 s warm (95 tokens); exact token IDs across 2 windows |
| whisper-small | `bfp8-packed` | traced --kernels | 0.0239 | - | - | 41.9 | 2026-12-16 | 0.716 s warm (93 tokens); token IDs match eager |
| whisper-medium | `bfp8-packed` | traced --kernels | 0.0468 | - | - | 44.0 | 2026-12-16 | 1.403 s warm (94 tokens); token IDs match eager |
| whisper-large-v3 | `bfp8-packed` | traced --kernels | 0.0723 | - | - | 42.8 | 2026-12-13 | 2.143 s warm (94 tokens); exact token IDs across 2 windows |
| whisper-large-v3 | `bfp4-packed` | traced --kernels | 0.0757 | - | - | 44.0 | 2026-12-13 | 2.243 s warm (94 tokens); exact token IDs across 2 windows |

## Text-to-speech (Qwen3-TTS)

Single Blackhole p300c chip. Eager baseline runs synthesize 4 English sentences; traced dual-stack (`talker` + `code-predictor`) `--kernels` runs use persistent trace buffers with bit-exact audio-code parity relative to eager mode and 4 Hz chip power.

### Eager baseline (4 English sentences)

| Model | Variant | Warm RTF | First audio (s) | Load (s) | Audio (s) | First-run RTF | Chip power (W) | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-TTS-12Hz-0.6B-Base | `bfp4` | 1.4915 | 6.47 | 0.39 | 17.36 | 8.3412 | 36.3 | 2026-12-19 |
| Qwen3-TTS-12Hz-0.6B-Base | `bfp8` | 1.4749 | 6.34 | 0.44 | 17.20 | 1.6995 | 41.4 | 2026-12-19 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | 1.4555 | 9.57 | 0.44 | 26.32 | 1.5532 | 42.5 | 2026-12-19 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp8` | 1.4877 | 9.84 | 0.44 | 26.48 | 5.3409 | 36.4 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-Base | `bfp4` | 1.4730 | 6.48 | 1.10 | 17.60 | 1.5964 | 36.9 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-Base | `bfp8` | 1.4751 | 6.31 | 1.22 | 17.12 | 1.5874 | 43.3 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp4` | 1.6598 | 8.59 | 1.27 | 20.72 | 6.2792 | 40.2 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp8` | 1.5193 | 8.08 | 1.56 | 21.28 | 1.5470 | 42.0 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `bfp4` | 1.4426 | 7.06 | 1.26 | 19.60 | 1.6071 | 42.7 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `bfp8` | 1.5697 | 7.71 | 1.57 | 19.68 | 8.0501 | 39.4 | 2026-12-19 |

### Eager tile-packed exports (4 English sentences)

| Model | Variant | Warm RTF | First audio (s) | Load (s) | Audio (s) | First-run RTF | Chip power (W) | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-TTS-12Hz-0.6B-Base | `bfp4-packed` | 1.6465 | 7.14 | 3.27 | 17.36 | 7.6858 | 38.2 | 2026-12-19 |
| Qwen3-TTS-12Hz-0.6B-Base | `bfp8-packed` | 1.6171 | 6.95 | 2.73 | 17.20 | 8.0889 | 36.4 | 2026-12-19 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4-packed` | 1.5170 | 9.97 | 3.30 | 26.32 | 5.2366 | 34.1 | 2026-12-19 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp8-packed` | 1.5383 | 10.17 | 3.06 | 26.48 | 1.6094 | 34.1 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-Base | `bfp4-packed` | 1.5419 | 6.78 | 10.06 | 17.60 | 4.6701 | 35.0 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-Base | `bfp8-packed` | 1.5432 | 6.60 | 11.10 | 17.12 | 6.3718 | 34.6 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp4-packed` | 1.5348 | 7.94 | 9.74 | 20.72 | 5.3755 | 39.5 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp8-packed` | 1.5066 | 8.01 | 8.29 | 21.28 | 4.0454 | 38.0 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `bfp4-packed` | 1.5057 | 7.37 | 8.95 | 19.60 | 6.4808 | 35.5 | 2026-12-19 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `bfp8-packed` | 1.6132 | 7.93 | 8.77 | 19.68 | 7.6989 | 34.0 | 2026-12-19 |

### Traced dual-stack with `--kernels`

| Model | Variant | Warm RTF | Warm wall (s) | Audio (s) | Chip power (W) | Parity | Date |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | 0.312 | 2.37 | 7.60 | 47.2 | bit-exact vs eager (1520/1520 codes) | 2026-12-13 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp8` | 0.325 | 2.47 | 7.60 | 43.4 | bit-exact vs eager (1520/1520 codes) | 2026-12-13 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp4` | 0.421 | 2.63 | 6.24 | 45.9 | bit-exact vs eager (1248/1248 codes) | 2026-12-13 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp8` | 0.499 | 3.39 | 6.80 | 41.1 | bit-exact vs eager (1360/1360 codes) | 2026-12-13 |

## Time-series forecasting (Chronos-3)

Single Blackhole p300c chip on AirPassengers (months 1 to 120 predicting months 121 to 144).

| Model | Variant | Median forecast (s) | MASE | Load (s) | Date | Conditions |
| --- | --- | ---: | ---: | ---: | --- | --- |
| chronos-3-tiny | `bfp4-packed` | 0.0093 | 1.2044 | 0.3 | 2026-12-12 | AirPassengers (120->24); mean 0.0100 s, batch-32 0.0313 s, MAE 34.41 |
| chronos-3-tiny | `bfp8-packed` | 0.0165 | 1.4960 | 0.2 | 2026-12-12 | AirPassengers (120->24); mean 0.0184 s, batch-32 0.0426 s, MAE 42.75 |
| chronos-3-mini | `bfp4-packed` | 0.0131 | 1.7580 | 0.7 | 2026-12-12 | AirPassengers (120->24); mean 0.0146 s, batch-32 0.0461 s, MAE 50.23 |
| chronos-3-mini | `bfp8-packed` | 0.0118 | 1.6969 | 0.6 | 2026-12-12 | AirPassengers (120->24); mean 0.0128 s, batch-32 0.0444 s, MAE 48.49 |
| chronos-3-small | `bfp4-packed` | 0.0161 | 0.8393 | 2.6 | 2026-12-12 | AirPassengers (120->24); mean 0.0170 s, batch-32 0.0845 s, MAE 23.98 |
| chronos-3-small | `bfp8-packed` | 0.0162 | 0.7642 | 2.5 | 2026-12-12 | AirPassengers (120->24); mean 0.0172 s, batch-32 0.0829 s, MAE 21.84 |
| chronos-3-base | `bfp4-packed` | 0.0287 | 1.1075 | 9.6 | 2026-12-12 | AirPassengers (120->24); mean 0.0294 s, batch-32 0.1761 s, MAE 31.65 |
| chronos-3-base | `bfp8-packed` | 0.0270 | 1.1883 | 10.6 | 2026-12-12 | AirPassengers (120->24); mean 0.0279 s, batch-32 0.1714 s, MAE 33.95 |
| chronos-3-large | `bfp4-packed` | 0.0378 | 0.8708 | 33.8 | 2026-12-12 | AirPassengers (120->24); mean 0.0389 s, batch-32 0.3960 s, MAE 24.88 |
| chronos-3-large | `bfp8-packed` | 0.0407 | 0.8877 | 31.6 | 2026-12-12 | AirPassengers (120->24); mean 0.0466 s, batch-32 0.3956 s, MAE 25.37 |

## Concurrent multi-chip isolation check

Single-chip `Qwen3-4B` (`bfp4-mlp`) measured isolated versus running concurrently with three active neighbor chips on the same chassis (2026-12-12). With busy neighbors, throughput changed by at most 1.02% in either direction, while chip decode power rose by 2.15% to 4.69%.

| Case | Active neighbors | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Chip power (W) | Chip energy (J/token) | Greedy-32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `alone` | none (isolated) | 7,302 | 40.20 | 37.14 | 51.2 | 1.284 | 32/32 |
| `neighbours` | 3 busy neighbor chips (50.2 W, 50.9 W, 64.4 W) | 7,316 | 40.61 | 37.29 | 52.3 | 1.313 | 32/32 |
| `repeat-0113` | chip 0: Qwen3.5-4B bfp8; chips 2 and 3: gemma-4-31B bfp8 | 7,277 | 40.45 | 37.03 | 53.6 | 1.347 | 32/32 |

## Image generation on Blackhole silicon

Measured on one Blackhole p300c chip through `tensix-runner image` (2026-12-12).

| Model | Format | Resolution | Result vs reference |
| --- | --- | --- | --- |
| Z-Image-Turbo | `bfp8` | 256 x 256 (9 steps, seed 42) | RGB PSNR 23.80 dB vs BF16 (2-step CPU reference: latent PCC 0.9997, RGB PSNR 43.4 dB) |
| Z-Image-Turbo | `bfp8` | 1024 x 1024 (9 steps, seed 42) | All 136 VAE stages PCC >= 0.9999 with 8-row strips; full-pipeline PSNR 24.84 dB vs BF16 (host BFP8: 28.2 dB) |
| Ming-Image-0.2-Design | `bfp8` | 256 x 256 | RGBA PSNR 36.6 dB vs CPU reference |

## Robotics policy inference on Blackhole p300c (GR00T VLA)

Measured live on one Tenstorrent Blackhole p300c chip (TT-QuietBox 2, `ttnn 0.83.0`, `tensix-runner` before v0.2.0, 2026-12-21, median of 5 warm runs, 4 Hz TT-KMD `hwmon` chip power).

| Model | Format | Mode | Action chunk | Median latency (ms) | Throughput (Hz) | Load (s) | Chip power (W) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| GR00T-N1.7-3B | `bfp8` | traced (128 MiB trace) | `1x40x132` | 150.96 | 6.62 | 5.77 | 33.0 |
| GR00T-N1.7-3B | `bfp4` | traced (128 MiB trace) | `1x40x132` | 150.70 | 6.64 | 4.06 | 34.0 |
| GR00T-N1.6-3B | `bfp8` | eager | `1x50x128` | 171.87 | 5.82 | 4.40 | 37.0 |
| GR00T-N1.6-3B | `bfp4` | eager | `1x50x128` | 208.98 | 4.79 | 4.12 | 36.0 |
| GR00T-N1.5-3B | `bfp8` | eager | `1x16x32` | 146.37 | 6.83 | 2.88 | 36.0 |
| GR00T-N1.5-3B | `bfp4` | eager | `1x16x32` | 143.24 | 6.98 | 4.22 | 36.0 |
| GR00T-N1-2B | `bfp8` | eager | `1x16x32` | 223.62 | 4.47 | 3.33 | 33.0 |
| GR00T-N1-2B | `bfp4` | eager | `1x16x32` | 220.19 | 4.54 | 2.51 | 36.0 |

## Decision classifier on Blackhole p300c (LemonDecider)

Measured live on one Tenstorrent Blackhole p300c chip (TT-QuietBox 2, batch 1, 8 options, `hifi2`, eager prefill, `ttnn 0.83.0`, `tensix-runner` before v0.2.0, 2026-12-21, median of 5 warm runs, 4 Hz TT-KMD `hwmon` chip power).

| Model | Format | Prompt tok | Median latency (ms) | Decisions/s | Load (s) | Chip power (W) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LemonDecider-4B-preview | `bfp8` | 128 | 56.42 | 17.72 | 7.79 | 43.0 |
| LemonDecider-4B-preview | `bfp8` | 512 | 103.98 | 9.62 | 7.79 | 43.0 |
| LemonDecider-4B-preview | `bfp4` | 128 | 56.35 | 17.75 | 8.52 | 43.0 |
| LemonDecider-4B-preview | `bfp4` | 512 | 103.26 | 9.68 | 8.52 | 43.0 |

## Robotics policy quantization-grid simulation (GR00T-N1.7-3B, MuJoCo LIBERO)

Simulated closed-loop evaluation of official `nvidia/GR00T-N1.7-LIBERO` using exact TT-NN `bfloat4_b` and `bfloat8_b` weight quantization grids in MuJoCo 3.3.1 EGL (GPU simulation, not executed on Blackhole silicon; 2026-12-13). Each precision arm ran 150 paired episodes (100 LIBERO-Spatial + 50 LIBERO-10 Long, 1,350 total episodes) with identical seeds and initial flow-matching noise. No quantized arm differs from BF16 at statistical significance (`p >= 0.1796` across all paired McNemar exact tests); `GPTQ+CD` and `Spec-CD` are defined in [methodology.md](methodology.md#glossary).

| Precision arm | Combined success (%) | Episodes | 95% Wilson CI (%) | McNemar exact p vs BF16 | Open-loop nRMSE (Spatial / L10) | EEF drift cm (Spatial / L10) | Suite breakdown |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| BF16 reference | 95.33 | 143/150 | 90.68 to 97.72 | reference | 0.000/0.000 | 0.00/0.00 | LIBERO-Spatial 96/100 (96.0%); LIBERO-10 47/50 (94.0%) |
| Uniform bfloat8_b (RTN) | 95.33 | 143/150 | 90.68 to 97.72 | 1.0000 | 0.022/0.023 | 0.92/3.73 | LIBERO-Spatial 96/100 (96.0%); LIBERO-10 47/50 (94.0%) |
| Uniform bfloat4_b (native GPTQ+CD) | 97.33 | 146/150 | 93.34 to 98.96 | 0.4531 | 0.096/0.088 | 1.20/5.24 | LIBERO-Spatial 98/100 (98.0%); LIBERO-10 48/50 (96.0%) |
| VLM bfloat4_b (GPTQ+CD) + DiT bfloat8_b | 96.00 | 144/150 | 91.55 to 98.15 | 1.0000 | 0.096/0.088 | 1.27/5.19 | LIBERO-Spatial 98/100 (98.0%); LIBERO-10 46/50 (92.0%) |
| Vision bfloat8_b + Rest bfloat4_b (RTN) | 96.00 | 144/150 | 91.55 to 98.15 | 1.0000 | 0.138/0.129 | 1.80/4.95 | LIBERO-Spatial 97/100 (97.0%); LIBERO-10 47/50 (94.0%) |
| VLM bfloat4_b + DiT bfloat8_b (RTN) | 94.67 | 142/150 | 89.83 to 97.27 | 1.0000 | 0.221/0.138 | 2.39/6.22 | LIBERO-Spatial 95/100 (95.0%); LIBERO-10 47/50 (94.0%) |
| Uniform bfloat4_b (RTN) | 94.00 | 141/150 | 88.99 to 96.81 | 0.7744 | 0.219/0.138 | 2.15/6.45 | LIBERO-Spatial 95/100 (95.0%); LIBERO-10 46/50 (92.0%) |
| VLM bfloat8_b + DiT bfloat4_b (RTN) | 93.33 | 140/150 | 88.16 to 96.34 | 0.3750 | 0.035/0.048 | 1.02/4.05 | LIBERO-Spatial 96/100 (96.0%); LIBERO-10 44/50 (88.0%) |
| Data-free K-block Spec-CD bfloat4_b | 91.33 | 137/150 | 85.74 to 94.87 | 0.1796 | 0.154/0.150 | 2.16/6.92 | LIBERO-Spatial 97/100 (97.0%); LIBERO-10 40/50 (80.0%) |
