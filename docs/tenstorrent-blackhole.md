# Tenstorrent Blackhole (TT-QuietBox 2)

Measured on a Tenstorrent TT-QuietBox 2 equipped with four Blackhole p300c chips across two dual-chip boards (32 GB GDDR6 per chip, 128 GB total, 11 x 10 Tensix core grid per chip) on Ubuntu 24.04.5 LTS with TT-NN 0.83.0, TT-KMD 2.12.0, and firmware 19.15.0.
All LLM rows use batch size 1 and plain autoregressive decode with multi-token prediction off. Fast-mode runs (`TENSIX_DECODE_PROGRAM=fast`) are excluded from headline tables.

Machine-readable data: [tenstorrent-blackhole-llm.csv](../data/tenstorrent-blackhole-llm.csv) and [tenstorrent-blackhole-tasks.csv](../data/tenstorrent-blackhole-tasks.csv).

## Four-chip tensor-parallel LLM results (`--chips 4 --kernels`)

Measured on 2026-12-13 across all four Blackhole p300c chips over a native 1 x 4 `FABRIC_1D_RING` mesh (2 active 400G links per edge) using `tensix-runner` (`c8ea506`) and `tensix-kernels` (`d402c27`), traced plain decode, batch 1, mean of 3 runs.
Chip power is sampled at 4 Hz from TT-KMD `hwmon` `power1_input` summed across all four chips over three 256-token decode windows (`768` tokens). Per-chip Vcore TDP limit is 180 W (1,350 MHz AICLK) for the 15:07 to 17:13 KST runs and stock 125 W for the earlier `gemma-4-31B` runs.

| Model | Variant | TDP / chip (W) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Sustained tg256 (tok/s) | Decode power (W) | Energy (J/token) | Parity | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| gpt-oss-20b | `bfp8-packed` | 180 | 1,114.2 | 173.04 | 158.13 | 165.16 | 195.7 | 1.185 | eager==traced 32/32 | 2026-12-13 |
| gpt-oss-20b | `bfp4-packed` | 180 | 670.5 | 171.65 | 162.62 | 176.43 | 187.9 | 1.065 | eager==traced 32/32 | 2026-12-13 |
| Qwen3.5-9B | `bfp4-packed` | 180 | 5,667.3 | 124.11 | 120.57 | 118.53 | 202.3 | 1.707 | eager==traced 32/32 | 2026-12-13 |
| Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 180 | 8,030.0 | 124.11 | 119.51 | 126.84 | 208.0 | 1.640 | eager==traced 32/32 | 2026-12-13 |
| Llama-3.1-8B | `bfp8-packed` | 180 | 7,014.8 | 105.97 | 91.01 | 104.39 | 224.1 | 2.147 | eager==traced 32/32 | 2026-12-13 |
| Qwen3-8B | `bfp4-packed` | 180 | 7,859.3 | 86.46 | 93.51 | 98.67 | 207.8 | 2.106 | eager==traced 32/32 | 2026-12-13 |
| Qwen3-14B | `bfp4-packed` | 180 | 4,923.5 | 74.51 | 70.45 | 63.82 | 212.6 | 3.331 | eager==traced 32/32 | 2026-12-13 |
| phi-4 | `bfp4-packed` | 180 | 4,381.8 | 65.25 | 54.18 | 64.36 | 234.2 | 3.639 | eager==traced 32/32 | 2026-12-13 |
| Qwen3.8-27B | `bfp4-packed` | 180 | 2,231.0 | 51.56 | 48.89 | 48.45 | 231.6 | 4.781 | eager==traced 32/32 | 2026-12-13 |
| Qwen3-32B | `bfp4` | 180 | 2,462.2 | 45.27 | 43.62 | 45.30 | 244.7 | 5.402 | eager==traced 32/32 | 2026-12-13 |
| gemma-4-31B | `bfp4` | 125 | 1,517.9 | 35.65 | 32.02 | 35.37 | 248.0 | 7.010 | eager==traced 32/32 | 2026-12-13 |
| gemma-4-31B | `bfp8` | 125 | 1,537.4 | 29.99 | 27.39 | 29.71 | 249.0 | 8.380 | eager==traced 32/32 | 2026-12-13 |

### Four-chip stock `tensix-runner` reference (no `--kernels`)

Measured on 2026-12-13 with `tensix-runner` (`b14ffb5`, `--chips 4 --trace`, stock 125 W TDP limit) over `1,536` decode tokens for power telemetry.

| Model | Variant | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Parity | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| gemma-4-31B | `bfp4` | 1,398.7 | 15.86 | 14.80 | 220.2 | 13.963 | 32/32 (min layer PCC 0.999990) | 2026-12-13 |
| gemma-4-31B | `bfp8` | 1,391.0 | 15.58 | 14.57 | 226.1 | 14.558 | 31+1/32 (min layer PCC 0.999991) | 2026-12-13 |

## Single-chip custom-kernel LLM and MoE results (`--kernels`)

Measured on 2026-12-13 on one Blackhole p300c chip (stock 125 W TDP limit, exact mode, traced plain decode, batch 1, MTP off) with custom `tensix-kernels` dense, MoE, RMSNorm, grouped attention, and device LM-head kernels.

| Model | Variant | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Power-run tg (tok/s) | Decode power (W) | Energy (J/token) | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-0.6B | `bfp4-packed` | 11,703.9 | 248.14 | 186.82 | 261.33 | 41.80 | 0.160 | eager==traced 32/32 |
| gemma-4-E2B | `bfp4-packed` | 3,679.8 | 80.28 | 80.42 | 81.65 | 46.33 | 0.567 | greedy-32 32/32 |
| gemma-4-E2B | `bfp8-packed` | 4,289.1 | 71.71 | 70.10 | 71.52 | 55.10 | 0.770 | eager==traced 32/32 |
| Nemotron-3-Nano-30B-A3B | `bfp4` | 287.6 | 76.46 | 74.93 | 76.29 | 49.90 | 0.669 | eager==traced 32/32 |
| gpt-oss-20b | `bfp4-packed` | 683.6 | 65.89 | 59.83 | 67.81 | 48.00 | 0.708 | eager==traced 32/32 |
| Qwen4-35B-A3B | `bfp4` | 1,087.3 | 57.40 | n/a | 58.41 | 55.51 | 0.966 | eager==traced 32/32 (d1536: 56.78) |
| Llama-3.1-8B | `bfp4-packed` | 1,545.5 | 56.96 | 52.74 | 58.02 | 74.22 | 1.279 | eager==traced 32/32 |
| medgemma-2-26B-A4B-it | `bfp4` | 2,454.2 | 55.50 | 53.30 | 56.59 | 48.35 | 0.854 | eager==traced 32/32 |
| gemma-4-E4B-it | `bfp4-packed` | 2,891.5 | 52.87 | 51.73 | 53.04 | 56.39 | 1.071 | eager==traced 32/32 |
| medgemma-2-E4B-it | `bfp4` | 2,233.7 | 52.28 | 51.45 | 52.98 | 57.50 | 1.085 | eager==traced 32/32 |
| gemma-4-26B-A4B-it-qat | `bfp4-mlp-packed` | 2,274.5 | 51.85 | 50.15 | 53.24 | 48.00 | 0.902 | eager==traced 32/32 |
| Sico-GUI-9B | `bfp4_obs_v2` | 2,403.5 | 51.79 | 50.58 | 51.98 | 68.24 | 1.313 | eager==traced 32/32 |
| medgemma-2-E4B-it | `bfp8` | 2,944.5 | 42.39 | 42.04 | 42.91 | 60.83 | 1.418 | eager==traced 32/32 |
| Qwen3.5-9B | `bfp4-packed` | n/a | 37.48 | 37.24 | 37.66 | 62.01 | 1.646 | eager==traced 32/32 |
| gemma-4-12B-it | `bfp4-packed` | 2,301.3 | 33.44 | 32.51 | 33.98 | 63.38 | 1.865 | eager==traced 32/32 |
| phi-4 | `bfp4-packed` | 2,503.1 | 30.55 | 28.61 | 31.27 | 67.40 | 2.155 | eager==traced 32/32 |
| gemma-4-12B-it-qat | `bfp4-gateup-packed` | 2,154.0 | 27.63 | 27.08 | 28.10 | 65.47 | 2.346 | eager==traced 32/32 |
| Sico-GUI-9B | `bfp4` | 2,251.8 | 26.72 | 26.49 | 26.95 | 60.25 | 2.236 | eager==traced 32/32 |
| Sico-GUI-9B | `bfp8` | 1,376.9 | 23.67 | 23.45 | 23.59 | 61.05 | 2.588 | eager==traced 32/32 |
| gemma-4-12B-it | `bfp8-packed` | 841.7 | 23.40 | 22.98 | 23.92 | 61.86 | 2.586 | eager==traced 32/32 |
| gemma-4-31B | `bfp4` | 882.7 | 14.26 | 13.83 | 14.55 | 75.64 | 5.199 | greedy-32 32/32 |

## Exact-mode single-chip and two-chip LLM and VLM catalog

Measured on 2026-12-11 and 2026-12-12 with stock `tensix-runner` (default bit-exact Blackhole decode program, stock 125 W per-chip TDP limit, batch 1, plain decode, MTP off; `--kernels` enabled for MoE experts where listed). Two-chip tensor parallel uses one p300c board (`--chips 2`).

### Qwen3

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen3-0.6B | `bfp4` | 1 | traced | `70287df` | 24,109 | 113.9 | 96.2 | 45.1 | 0.42 | 31/32 | not measured | 2026-12-11 |
| Qwen3-0.6B | `bfp4-packed` | 1 | traced | `9f98058` | 23,761 | 115.6 | 99.8 | 47.2 | 0.40 | 31/32 | not measured | 2026-12-12 |
| Qwen3-1.7B | `bfp4` | 1 | traced | `580d273` | 14,501 | 71.1 | 65.1 | 55.4 | 0.77 | 30+2/32 | not measured | 2026-12-12 |
| Qwen3-1.7B | `bfp8` | 1 | traced | `580d273` | 14,936 | 71.5 | 65.5 | 55.8 | 0.77 | 32/32 | not measured | 2026-12-12 |
| Qwen3-14B | `bfp4` | 1 | traced | `70287df` | 2,835 | 19.5 | 18.2 | 54.2 | 2.83 | 30+2/32 | not measured | 2026-12-12 |
| Qwen3-32B | `bfp4` | 1 | traced | `70287df` | 1,219 | 9.2 | 8.7 | 55.2 | 6.05 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B | `bfp4` | 1 | traced | `70287df` | 7,206 | 39.8 | 36.8 | 58.5 | 1.49 | 32/32 | trails (0.0711 vs 0.06581, 89.30 vs 89.61%) | 2026-12-11 |
| Qwen3-4B | `bfp4-mlp` | 1 | traced | `70287df` | 7,263 | 40.4 | 37.2 | 58.6 | 1.49 | 32/32 | at least as good | 2026-12-11 |
| Qwen3-4B | `bfp4-mlp-packed` | 1 | traced | `f46e7e1` | 7,197 | 44.9 | 40.9 | 64.3 | 1.47 | 32/32 | at least as good | 2026-12-12 |
| Qwen3-4B | `bfp4-packed` | 1 | traced | `9f98058` | 7,202 | 39.6 | 36.3 | 58.4 | 1.48 | 32/32 | trails (0.0711 vs 0.06581, 89.30 vs 89.61%) | 2026-12-12 |
| Qwen3-4B | `bfp8` | 1 | traced | `70287df` | 7,195 | 39.0 | 35.9 | 62.3 | 1.63 | 32/32 | at least as good | 2026-12-11 |
| Qwen3-4B | `bfp8-packed` | 1 | traced | `580d273` | 7,216 | 39.2 | 36.1 | 61.7 | 1.59 | 32/32 | at least as good | 2026-12-12 |
| Qwen3-4B-Base | `bfp4` | 1 | traced | `580d273` | 7,299 | 40.2 | 37.0 | 58.1 | 1.46 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B-Base | `bfp8` | 1 | traced | `580d273` | 7,197 | 39.1 | 36.1 | 60.1 | 1.55 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-Instruct-2507 | `bfp4` | 1 | traced | `580d273` | 7,330 | 40.1 | 36.9 | 56.7 | 1.43 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B-Instruct-2507 | `bfp8` | 1 | traced | `580d273` | 7,209 | 39.2 | 35.3 | 60.6 | 1.57 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-SafeRL | `bfp4` | 1 | traced | `580d273` | 7,285 | 40.1 | 37.0 | 54.3 | 1.37 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3-4B-SafeRL | `bfp8` | 1 | traced | `580d273` | 7,201 | 39.1 | 36.1 | 61.9 | 1.60 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-Thinking-2507 | `bfp4` | 1 | traced | `580d273` | 7,288 | 40.2 | 37.1 | 54.2 | 1.36 | 32/32 | not measured | 2026-12-12 |
| Qwen3-4B-Thinking-2507 | `bfp8` | 1 | traced | `580d273` | 7,190 | 38.3 | 35.6 | 56.9 | 1.53 | 32/32 | not measured | 2026-12-12 |
| Qwen3-8B | `bfp4` | 1 | traced | `580d273` | 4,727 | 30.9 | 28.7 | 59.5 | 1.96 | 32/32 | not measured | 2026-12-12 |
| Qwen3-8B | `bfp8` | 1 | traced | `580d273` | 4,559 | 27.5 | 26.0 | 63.4 | 2.29 | 31/32 | not measured | 2026-12-12 |
| Qwen3-8B-Base | `bfp4` | 1 | traced | `580d273` | 4,724 | 30.3 | 28.3 | 61.1 | 2.00 | 29+2/32 | not measured | 2026-12-12 |
| Qwen3-8B-Base | `bfp8` | 1 | traced | `580d273` | 4,553 | 27.6 | 26.5 | 67.3 | 2.41 | 31+1/32 | not measured | 2026-12-12 |

### Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, and derivatives

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Arete-27B | `bfp4` | 1 | eager | `70287df` | 1,175 | 9.6 | 9.6 | 62.5 | 6.46 | 31/32 | trails (KL 0.02909 vs 0.02036) | 2026-12-12 |
| Arete-27B | `bfp8` | 1 | eager | `70287df` | 1,162 | 8.6 | 8.6 | 65.0 | 7.68 | 30+2/32 | at least as good (KL) | 2026-12-12 |
| AREX-2 | `bfp4` | 1 | eager | `70287df` | 1,172 | 9.7 | 9.6 | 66.6 | 7.16 | 32/32 | trails (KL 0.0364 vs 0.0248) | 2026-12-12 |
| AREX-2 | `bfp8` | 1 | eager | `70287df` | 1,165 | 8.7 | 8.6 | 67.0 | 7.74 | 32/32 | at least as good (KL) | 2026-12-12 |
| clairic | `bfp4` | 2 | eager | `f46e7e1` | 1,308 | 11.1 | 11.0 | 105.6 | 9.49 | 32/32 | not measured | 2026-12-12 |
| clairic-flash | `bfp4` | 1 | eager | `580d273` | 3,272 | 23.5 | 24.5 | 63.7 | 2.59 | 31+1/32 | not measured | 2026-12-12 |
| clairic-flash | `bfp8` | 1 | eager | `580d273` | 3,277 | 23.1 | 22.1 | 58.1 | 2.64 | 32/32 | not measured | 2026-12-12 |
| DaisyRose-27B | `bfp4` | 2 | eager | `f46e7e1` | 1,304 | 9.5 | 9.3 | 101.4 | 11.98 | 32/32 | not measured | 2026-12-12 |
| Ornith-1.5-35B-A3B | `text-bfp4` | 1 | eager, --kernels | `70287df` | 1,519 | 13.3 | 12.8 | 37.0 | 3.70 | 28+1/32 | not measured | 2026-12-12 |
| Ornith-1.5-9B | `bfp4` | 1 | eager | `70287df` | 3,287 | 21.1 | 22.0 | 57.6 | 2.64 | 28+4/32 | trails (KL 0.0545 vs 0.0375) | 2026-12-11 |
| Qwen3.5-0.8B | `bfp4` | 1 | eager | `70287df` | 10,822 | 46.0 | 46.2 | 39.5 | 0.84 | 32/32 | not measured | 2026-12-12 |
| Qwen3.5-27B | `bfp4` | 1 | eager | `70287df` | 1,168 | 9.4 | 9.3 | 61.7 | 6.59 | 32/32 | not measured | 2026-12-12 |
| Qwen3.5-2B | `bfp4` | 1 | eager | `70287df` | 8,628 | 41.3 | 41.9 | 45.0 | 1.05 | 32/32 | not measured | 2026-12-12 |
| Qwen3.5-4B | `bfp4` | 1 | eager | `70287df` | 4,417 | 31.7 | 31.4 | 51.1 | 1.75 | 31+1/32 | trails (KL 0.04447 vs 0.03981) | 2026-12-12 |
| Qwen3.5-4B | `bfp8` | 1 | eager | `70287df` | 4,393 | 30.6 | 29.0 | 51.6 | 1.74 | 32/32 | at least as good (KL) | 2026-12-12 |
| Qwen3.5-4B-Base | `bfp4` | 1 | eager | `580d273` | 4,392 | 29.5 | 32.0 | 55.2 | 1.71 | 30+2/32 | not measured | 2026-12-12 |
| Qwen3.5-4B-Base | `bfp8` | 1 | eager | `580d273` | 4,388 | 22.1 | 27.3 | 56.9 | 2.00 | 31+1/32 | not measured | 2026-12-12 |
| Qwen3.5-9B | `bfp4` | 1 | eager | `70287df` | 3,291 | 24.8 | 24.7 | 55.7 | 2.34 | 32/32 | at least as good (KL) | 2026-12-12 |
| Qwen3.5-9B | `bfp4-packed` | 1 | eager | `5fd3503` | 3,267 | 20.3 | 18.8 | 52.0 | 2.68 | 32/32 | at least as good (KL) | 2026-12-12 |
| Qwen3.5-9B | `bfp8` | 1 | eager | `70287df` | 3,282 | 22.7 | 22.6 | 60.9 | 2.63 | 32/32 | at least as good (KL) | 2026-12-12 |
| Qwen3.5-9B-Base | `bfp4` | 1 | eager | `580d273` | 3,265 | 19.1 | 19.0 | 56.0 | 2.81 | 32/32 | not measured | 2026-12-12 |
| Qwen3.5-9B-Base | `bfp8` | 1 | eager | `580d273` | 3,253 | 20.7 | 20.5 | 62.1 | 3.02 | 30+2/32 | not measured | 2026-12-12 |
| Qwen3.6-35B-A3B | `bfp4` | 1 | eager, --kernels | `70287df` | 1,534 | 12.3 | 13.2 | 38.0 | 2.37 | 31/32 | not measured | 2026-12-12 |
| Qwen3.8-27B | `bfp4-packed` | 1 | eager | `580d273` | 1,174 | 9.7 | 9.6 | 61.8 | 6.36 | not measured | not measured | 2026-12-12 |
| Qwen3.8-27B | `bfp8-packed` | 2 | eager | `580d273` | 1,304 | 9.8 | 9.7 | 109.5 | 11.19 | not measured | not measured | 2026-12-12 |
| Qwen4-35B-A3B | `bfp4` | 1 | eager, --kernels | `f46e7e1` | 1,074 | 7.6 | not measured | 35.1 | 5.46 | 27+1/32 | not measured | 2026-12-12 |

### Gemma 4 and MedGemma 2

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| gemma-4-12B | `bfp4` | 1 | traced | `70287df` | 2,780 | 18.1 | 17.6 | 58.8 | 3.28 | 32/32 | at least as good (KL) | 2026-12-11 |
| gemma-4-12B | `bfp4-packed` | 1 | traced | `f46e7e1` | 2,675 | 18.5 | 17.9 | 61.3 | 3.29 | 32/32 | at least as good (KL) | 2026-12-12 |
| gemma-4-12B | `bfp8` | 1 | traced | `70287df` | 2,765 | 16.5 | 16.0 | 65.7 | 4.02 | 32/32 | at least as good (KL) | 2026-12-11 |
| gemma-4-12B-it | `bfp4` | 1 | traced | `70287df` | 2,768 | 18.1 | 17.5 | 60.3 | 3.36 | 30+1/32 | not measured | 2026-12-11 |
| gemma-4-12B-it | `bfp4-packed` | 1 | traced | `9f98058` | 2,780 | 17.9 | 17.4 | 58.2 | 3.25 | 30+1/32 | not measured | 2026-12-12 |
| gemma-4-12B-it | `bfp8` | 1 | traced | `70287df` | 2,722 | 16.5 | 16.0 | 66.7 | 4.07 | 31/32 | not measured | 2026-12-11 |
| gemma-4-12B-it-qat-q4_0-unquantized | `bfp4-gateup` | 1 | traced | `70287df` | 2,765 | 18.0 | 17.4 | 54.0 | 3.02 | 31+1/32 | KL 0.0335, top-1 92.88% | 2026-12-11 |
| gemma-4-12B-it-qat-q4_0-unquantized | `bfp8` | 1 | traced | `70287df` | 2,767 | 16.6 | 16.2 | 62.0 | 3.75 | 32/32 | not measured | 2026-12-11 |
| gemma-4-26B-A4B | `bfp4` | 1 | eager, --kernels | `580d273` | 1,727 | 16.6 | 11.2 | 42.8 | 2.19 | 32/32 | at least as good (KL) | 2026-12-12 |
| gemma-4-26B-A4B | `bfp4-packed` | 1 | eager, --kernels | `f46e7e1` | 1,719 | 19.0 | 17.7 | 45.6 | 3.65 | 32/32 | at least as good (KL) | 2026-12-12 |
| gemma-4-26B-A4B-it | `bfp4` | 1 | traced | `70287df` | 33 | 16.9 | 16.6 | 44.2 | 2.62 | 31/32 | not measured | 2026-12-11 |
| gemma-4-26B-A4B-it-qat-q4_0-unquantized | `bfp4-mlp-packed` | 1 | traced | `5a1b523` | 33 | 16.8 | 16.4 | 40.9 | 2.44 | 32/32 | not measured | 2026-12-12 |
| gemma-4-31B | `bfp4` | 1 | traced | `70287df` | 1,079 | 9.8 | 9.4 | 71.7 | 7.34 | 32/32 | at least as good (KL) | 2026-12-11 |
| gemma-4-31B | `bfp8` | 2 | traced | `5fd3503` | 1,232 | 12.2 | 11.6 | 128.7 | 10.61 | 31+1/32 | at least as good (KL) | 2026-12-12 |
| gemma-4-31B-it | `bfp4-mlp` | 1 | traced | `70287df` | 1,078 | 9.9 | 9.4 | 70.8 | 7.22 | 32/32 | trails (0.05998 vs 0.0517, 92.25 vs 92.69%) | 2026-12-11 |
| gemma-4-31B-it-qat-q4_0-unquantized | `bfp4-gateup` | 2 | traced | `a266e31` | 1,272 | 11.6 | 11.0 | 124.2 | 10.74 | 31/32 | not measured | 2026-12-12 |
| gemma-4-31B-it-qat-q4_0-unquantized | `bfp8` | 2 | traced | `a266e31` | 1,260 | 10.8 | 10.3 | 124.6 | 11.53 | 32/32 | not measured | 2026-12-12 |
| gemma-4-E2B | `bfp4` | 1 | traced | `e436125` | 7,856 | 41.2 | 40.7 | 46.6 | 1.10 | 32/32 | at least as good (KL) | 2026-12-12 |
| medgemma-2-26B-A4B-it | `bfp4` | 1 | eager, --kernels | `f46e7e1` | 1,788 | 19.5 | 18.1 | 42.1 | 2.13 | 28+1/32 | not measured | 2026-12-12 |
| medgemma-2-26B-A4B-it | `bfp8` | 1 | eager, --kernels | `f46e7e1` | 33 | 16.1 | 15.3 | 47.4 | 2.82 | 31/32 | not measured | 2026-12-12 |

### Llama 3.1 and Llama 3.2

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Llama-3.1-8B | `bfp4` | 1 | traced | `70287df` | 4,793 | 32.6 | 31.0 | 60.2 | 1.85 | 32/32 | trails (KL 0.0386 vs 0.03478) | 2026-12-11 |
| Llama-3.1-8B | `bfp4-packed` | 1 | traced | `9f98058` | 4,778 | 32.6 | 30.9 | 62.1 | 1.92 | 32/32 | trails (KL 0.0386 vs 0.03478) | 2026-12-12 |
| Llama-3.1-8B | `bfp8` | 1 | traced | `70287df` | 4,647 | 29.8 | 28.1 | 69.6 | 2.36 | 31+1/32 | at least as good (KL) | 2026-12-11 |
| Llama-3.1-8B | `bfp8-packed` | 1 | traced | `f46e7e1` | 4,662 | 32.0 | 30.2 | 71.9 | 2.27 | 31+1/32 | at least as good (KL) | 2026-12-12 |
| Llama-3.1-8B-Instruct | `bfp4` | 1 | traced | `70287df` | 4,710 | 33.7 | 31.6 | 70.1 | 2.11 | 30+2/32 | at least as good (KL) | 2026-12-11 |
| Llama-3.1-8B-Instruct | `bfp8` | 1 | traced | `70287df` | 4,615 | 29.3 | 27.9 | 63.8 | 2.19 | 31+1/32 | at least as good (KL) | 2026-12-12 |
| Llama-3.2-3B | `bfp4-packed` | 1 | traced | `f46e7e1` | 9,566 | 58.4 | 53.9 | 56.5 | 0.97 | 30+2/32 | not measured | 2026-12-12 |
| Llama-3.2-3B | `bfp8-packed` | 1 | traced | `f46e7e1` | 9,499 | 57.7 | 52.8 | 65.1 | 1.16 | 30+2/32 | not measured | 2026-12-12 |
| Llama-3.2-3B-Instruct | `bfp4-packed` | 1 | traced | `f46e7e1` | 9,617 | 59.5 | 54.2 | 56.0 | 0.95 | 31+1/32 | not measured | 2026-12-12 |
| Llama-3.2-3B-Instruct | `bfp8-packed` | 1 | traced | `f46e7e1` | 9,472 | 58.2 | 52.1 | 65.2 | 1.16 | 31+1/32 | not measured | 2026-12-12 |

### Mistral and Ministral

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Ministral-3-14B-Instruct-2512 | `text-bfp4` | 1 | traced | `5fd3503` | 3,112 | 23.5 | 22.3 | 70.5 | 3.01 | 32/32 | not measured | 2026-12-12 |
| Ministral-3-14B-Instruct-2512 | `text-bfp8` | 1 | traced | `5fd3503` | 2,937 | 20.4 | 19.6 | 76.1 | 3.71 | 32/32 | not measured | 2026-12-12 |
| Mistral-7B-Instruct-v0.3 | `bfp4-packed` | 1 | traced | `580d273` | 4,819 | 35.1 | 32.9 | 64.3 | 1.85 | 31+1/32 | not measured | 2026-12-12 |
| Mistral-7B-Instruct-v0.3 | `bfp8-packed` | 1 | traced | `580d273` | 4,714 | 30.9 | 29.7 | 63.2 | 2.04 | 32/32 | not measured | 2026-12-12 |
| Mistral-7B-v0.3 | `bfp4-packed` | 1 | traced | `580d273` | 4,777 | 35.0 | 32.4 | 68.9 | 2.00 | 32/32 | not measured | 2026-12-12 |
| Mistral-7B-v0.3 | `bfp8-packed` | 1 | traced | `580d273` | 4,698 | 30.8 | 29.2 | 65.6 | 2.13 | 32/32 | not measured | 2026-12-12 |

### Granite 3.0, 3.3, and 4.2

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| granite-3.0-8b-base | `bfp4-packed` | 1 | traced | `580d273` | 4,158 | 29.2 | 27.2 | 67.3 | 2.32 | 32/32 | not measured | 2026-12-12 |
| granite-3.0-8b-base | `bfp8-packed` | 1 | traced | `f46e7e1` | 4,163 | 28.4 | 26.9 | 71.4 | 2.52 | 32/32 | not measured | 2026-12-12 |
| granite-3.0-8b-instruct | `bf16` | 1 | traced | `f46e7e1` | 4,092 | 20.0 | 19.1 | 65.4 | 3.28 | 32/32 | not measured | 2026-12-12 |
| granite-3.0-8b-instruct | `bfp4-packed` | 1 | traced | `f46e7e1` | 4,137 | 32.1 | 29.9 | 66.4 | 2.11 | 32/32 | not measured | 2026-12-12 |
| granite-3.0-8b-instruct | `bfp8-packed` | 1 | traced | `f46e7e1` | 4,181 | 28.8 | 26.9 | 67.0 | 2.35 | 32/32 | not measured | 2026-12-12 |
| granite-3.3-8b-base | `bfp4-packed` | 1 | traced | `f46e7e1` | 4,162 | 32.1 | 30.2 | 67.4 | 2.09 | 32/32 | not measured | 2026-12-12 |
| granite-3.3-8b-base | `bfp8-packed` | 1 | traced | `f46e7e1` | 4,163 | 28.7 | 26.5 | 71.1 | 2.51 | 31+1/32 | not measured | 2026-12-12 |
| granite-3.3-8b-instruct | `bfp8-packed` | 1 | traced | `f46e7e1` | 4,133 | 26.6 | 26.3 | 65.2 | 2.35 | 31+1/32 | not measured | 2026-12-12 |
| granite-4.2-30b | `bfp4` | 1 | traced | `9f98058` | 1,338 | 10.2 | 9.8 | 65.2 | 6.41 | 31+1/32 | not measured | 2026-12-12 |
| granite-4.2-8b | `bfp4-packed` | 1 | traced | `f46e7e1` | 4,176 | 31.8 | 29.2 | 67.1 | 2.22 | 32/32 | not measured | 2026-12-12 |
| granite-4.2-8b | `bfp8-packed` | 1 | traced | `f46e7e1` | 4,080 | 25.8 | 26.1 | 70.1 | 2.52 | 31+1/32 | not measured | 2026-12-12 |

### Other LLMs and VLMs

| Model | Variant | Chips | Mode | Commit | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 | KL vs Q4_K_M | Date |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Cosmos3-Nano | `text-bfp4-packed` | 1 | traced | `580d273` | 4,734 | 30.9 | 29.0 | 61.7 | 2.01 | 31+1/32 | not measured | 2026-12-12 |
| Cosmos3-Nano | `text-bfp8-packed` | 1 | traced | `580d273` | 4,542 | 28.0 | 26.4 | 68.2 | 2.45 | 31+1/32 | not measured | 2026-12-12 |
| flung-8b | `bfp4` | 1 | eager | `e436125` | 100 | 187.8 | 15.5 | 57.3 | 0.35 | block 128/128 pass | not measured | 2026-12-12 |
| flung-8b | `bfp8` | 1 | eager | `9f98058` | 75 | 230.4 | 165.8 | 61.5 | 0.34 | block 128/128 pass | not measured | 2026-12-12 |
| GigaChat4-37B-A4B | `bfp4-experts-gptq` | 1 | eager, --kernels | `f46e7e1` | 102 | 5.7 | not measured | not measured | not measured | 30/32 | not measured | 2026-12-12 |
| GLM-4.7-Flash | `bfp4` | 1 | eager, --kernels | `580d273` | 336 | 9.6 | 2.6 | 39.0 | 4.19 | 31+1/32 | trails (KL 0.093059 vs 0.075853) | 2026-12-12 |
| gpt-oss-20b | `bfp4` | 1 | eager | `9f98058` | 148 | 3.5 | 3.0 | 46.4 | 12.73 | 30+2/32 | KL 0.0636 | 2026-12-12 |
| gpt-oss-20b | `bfp8` | 1 | eager | `5a1b523` | 141 | 3.8 | 3.8 | 42.7 | 11.09 | 31+1/32 | KL 0.0488 | 2026-12-12 |
| Hy-MT3-1.8B | `bfp4` | 1 | traced | `f46e7e1` | 13,572 | 75.6 | 69.6 | 51.6 | 0.68 | 31+1/32 | not measured | 2026-12-12 |
| Hy-MT3-1.8B | `bfp8` | 1 | traced | `f46e7e1` | 13,375 | 73.5 | 69.5 | 50.9 | 0.68 | 32/32 | not measured | 2026-12-12 |
| Hy-MT3-7B | `bfp4` | 1 | traced | `f46e7e1` | 4,650 | 34.7 | 32.5 | 70.9 | 2.06 | 32/32 | not measured | 2026-12-12 |
| Hy-MT3-7B | `bfp8` | 1 | traced | `f46e7e1` | 4,656 | 31.3 | 29.4 | 68.9 | 2.23 | 30/32 | not measured | 2026-12-12 |
| InternVL3.5-8B | `text-bfp4-packed` | 1 | traced | `f46e7e1` | 4,692 | 33.3 | 31.2 | 63.8 | 1.92 | 31+1/32 | not measured | 2026-12-12 |
| Nanbeige4.3-33B | `bfp4` | 1 | traced | `5fd3503` | 672 | 10.1 | 9.7 | 62.9 | 6.24 | 30+2/32 | not measured | 2026-12-12 |
| phi-4 | `bfp4` | 1 | traced | `5fd3503` | 2,609 | 21.6 | 19.9 | 63.2 | 2.96 | 31+1/32 | not measured | 2026-12-12 |
| Phi-4-mini-instruct | `bfp4-packed` | 1 | traced | `5fd3503` | 8,389 | 50.2 | 45.8 | 59.6 | 1.20 | 31+1/32 | not measured | 2026-12-12 |
| Phi-4-mini-reasoning | `bfp4-packed` | 1 | traced | `5fd3503` | 8,295 | 49.2 | not measured | 62.2 | 1.27 | 29+1/32 | not measured | 2026-12-12 |

## Experimental four-chip MoE runs (100B to 320B parameters)

Experimental runs on 4 x Blackhole p300c (`TP4+EP4` over `1x4 FABRIC_1D_RING`, stock 125 W per-chip TDP limit, batch 1, traced plain decode, zero host activation hops). Layer and logits PCC parity against PyTorch FP32 references are recorded; full-model KL and answer evaluations have not yet been run.

| Model | Format | DRAM / chip (GiB) | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Parity vs FP32 | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Ling-3.2-air (100B+, 42L) | `EP4 BFP4_R + BFP8 KDA/FlashMLA` | 17.50 | 578.46 | 86.45 | 84.52 | 189.6 | 2.19 | L41 PCC 0.990802; logits PCC 0.979565 (top-1 match, 5/5 overlap) | 2026-12-13 |
| Qwen3.8-Flash-Next (185B, 48L) | `EP4 BFP4_R + INT4-b32 PLE + BFP8 GDN/Attn` | 25.39 | 444.76 | 61.34 | 60.07 | 196.4 | 3.20 | L47 PCC 0.999005; logits PCC 0.993489 (top-1 match, 5/5 exact) | 2026-12-13 |
| GLM-5.3-Flash (320B, 45L) | `EP4 MCKP_2.60 + BFP8 KDA/FlashMLA` | 28.19 | 220.23 | 27.18 | 26.64 | 196.4 | 7.22 | L44 PCC 0.992492; logits PCC 0.994958 (top-1 match, 5/5 overlap) | 2026-12-13 |

## Speech recognition (Whisper ASR)

Single Blackhole p300c chip. Baseline runs evaluate 40 LibriSpeech test-clean clips (362.0 s total audio, 945 words). Traced `--kernels` runs measure warm 2-window decode latency with 4 Hz chip power and exact token ID parity.

| Model | Variant | Mode | RTF | WER (%) | Load (s) | Power (W) | Date | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| whisper-large-v3 | `bfp4-packed` | eager baseline | 0.0779 | 1.16 | 15.5 | not measured | 2026-12-12 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3 | `bfp8-packed` | eager baseline | 0.0782 | 1.16 | 9.6 | not measured | 2026-12-12 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3-turbo | `bfp4-packed` | eager baseline | 0.0266 | 1.48 | 6.6 | not measured | 2026-12-12 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3-turbo | `bfp8-packed` | eager baseline | 0.0239 | 1.38 | 4.2 | not measured | 2026-12-12 | 40 LibriSpeech test-clean clips (362.0 s) |
| whisper-large-v3-turbo | `bfp4-packed` | traced --kernels | 0.0200 | - | - | 41.7 | 2026-12-13 | 0.594 s warm (95 tokens); exact token IDs across 2 windows |
| whisper-large-v3-turbo | `bfp8-packed` | traced --kernels | 0.0209 | - | - | 43.7 | 2026-12-13 | 0.620 s warm (95 tokens); exact token IDs across 2 windows |
| whisper-large-v3 | `bfp4-packed` | traced --kernels | 0.0757 | - | - | 44.0 | 2026-12-13 | 2.243 s warm (94 tokens); exact token IDs across 2 windows |
| whisper-large-v3 | `bfp8-packed` | traced --kernels | 0.0723 | - | - | 42.8 | 2026-12-13 | 2.143 s warm (94 tokens); exact token IDs across 2 windows |

## Text-to-speech (Qwen3-TTS)

Single Blackhole p300c chip. Eager baseline runs synthesize 4 English sentences; traced dual-stack (`talker` + `code-predictor`) `--kernels` runs add persistent trace buffers with bit-exact code parity and 4 Hz chip power.

| Model | Variant | Mode | Warm RTF | First audio / Warm wall (s) | Load / Audio (s) | Power (W) | Date | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3-TTS-12Hz-0.6B-Base | `bfp4` | eager baseline | 2.3170 | 10.51 | 0.87 | not measured | 2026-12-12 | 4 English sentences (18.16 s audio, first-run RTF of 2.4513) |
| Qwen3-TTS-12Hz-0.6B-Base | `bfp8` | eager baseline | 1.9650 | 8.08 | 0.82 | not measured | 2026-12-12 | 4 English sentences (16.48 s audio, first-run RTF of 9.9090) |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | eager baseline | 2.1847 | 13.48 | 1.72 | not measured | 2026-12-12 | 4 English sentences (24.72 s audio, first-run RTF of 7.6096) |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp8` | eager baseline | 1.6932 | 10.11 | 1.26 | not measured | 2026-12-12 | 4 English sentences (23.92 s audio, first-run RTF of 6.4135) |
| Qwen3-TTS-12Hz-1.7B-Base | `bfp4` | eager baseline | 2.1770 | 9.79 | 1.88 | not measured | 2026-12-12 | 4 English sentences (18.00 s audio, first-run RTF of 9.2019) |
| Qwen3-TTS-12Hz-1.7B-Base | `bfp8` | eager baseline | 1.5456 | 6.67 | 1.74 | not measured | 2026-12-12 | 4 English sentences (17.28 s audio, first-run RTF of 11.1801) |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp4` | eager baseline | 1.5447 | 7.81 | 1.59 | not measured | 2026-12-12 | 4 English sentences (20.24 s audio, first-run RTF of 6.7677) |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp8` | eager baseline | 2.1722 | 11.16 | 2.23 | not measured | 2026-12-12 | 4 English sentences (20.56 s audio, first-run RTF of 7.6854) |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `bfp4` | eager baseline | 1.5098 | 7.09 | 1.63 | not measured | 2026-12-12 | 4 English sentences (18.80 s audio, first-run RTF of 6.3136) |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `bfp8` | eager baseline | 1.5500 | 7.31 | 1.88 | not measured | 2026-12-12 | 4 English sentences (18.88 s audio, first-run RTF of 9.0333) |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp4` | traced dual-stack --kernels | 0.312 | 2.37 | 7.60 | 47.2 | 2026-12-13 | 7.60 s audio; bit-exact vs eager (1520/1520 codes) |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `bfp8` | traced dual-stack --kernels | 0.325 | 2.47 | 7.60 | 43.4 | 2026-12-13 | 7.60 s audio; bit-exact vs eager (1520/1520 codes) |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp4` | traced dual-stack --kernels | 0.421 | 2.63 | 6.24 | 45.9 | 2026-12-13 | 6.24 s audio; bit-exact vs eager (1248/1248 codes) |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `bfp8` | traced dual-stack --kernels | 0.499 | 3.39 | 6.80 | 41.1 | 2026-12-13 | 6.80 s audio; bit-exact vs eager (1360/1360 codes) |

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

Single-chip `Qwen3-4B` (`bfp4-mlp`) measured isolated versus running concurrently with three active neighbor chips on the same TT-QuietBox 2 chassis (2026-12-12). Throughput shifted by +0.20% (`pp512`) and +1.02% (`tg128`) while decode power rose by +2.15% to +4.69%.

| Case | Active neighbors | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Decode power (W) | Energy (J/token) | Greedy-32 |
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

## Robotics policy quantization (GR00T-N1.7-3B, closed-loop LIBERO)

Evaluated on official `nvidia/GR00T-N1.7-LIBERO` across 150 paired episodes per precision arm (100 LIBERO-Spatial + 50 LIBERO-10 Long, 1,350 total episodes, MuJoCo 3.3.1 EGL, paired seeds and initial flow-matching noise) using exact TT-NN `bfloat4_b` and `bfloat8_b` weight quantization grids (2026-12-13).

| Precision arm | Combined success (%) | Open-loop nRMSE (Spatial / L10) | EEF drift cm (Spatial / L10) | Breakdown |
| --- | ---: | ---: | ---: | --- |
| BF16 reference | 95.33 | 0.000/0.000 | 0.00/0.00 | LIBERO-Spatial 96/100 (96.0%); LIBERO-10 47/50 (94.0%); Combined 143/150 |
| Uniform bfloat8_b (RTN) | 95.33 | 0.022/0.023 | 0.92/3.73 | LIBERO-Spatial 96/100 (96.0%); LIBERO-10 47/50 (94.0%); Combined 143/150 |
| Uniform bfloat4_b (native GPTQ+CD) | 97.33 | 0.096/0.088 | 1.20/5.24 | LIBERO-Spatial 98/100 (98.0%); LIBERO-10 48/50 (96.0%); Combined 146/150 |
| VLM bfloat4_b (GPTQ+CD) + DiT bfloat8_b | 96.00 | 0.096/0.088 | 1.27/5.19 | LIBERO-Spatial 98/100 (98.0%); LIBERO-10 46/50 (92.0%); Combined 144/150 |
| Vision bfloat8_b + Rest bfloat4_b (RTN) | 96.00 | 0.138/0.129 | 1.80/4.95 | LIBERO-Spatial 97/100 (97.0%); LIBERO-10 47/50 (94.0%); Combined 144/150 |
| VLM bfloat4_b + DiT bfloat8_b (RTN) | 94.67 | 0.221/0.138 | 2.39/6.22 | LIBERO-Spatial 95/100 (95.0%); LIBERO-10 47/50 (94.0%); Combined 142/150 |
| Uniform bfloat4_b (RTN) | 94.00 | 0.219/0.138 | 2.15/6.45 | LIBERO-Spatial 95/100 (95.0%); LIBERO-10 46/50 (92.0%); Combined 141/150 |
| VLM bfloat8_b + DiT bfloat4_b (RTN) | 93.33 | 0.035/0.048 | 1.02/4.05 | LIBERO-Spatial 96/100 (96.0%); LIBERO-10 44/50 (88.0%); Combined 140/150 |
| Data-free K-block Spec-CD bfloat4_b | 91.33 | 0.154/0.150 | 2.16/6.92 | LIBERO-Spatial 97/100 (97.0%); LIBERO-10 40/50 (80.0%); Combined 137/150 |
