# Mobilint MLA100 (ARIES)

Measurements on a Mobilint MLA100 card (PCIe 4.0 x8 at 16 GT/s, ARIES NPU, 16 GiB LPDDR4X, firmware `1.2.8` or `1.2.9`; host: AMD Ryzen 5 9600X 6C/12T, AMD B850, 64 GB [2x32 GB] DDR5-5200, 2 TB NVMe SSD PCIe 5.0 x4 at 32 GT/s, Ubuntu 26.04.1 LTS / Linux `7.0.0-48-generic`, IOMMU `DMA`) using our open Linux kernel driver ([aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), `1.15.0`), pure-Rust runtime ([mblt-open-runtime](https://github.com/XylolabsInc/mblt-open-runtime)), and open-source compiler ([mblt-open-compiler](https://github.com/XylolabsInc/mblt-open-compiler), `mxcc`). The versions differ between the packs; each card names its own.

[mblt-open-suite](https://github.com/XylolabsInc/mblt-open-suite) · [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) · [mblt-open-runtime](https://github.com/XylolabsInc/mblt-open-runtime) · [mblt-open-compiler](https://github.com/XylolabsInc/mblt-open-compiler) · [MLA100 CSV](../data/mobilint-mla100.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/mobilint-mla100-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/mobilint-mla100-summary-light.png">
  <img alt="Mobilint MLA100 LLM decode throughput and card energy for models built with mxcc" src="../assets/charts/mobilint-mla100-summary-light.png" width="100%">
</picture>

The tables show the packs that are in the Hugging Face repos now: for each model the file that its card lists first. 12 repos hold further files with other weights, described on their cards. Other measurements, including builds that are no longer published, are in the CSV.

## Language models

Batch 1, greedy, MTP off, decode speed including host time. The projections and the LM head run on the NPU; embeddings, normalization, RoPE, activations and attention run on the host. "Prompt" is the time to the first token, or the prefill time where the card gives only that, with the prompt length in tokens in parentheses. Power is the card's own reading during decode. KL is against the original model, on 256 or 2,048 tokens of each text depending on the card; MMLU is on 1,000 questions. A dash means that the card gives no value.

| Model | Weights | Card memory | Decode (tokens/s) | Prompt (ms) | Card power (W) | Energy (J/token) | WikiText-2 KL | Chat KL | MMLU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES) | W8A16 | 0.72 GiB | 52.31 | 275 (128) | - | - | 0.0017 | 0.0024 | - |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-Mobilint-ARIES) | W8A16 | 0.84 GiB | 51.94 | 79 (128) | - | - | 0.0029 | 0.0044 | - |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) | W8A16, W6 head | 1.10 GiB | 46.03 | 94 (128) | 24.53 | 0.533 | 0.0011 | 0.0026 | 48.8% |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-Mobilint-ARIES) | W8A16 | 1.10 GiB | 45.34 | 98 (128) | - | - | 0.0073 | 0.0026 | - |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-Mobilint-ARIES) | W8A16 | 1.10 GiB | 45.22 | 105 (128) | - | - | 0.0026 | 0.0035 | - |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | mostly 6-bit | 1.23 GiB | 36.0 | 280 (128) | 23.5 | 0.652 | 0.0140 | 0.0138 | 53.3% |
| [kanana-2-1.3b-instruct](https://huggingface.co/Xylolabs/kanana-2-1.3b-instruct-Mobilint-ARIES) | W8A16 | 1.23 GiB | 35.80 | 68 (13) | - | - | 0.0055 | 0.0047 | - |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-Mobilint-ARIES) | W8A16 | 1.63 GiB | 30.41 | 141 (128) | 24.06 | 0.791 | 0.0023 | 0.0031 | - |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-Mobilint-ARIES) | W8A16 | 1.77 GiB | 26.68 | 342 (128) | 23.79 | 0.892 | 0.0017 | 0.0015 | - |
| [Raon-1-nano](https://huggingface.co/Xylolabs/Raon-1-nano-Mobilint-ARIES) | W8A16O16 | 1.45 GiB | 24.41 | 963 (128) | 21.75 | 0.891 | 0.0013 | 0.0044 | - |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W6A16 Had+GPTQ | 1.66 GiB | 24.01 | 421 (128) | 22.8 | 0.95 | 0.0313 | 0.0444 | - |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-Mobilint-ARIES) | W8A16 | 2.12 GiB | 22.47 | 101 (13) | 23.98 | 1.067 | 0.0043 | 0.0073 | - |
| [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) | W8A16 | 2.17 GiB | 21.19 | 862 (512) | - | - | 0.0033 | 0.0033 | 54.9% |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-Mobilint-ARIES) | W8A16 | 2.54 GiB | 20.20 | 207 (128) | 24.54 | 1.215 | 0.0067 | 0.0033 | - |
| [NVIDIA-Nemotron-3.5-Bolt-E2B](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-3.5-Bolt-E2B-Mobilint-ARIES) | W8A16; USB4 | 2.17 GiB | 18.89 | 343 (128) | 21.3 | 1.13 | 0.0040 | 0.0038 | - |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) | W8A16 | 3.03 GiB | 17.55 | 349 (128) | 24.79 | 1.411 | 0.0009 | 0.0015 | 62.2% |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-Mobilint-ARIES) | W8A16 | 3.00 GiB | 17.22 | 190 (13) | 24.65 | 1.432 | 0.0036 | 0.0046 | - |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W6A16 | 2.87 GiB | 17.06 | 656 (128) | 24.20 | 1.418 | 0.0107 | 0.0114 | 68.2% |
| [gpt-oss-20b](https://huggingface.co/Xylolabs/gpt-oss-20b-Mobilint-ARIES) | 6-bit experts, 8-bit rest; USB4 | 15.00 GiB | 14.57 | 1,650 (128) | 21.7 | 1.49 | 0.0159 | 0.0072 | - |
| [granite-4.2-3b](https://huggingface.co/Xylolabs/granite-4.2-3b-Mobilint-ARIES) | W8A16; USB4 | 3.21 GiB | 14.51 | 567 (128) | 22.2 | 1.53 | 0.0054 | 0.0039 | - |
| [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-Mobilint-ARIES) | 4-bit experts, 8-bit rest; USB4 | 15.75 GiB | 13.65 | 2,020 (128) | 20.17 | 1.475 | 0.0540 | 0.0337 | - |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W6A16 Had+GPTQ | 3.35 GiB | 13.45 | 788 (128) | 23.6 | 1.75 | 0.0203 | 0.0193 | - |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-Mobilint-ARIES) | W8A16 | 3.95 GiB | 12.95 | 253 (12) | - | - | 0.0016 | 0.0016 | - |
| [cellgemma-e4b](https://huggingface.co/Xylolabs/cellgemma-e4b-Mobilint-ARIES) | W8A16 | 4.44 GiB | 11.37 | 263 (12) | 24.14 | 2.123 | 0.0196 | 0.0099 | - |
| [gemma-4-E4B](https://huggingface.co/Xylolabs/gemma-4-E4B-Mobilint-ARIES) | W8A16 | 4.39 GiB | 11.37 | 2,080 (512) | - | - | 0.0103 | 0.0200 | 66.5% |
| [medgemma-2-E4B-it](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-Mobilint-ARIES) | W8A16 | 4.39 GiB | 11.36 | 2,074 (512) | 24.3 | 2.14 | 0.0032 | 0.0022 | - |
| [Qwen3-30B-A3B](https://huggingface.co/Xylolabs/Qwen3-30B-A3B-Mobilint-ARIES) | 4-bit experts, 6-bit rest; USB4 | 14.98 GiB | 10.89 | 3,200 (128) | 18.2 | 1.67 | 0.0397 | 0.0283 | - |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/Xylolabs/MiniCPM5-15B-A2.5B-Mobilint-ARIES) | 6-bit experts, 8-bit rest | 10.66 GiB | 10.69 | 11,280 (128) | 20.24 | 1.893 | 0.0070 | 0.0205 | - |
| [gemma-4-26B-A4B-it](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Mobilint-ARIES) | 6/4-bit experts, 6-bit rest; USB4 | 15.94 GiB | 10.14 | 2,710 (128) | 19.49 | 1.92 | 0.5023 | 0.3203 | - |
| [Qwen3.6-35B-A3B](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Mobilint-ARIES) | 4-bit experts, 15% in 2-bit, 6-bit rest; USB4 | 15.75 GiB | 10.07 | 11,400 (128) | 18.3 | 1.82 | 0.0256 | 0.0492 | - |
| [GLM-4.7-Flash](https://huggingface.co/Xylolabs/GLM-4.7-Flash-Mobilint-ARIES) | 4-bit experts, 6-bit rest; USB4 | 14.62 GiB | 9.50 | 2,420 (128) | 18.4 | 1.94 | 0.0308 | 0.0386 | - |
| [Mistral-7B-Instruct-v0.3](https://huggingface.co/Xylolabs/Mistral-7B-Instruct-v0.3-Mobilint-ARIES) | W8A16; USB4 | 6.67 GiB | 7.95 | 961 (128) | 23.3 | 2.93 | 0.0013 | 0.0008 | - |
| [Llama-3.1-8B-Instruct](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES) | W8A16 | 7.04 GiB | 7.94 | 677 (128) | 25.18 | 3.169 | 0.0009 | 0.0055 | 69.3% |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-Mobilint-ARIES) | W8A16; USB4 | 3.44 GiB | 7.86 | 937 (128) | 22.8 | 2.90 | 0.0111 | 0.0051 | - |
| [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) | W8A16 | 7.10 GiB | 7.85 | 674 (128) | 25.05 | 3.193 | 0.0019 | 0.0023 | 71.2% |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Mobilint-ARIES) | W8A16 | 7.43 GiB | 7.31 | 443 (12) | - | - | 0.0011 | 0.0014 | - |
| [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/Xylolabs/MiMo-V2.6-Distill-Qwen-9B-Mobilint-ARIES) | W8A16 | 7.43 GiB | 7.30 | 441 (12) | 25.00 | 3.424 | 0.0012 | 0.0024 | - |
| [granite-4.2-8b](https://huggingface.co/Xylolabs/granite-4.2-8b-Mobilint-ARIES) | W8A16 | 7.86 GiB | 6.96 | 912 (128) | 25.04 | 3.599 | 0.0077 | 0.0048 | - |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W6A16 Had+GPTQ; USB4 | 8.42 GiB | 5.98 | 2,220 (128) | 23.1 | 3.85 | 0.0962 | 0.1206 | - |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W8A16 | 11.18 GiB | 4.89 | 4,740 (512) | 25.2 | 5.16 | 0.0020 | 0.0019 | 72.4% |
| [Inkling-2-Mini](https://huggingface.co/Xylolabs/Inkling-2-Mini-Mobilint-ARIES) | 4/6-bit experts, 8-bit attention; USB4 | 15.11 GiB | 4.88 | 23,000 (128) | 17.51 | 3.59 | 0.0098 | 0.2589 | - |
| [loyal-6gb](https://huggingface.co/Xylolabs/loyal-6gb-Mobilint-ARIES) | W4 + W8 head; USB4 | 12.61 GiB | 3.82 | 3,174 (128) | 22.1 | 5.80 | 0.0061 | 0.0084 | - |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Mobilint-ARIES) | W4/W6, A16 | 14.64 GiB | 3.72 | 2,941 (128) | 25.03 | 6.721 | 0.0309 | 0.0183 | - |
| [Qwen3.8-27B](https://huggingface.co/Xylolabs/Qwen3.8-27B-Mobilint-ARIES) | W4/W6, A16 | 14.81 GiB | 3.60 | 3,120 (128) | 24.78 | 6.893 | 0.0209 | 0.0385 | - |
| [gemma-4-31B-it](https://huggingface.co/Xylolabs/gemma-4-31B-it-Mobilint-ARIES) | W4/W6, A16 | 15.63 GiB | 3.47 | 3,026 (128) | 25.04 | 7.208 | 0.0334 | 0.0403 | - |

`Nemotron-Labs-Cascade-3-30B-A3B` is scored over 512-token chunks (80 WikiText-2, 40 chat, 40 held-out; held-out KL 0.0446, mean 0.0441, top-1 91.23%). `gemma-4-31B-it` is scored inside a model turn (510 WikiText-2 tokens, 497 chat tokens; own answers 0.0397 over 2,577 tokens). `MiniCPM5-15B-A2.5B` reads the prompt one token at a time, so the first token takes 11 seconds; its speed is over 512 generated tokens. Rows marked USB4 ran in an ADT-Link UT4G dock (40 Gb/s) on an AMD Ryzen 9 9900X with firmware `1.2.9`, also over 512 generated tokens (`gemma-4-12B-it`: 382). Of these, `Qwen3.6-35B-A3B` reads the prompt one token at a time. `Inkling-2-Mini` was timed while another accelerator in the same PC was running; on the original's own answers to eight questions its KL is 0.0065. `GLM-4.7-Flash` is scored on 246 and 241 tokens. The dock also ran the 6-bit files of five models whose rows show 8 bits: `Llama-3.1-8B-Instruct` at 9.54 tokens/s with 23.1 W, `Qwen3-8B` at 9.42 with 23.1 W, `Qwen3.5-9B` at 8.83 with 22.9 W, `MiMo-V2.6-Distill-Qwen-9B` at 8.78 with 22.9 W and `granite-4.2-8b` at 8.50 with 23.1 W (424 generated tokens). An earlier `gpt-oss-20b` file ran at 15.51 tokens/s in a PCIe 4.0 x8 slot. `Muse-Glimmer-1.5-30B`, `Qwen3.8-27B`, `gemma-4-31B-it`, `Qwen3-8B`, `Llama-3.1-8B-Instruct` and `MiniCPM5-15B-A2.5B` ran on firmware `1.2.9`. Measured without a published pack: `skt/A.X-3.1-Light` (7.26B, 4-bit weights) at 14.70 tokens/s over 16 tokens.

## Vision and audio encoders

These files belong to the Gemma 4 repos above and run beside the text model. "Paired" is the text decode speed with the encoder loaded.

| Model | Input | Encode (ms) | Paired decode (tokens/s) |
| --- | --- | ---: | ---: |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | picture or audio | - | 6.19 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | picture, 64 tokens | 366.2 | 24.03 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | audio, 96 tokens | 309.5 | 24.03 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | picture, 64 tokens | 400.3 | 13.68 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | audio, 96 tokens | 310.0 | 13.53 |
| [medgemma-2-E4B-it](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-Mobilint-ARIES) | audio, 96 tokens | 299.7 | - |
| [medgemma-2-E4B-it](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-Mobilint-ARIES) | picture, 64 tokens | 390.5 | 11.46 |

## openpilot

43 `W8A16O16` `.mxqpack` (`onnx_pack_v1`) packs from 36 [commaai/openpilot](https://github.com/commaai/openpilot) checkpoints (27 driving, 16 driver monitoring), compiled from the unmodified multi-input ONNX graphs and measured on `/dev/aries0` (`mblt-open-compiler`, `mblt-open-runtime` and `aries-open-driver` before v0.1.1, firmware `1.2.8`, IOMMU `DMA`) on 2026-12-22, with 3 warm-up and 100 timed iterations. The split policies ran for 1,000 (Filet o Fish) or 5,000 iterations (the other six), in a second session. Dense convolutions and linear layers (`88.7%` to `99.8%` of MACs) run on the NPU; depthwise convolutions, elementwise activations, normalizations and N-D ops run on the host. The host takes 50% to 80% of the frame in 18 of the 43 packs, and the NPU calls take most of it in the other 25. `FPS` is 1000 / mean frame time and `Med` the median; `NPU Call` includes per-row activation quantization and PCIe transfers on the host, `Wait` is the time blocked on the device, and `NPU Call + Host` is the mean frame time. `EV6 Cos` is the mean cosine against ONNX Runtime FP32 over 30 real Kia EV6 frames, run on the card. All packs were compiled in the `global8` mode. Power is card power sampled at 10 Hz and averaged over the timed run without its first second. Published in [Xylolabs/openpilot-Mobilint-ARIES](https://huggingface.co/Xylolabs/openpilot-Mobilint-ARIES).

| Model | Task | DDR (MiB) | NPU SG | NPU MACs | FPS | Med (ms) | NPU Call / Wait (ms) | Host (ms) | EV6 Cos | Power (W) | J/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scarab (`2026-12-14`) | Driving | 89.7 | 106 | 95.5% | 7.81 | 128.39 | 26.53 / 13.76 | 101.51 | 0.9990 | 16.73 | 2.142 |
| Cheddar (`2026-11-17`) | Driving | 89.7 | 106 | 95.5% | 7.68 | 130.37 | 26.98 / 13.89 | 103.24 | 0.9992 | 16.74 | 2.180 |
| v0.11.2 (`65a08adc`, CD210 combined export) | Driving | 69.1 | 119 | 94.9% | 7.97 | 125.08 | 24.80 / 12.61 | 100.72 | 0.9951 | 16.70 | 2.096 |
| cd210 Policy (`v0.11.0 / v0.11.1`) | Driving | 18.5 | 22 | 99.8% | 352.01 | 2.83 | 1.56 / 0.97 | 1.28 | 0.9992 | 17.20 | 0.049 |
| cd210 Vision (`v0.11.0 / v0.11.1`) | Driving | 51.2 | 97 | 94.7% | 9.68 | 103.28 | 22.90 / 11.56 | 80.46 | 0.9969 | 16.68 | 1.724 |
| Falcon Punch (`v0.8.16`) | Driving | 60.1 | 149 | 91.7% | 6.92 | 144.32 | 72.47 / 36.35 | 71.96 | 0.9901 | 16.73 | 2.416 |
| Crumbly Cheddar (`v1.0`; also Springbock's small model) | Driving | 89.7 | 106 | 95.5% | 7.68 | 130.09 | 26.48 / 13.76 | 103.72 | 0.9990 | 16.72 | 2.177 |
| Smoked Cheddar (`master`) | Driving | 89.7 | 106 | 95.5% | 7.95 | 125.20 | 26.33 / 13.76 | 99.47 | 0.9990 | 16.71 | 2.102 |
| Rebellious Hope (`master`) | Driving | 116.5 | 111 | 95.9% | 8.19 | 122.03 | 28.55 / 14.64 | 93.49 | 0.9998 | 16.76 | 2.045 |
| Rebel Legion (`master`) | Driving | 116.5 | 111 | 95.9% | 8.62 | 115.86 | 27.33 / 14.41 | 88.61 | 0.9995 | 16.81 | 1.949 |
| POP Vision (`master`) | Driving | 51.2 | 97 | 94.7% | 9.70 | 103.03 | 22.84 / 11.56 | 80.23 | 0.9969 | 16.65 | 1.716 |
| POP Policy (`master`) | Driving | 18.5 | 22 | 99.8% | 348.53 | 2.86 | 1.57 / 0.97 | 1.29 | 0.9978 | 17.50 | 0.050 |
| Dark Souls 2 Vision (`v0.10.3`) | Driving | 51.2 | 97 | 94.7% | 9.74 | 103.54 | 23.41 / 11.69 | 79.26 | 0.9969 | 16.73 | 1.718 |
| Dark Souls 2 Policy (`v0.10.3`) | Driving | 18.5 | 22 | 99.8% | 355.69 | 2.77 | 1.57 / 0.97 | 1.24 | 0.9997 | 17.63 | 0.050 |
| The Cool Peoples Model Vision (`v0.10.1 / v0.10.2`) | Driving | 51.2 | 97 | 94.7% | 9.35 | 106.87 | 23.84 / 11.77 | 83.13 | 0.9964 | 16.71 | 1.787 |
| The Cool Peoples Model Policy (`v0.10.1 / v0.10.2`) | Driving | 18.5 | 22 | 99.8% | 354.53 | 2.78 | 1.58 / 0.97 | 1.24 | 0.9997 | 17.51 | 0.049 |
| Steam Powered Vision (`v0.10.0`) | Driving | 51.2 | 97 | 94.7% | 9.84 | 101.42 | 22.91 / 11.58 | 78.73 | 0.9971 | 16.70 | 1.698 |
| Steam Powered Policy (`v0.10.0`) | Driving | 15.7 | 18 | 99.7% | 410.76 | 2.41 | 1.28 / 0.78 | 1.16 | 0.9997 | 17.52 | 0.043 |
| Space Lab 2 Vision (`master`) | Driving | 51.2 | 97 | 94.7% | 9.54 | 104.68 | 23.82 / 11.75 | 81.03 | 0.9954 | 16.65 | 1.746 |
| Space Lab 2 Policy (`master`) | Driving | 19.3 | 28 | 99.7% | 347.37 | 2.88 | 1.72 / 1.07 | 1.16 | 0.9997 | 17.52 | 0.050 |
| Filet o Fish Vision (`v0.9.8 / v0.9.9`) | Driving | 37.8 | 67 | 94.6% | 13.82 | 72.27 | 22.39 / 10.91 | 49.96 | 0.9973 | 16.76 | 1.212 |
| Filet o Fish Policy (`v0.9.8 / v0.9.9`) | Driving | 21.6 | 52 | 99.7% | 225.83 | 4.39 | 2.54 / 1.50 | 1.89 | 0.9991 | 17.17 | 0.076 |
| North Dakota (`v0.9.7`) | Driving | 59.3 | 119 | 94.9% | 12.71 | 78.54 | 25.03 / 12.47 | 53.66 | 0.9979 | 16.70 | 1.314 |
| Certified Herbalist (`v0.9.6`) | Driving | 56.6 | 120 | 94.9% | 12.12 | 82.42 | 24.12 / 12.21 | 58.37 | 0.9990 | 16.76 | 1.383 |
| Farmville (`v0.9.5`) | Driving | 59.9 | 118 | 94.9% | 11.54 | 88.09 | 24.66 / 12.36 | 61.99 | 0.9991 | 16.74 | 1.451 |
| Moonrise (`v0.9.4`) | Driving | 59.0 | 158 | 91.7% | 6.83 | 145.33 | 73.53 / 36.73 | 72.95 | 0.9987 | 16.74 | 2.451 |
| Hot Coffee (`v0.9.3`) | Driving | 57.1 | 153 | 91.7% | 6.97 | 143.41 | 72.34 / 36.34 | 71.16 | 0.9995 | 16.75 | 2.404 |
| Super Leicht 2 (`v1.0`) | DM | 13.8 | 84 | 97.1% | 12.99 | 76.92 | 40.09 / 18.13 | 36.89 | 0.9993 | 16.82 | 1.295 |
| Super Leicht (`v0.11.2`) | DM | 13.8 | 84 | 97.1% | 13.02 | 76.80 | 40.10 / 18.15 | 36.74 | 0.9997 | 16.78 | 1.289 |
| v0.11.1 (`3e7b31df`) | DM | 13.3 | 84 | 97.1% | 12.21 | 81.77 | 41.35 / 18.44 | 40.55 | 0.9993 | 16.77 | 1.374 |
| Sleep Shadow Mode | DM | 13.3 | 84 | 97.1% | 12.38 | 81.62 | 41.06 / 18.38 | 39.68 | 0.9993 | 16.80 | 1.357 |
| Lancia Delta HF Integrale | DM | 12.7 | 76 | 97.1% | 12.19 | 81.69 | 41.20 / 18.26 | 40.86 | 0.9996 | 16.97 | 1.393 |
| Le Mans GT3 (`v0.11.0`) | DM | 12.7 | 76 | 97.1% | 13.06 | 76.52 | 39.68 / 18.04 | 36.90 | 0.9992 | 16.80 | 1.286 |
| Ford GT Le Mans | DM | 12.7 | 76 | 97.1% | 13.06 | 76.47 | 39.64 / 18.00 | 36.91 | 0.9981 | 16.47 | 1.261 |
| Ford GT | DM | 12.7 | 76 | 97.1% | 13.46 | 74.22 | 39.77 / 18.02 | 34.54 | 0.9982 | 16.74 | 1.244 |
| v0.8.2 (`d70becde`) | DM | 6.8 | 40 | 88.7% | 14.46 | 69.13 | 46.16 / 22.96 | 23.00 | 1.0000 | 16.86 | 1.167 |
| Zoom Zoom (`master`) | DM | 13.3 | 84 | 97.1% | 12.02 | 82.81 | 41.59 / 18.43 | 41.64 | 0.9993 | 16.76 | 1.395 |
| v0.10.2 / v0.10.3 (`v0.10.2 / v0.10.3`) | DM | 12.7 | 76 | 97.1% | 13.13 | 74.18 | 40.28 / 18.13 | 35.86 | 0.9985 | 16.80 | 1.279 |
| Medium Fanta (`v0.10.1`) | DM | 15.1 | 110 | 97.1% | 13.30 | 75.11 | 40.94 / 18.56 | 34.23 | 0.9987 | 16.81 | 1.264 |
| Large Donut (`master`) | DM | 15.1 | 110 | 97.1% | 12.26 | 81.48 | 42.33 / 18.84 | 39.27 | 0.9983 | 16.80 | 1.371 |
| v0.9.8 / v0.10.0 (`v0.9.8 / v0.9.9 / v0.10.0`) | DM | 15.1 | 111 | 97.1% | 12.69 | 79.92 | 41.87 / 18.76 | 36.93 | 0.9957 | 16.78 | 1.322 |
| v0.9.7 (`v0.9.7`) | DM | 15.5 | 113 | 91.7% | 5.49 | 181.94 | 126.13 / 63.70 | 55.92 | 0.9904 | 16.81 | 3.061 |
| Quarter Pounder Deluxe (`v0.9.6`) | DM | 15.5 | 113 | 91.7% | 5.27 | 191.62 | 128.53 / 64.51 | 61.29 | 0.9906 | 16.79 | 3.187 |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
