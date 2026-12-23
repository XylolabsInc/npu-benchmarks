# Mobilint MLA100 (ARIES)

Measurements on a Mobilint MLA100 card (PCIe 4.0 x8 at 16 GT/s, ARIES NPU, 2 clusters / 8 local cores + 2 global cores, 16 GiB LPDDR4X across 4 x 4 GiB banks, 1,250 MHz NPU / 1,000 MHz NoC active clocks, firmware `1.2.8`; host: AMD Ryzen 5 9600X 6C/12T, AMD B850, 64 GB [2x32 GB] DDR5-5200, 2 TB NVMe SSD PCIe 5.0 x4 at 32 GT/s, Ubuntu 26.04.1 LTS / Linux `7.0.0-48-generic`, IOMMU `DMA`) using our open Linux kernel driver ([aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), `1.15.0`, before v0.1.0), pure-Rust runtime ([aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), builds before v0.1.0, including development builds of 2026-12-15 and 2026-12-16), and open-source compiler ([aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), `mxcc` v4, before v0.1.0).

[aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) · [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) · [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) · [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) · [openpilot](https://huggingface.co/Xylolabs/openpilot-Mobilint-ARIES) · [medgemma-2-E4B-it](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-Mobilint-ARIES) · [cellgemma-e4b](https://huggingface.co/Xylolabs/cellgemma-e4b-Mobilint-ARIES) · [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES) · [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-Mobilint-ARIES) · [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-Mobilint-ARIES) · [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Mobilint-ARIES) · [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/Xylolabs/MiMo-V2.6-Distill-Qwen-9B-Mobilint-ARIES) · [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-Mobilint-ARIES) · [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-Mobilint-ARIES) · [kanana-2-1.3b-instruct](https://huggingface.co/Xylolabs/kanana-2-1.3b-instruct-Mobilint-ARIES) · [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-Mobilint-ARIES) · [granite-4.2-8b](https://huggingface.co/Xylolabs/granite-4.2-8b-Mobilint-ARIES) · [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-Mobilint-ARIES) · [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-Mobilint-ARIES) · [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-Mobilint-ARIES) · [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-Mobilint-ARIES) · [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) · [E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) · [E4B](https://huggingface.co/Xylolabs/gemma-4-E4B-Mobilint-ARIES) · [E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) · [12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) · [12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) · [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) · [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) · [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) · [Llama-3.2-1B](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) · [Llama-3.2-3B](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) · [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES) · [Open-stack CSV](../data/mobilint-mla100.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/mobilint-mla100-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/mobilint-mla100-summary-light.png">
  <img alt="Mobilint MLA100 LLM decode throughput and card energy for models built with mxcc" src="../assets/charts/mobilint-mla100-summary-light.png" width="100%">
</picture>

## `mxcc`-compiled LLM (`skt/A.X-3.1-Light`, `aries-open-compiler`)

Full 32-layer `skt/A.X-3.1-Light` (7.26B, MHA 32/32, `hidden_size = 4096`, `intermediate_size = 10880`, `vocab_size = 102400`) compiled from Hugging Face weights by our open compiler (`mxcc`) across all 4 DDR banks and executed directly on `/dev/aries0` (`aries-open-driver` before v0.1.0, firmware `1.2.8`, AVX-512 host ops, batch 1, greedy, MTP off). All 7 linear projections per layer and LM-head shards run on the NPU; RMSNorm, RoPE, SwiGLU, and cached attention run on the host.

| Quantization arm | Prompt | Resident DDR (MiB) | Load (s) | Decode (tokens/s) | Total / NPU / Host (ms/tok) | Verification |
| --- | --- | ---: | ---: | ---: | --- | --- |
| W4A8 + W8 head, 4-core fused + `--mmap-imem` (`516` subgraphs) | KO / EN chat (16 out) | 3,497.31 | 3.51 | 14.70 / 14.69 | 68.05 / 66.93 / 1.12 (68.08 / 66.90 / 1.18) | Coherent KO/EN; bit-identical vs 2-core and 8-core fused |
| W4A8 + W8 head, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | KO / EN chat (16 out) | 3,521.31 | 3.44 | 14.51 / 14.46 | 68.93 / 67.30 / 1.63 (69.18 / 67.44 / 1.74) | Coherent KO/EN; bit-identical vs 2-core and 4-core fused |
| W4A8 + W8 head, 2-core fused + `--mmap-imem` (`258` subgraphs) | KO / EN chat (16 out) | 3,489.31 | 4.05 | 14.08 / 14.07 | 71.00 / 69.86 / 1.14 (71.05 / 69.87 / 1.18) | Coherent KO/EN; bit-identical vs 4-core and 8-core fused |
| W4A8 + W8 head, 1-core `--parallel-qkv` (`225` subgraphs) | EN / KO chat (16 out) | 3,483.25 | 4.28 | 11.87 / 11.84 | 84.27 / 81.66 / 2.61 (84.47 / 81.73 / 2.74) | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W8A8, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | EN / KO chat (9 / 16 out) | 6,593.31 | 6.51 | 8.37 / 8.36 | 119.48 / 117.87 / 1.60 (119.60 / 117.94 / 1.67) | Clean EOS on EN chat (`Seoul.`); Layer-0 7/7 bit-exact |
| W8A8, 1-core (`225` subgraphs) | EN / KO (16 out) | 6,546.94 | 9.30 | 6.56 / 6.54 | 152.37 / 149.42 / 2.95 (152.97 / 149.46 / 3.51) | Answers `Seoul.` on capital prompt; Layer-0 7/7 bit-exact |

All 17 `mxcc` DMA and INT8/W4 GEMM micro-probes (`64x64` through `10880x4096` and `4096x10880`) passed bit-exact against simulation on firmware `1.2.8` (`max_err = 0`, `cos = 1.000000`, `77.01 ms` total), alongside all 14 real Layer-0 W4A8 (`40.03 ms`) and W8A8 (`73.17 ms`) weight projections.

## `mxcc`-compiled Gemma 4 text decoders

W8A16, W4A16 mixed, W8A8, and W4A8 text decoders for `google/gemma-4-E2B` / `E2B-it` (35L), `google/gemma-4-E4B-it` (42L), and `google/gemma-4-12B` / `12B-it` (48L) compiled from Hugging Face BF16 weights with `aries-open-compiler` before v0.1.0 (Global8 overlapped batched prefill `M=64`/`M=128` across all 8 cores, plus legacy 4-core `Single` builds) and run directly on `/dev/aries0` with `aries-open-runtime` and `aries-open-driver`, both before v0.1.0 (batch 1 greedy, MTP off, end-to-end decode including host time and excluding weight load; card power is 10 Hz `hwmon` over decode without its first second). A dash in the power columns means the run has no decode-only average. Quality reports live 256-token WikiText-2/Chat KL and Top-1 vs HF FP32 (Global8 bundles, byte-identical to CPU reference) or 2,048-token WikiText-2 KL and Top-1 vs BF16 (`*`, 4-core bundles), zero-shot MMLU-1000 on the pinned 1,000-question stratified `cais/mmlu` test subset with BF16 retention %, and live `8/8` EN/KO/math/code checks on instruction-tuned models.

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp50`/`pp54` or `pp128`/`pp512`) | Decode (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | Wiki KL / Top-1 | Chat KL / Top-1 | MMLU-1000 (`% BF16`) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | :---: |
| [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`00524f8ce128`) | 2,218.38 | 4.40 | `pp128` 210.5 ms / `pp512` 995.8 ms | 21.21 (`tg32`) | 42.16 / 4.97 | - | - | `0.0172` / `94.53%` | `0.0151` / `94.53%` | `52.60%` (`96.7%` of `54.40%`) | - (base) |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A16 Global8 `M=64` (`da7028950ba9`) | 2,218.38 | 4.55 | `pp128` 211.1 ms / `pp512` 988.6 ms | 21.19 (`tg32`) | 42.21 / 4.98 | - | - | `0.0171` / `97.27%` | `0.0425` / `95.70%` | `57.50%` (`100.7%` of `57.10%`) | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A16 4-core (`bed7be88ae0f`) | 2,226.62 | 3.80 | 2,476.2 ms (`20.2 tok/s`) | 16.88 (`tg128`) | 54.08 / 5.16 | - | - | `0.0154` / `95.36%`* | - | - | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A8 4-core (`19a2ed1dcea1`) | 2,220.81 | 2.75 | 2,452.7 ms (`20.4 tok/s`) | 17.21 (`tg128`) | 52.29 / 5.80 | - | - | `0.0291` / `92.48%`* | - | - | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W4A8 mixed 4-core (`ddd6cc4dedcf`) | 1,661.56 | 2.85 | 1,930.1 ms (`25.9 tok/s`) | 19.88 (`tg128`) | 43.43 / 6.88 | - | - | `0.2201` / `81.59%`* | - | - | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W8A16 4-core (`855195cc3836`) | 4,495.88 | 6.02 | 4,451.8 ms (`11.2 tok/s`) | 9.53 (`tg128`) | 97.57 / 7.33 | 22.87 | 2.400 | `0.0087` / `95.31%` (`0.0108` / `96.34%`*) | `0.0155` / `94.92%` | - | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W8A8 4-core (`93d2065d7180`) | 4,484.81 | 3.88 | 4,364.9 ms (`11.5 tok/s`) | 9.71 (`tg128`) | 94.29 / 8.75 | - | - | `0.0505` / `92.38%`* | - | - | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W4A8 mixed 4-core (`55bf8c3c3ae8`) | 3,282.31 | 3.69 | 3,335.4 ms (`15.0 tok/s`) | 12.32 (`tg128`) | 73.97 / 7.23 | - | - | `0.1778` / `83.30%`* | - | - | 8/8 |
| [medgemma-2-E4B-it](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-Mobilint-ARIES) | W8A16 Global8 `M=64` (`b12a1e214dd9`) | 4,496.88 | 7.65 | `pp128` 505.3 ms / `pp512` 2,073.9 ms | 11.36 (`tg128`) | 81.10 / 6.90 | 24.30 | 2.139 | `0.0032` / `98.83%` | `0.0022` / `98.83%` | - | 8/8 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W8A16 Global8 `M=128` (`e38b507716fd`) | 11,451.56 | 19.69 | `pp128` 1,401.0 ms / `pp512` 4,735.4 ms | 4.89 (`tg32`) | 194.09 / 10.37 | 25.24 | 5.161 | `0.0020` / `98.83%` | `0.0019` / `98.44%` | `72.40%` (`100.0%` of `72.40%`) | - (base) |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W4A16 mixed Global8 `M=128` (`fd62c579cd65`) | 8,976.56 | 13.70 | `pp128` 1,360.2 ms / `pp512` 4,579.9 ms | 6.13 (`tg32`) | 153.59 / 9.60 | 25.01 | 4.081 | `0.0521` / `94.92%` | `0.0831` / `88.28%` | `70.50%` (`97.4%` of `72.40%`) | - (base) |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W8A16 Global8 `M=128` (`7ce04a619b46`) | 11,451.56 | 19.54 | `pp128` 1,391.5 ms / `pp512` 4,741.7 ms | 4.89 (`tg32`) | 194.14 / 10.15 | 25.11 | 5.129 | `0.0662` / `93.36%` | `0.0319` / `93.36%` | `71.10%` (`100.3%` of `70.90%`) | 8/8 |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W4A16 mixed Global8 `M=128` (`e5a8b9ec20a4`) | 9,876.56 | 16.01 | `pp128` 1,402.1 ms / `pp512` 4,688.5 ms | 5.63 (`tg32`) | 168.11 / 9.65 | 25.19 | 4.478 | `0.2272` / `84.38%` | `0.1889` / `87.11%` | `68.40%` (`96.5%` of `70.90%`) | 8/8 |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W8A8 4-core (`1a840469b3a7`) | 11,419.56 | 4.89 | 10,860.0 ms (`5.0 tok/s`) | 4.44 (`tg128`) | 207.97 / 17.15 | - | - | `0.5007` / `79.64%`* | - | - | 8/8 |

`*` Measured over 2,048 WikiText-2 tokens (`4 x 512` chunks) vs BF16. All MMLU-1000 results ran directly on MLA100 silicon (`aries-rt pack-llm --mmlu-eval`).

## `mxcc`-compiled 2026 edge LLMs (`Qwen3.5`, `MiniCPM5`, and `kanana-2`, Global8 `M=64`)

W8A16 Global8 text decoders for `Qwen/Qwen3.5-0.8B` (24L hybrid GDN: 18 GDN + 6 gated attention), `openbmb/MiniCPM5-1B` (24L Llama-family with muP scaling), and `Qwen/Qwen3.5-2B` (24L hybrid GDN) compiled from Hugging Face BF16 weights with `aries-open-compiler` (`--o16-out-headroom 4`, MSE W8A16/O16, MXQP v2 `a16_s8s8_v1` + `batched_gemm_v1`) and run directly on `/dev/aries0` with `aries-open-runtime` (`aries-open-driver` before v0.1.1, IOMMU `DMA`, batch 1 greedy `tg128`, MTP off; card power is 10 Hz `hwmon` over decode without its first second). A dash in the power columns means the run has no decode-only average. Live silicon logits matched CPU reference bit for bit (`0 ULP`) on both `decode1` and `wiki256`.

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp128` / `pp512`) | Decode `tg128` (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | Wiki KL / Top-1 | Chat KL / Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`10fad65edb96`) | 734.75 | 1.55 | `pp128` 275.2 ms / `pp512` 1,059.5 ms | 52.31 | 14.85 / 4.26 | - | - | `0.0017` / `96.88%` | `0.0024` / `96.88%` |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`ffcce0ebd342`) | 857.12 | 1.51 | `pp128` 78.6 ms / `pp512` 324.1 ms | 51.94 | 16.62 / 2.64 | - | - | `0.0029` / `94.53%` | `0.0044` / `96.09%` |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`9c0f036fbaf7`) | 1,813.69 | 3.30 | `pp128` 341.8 ms / `pp512` 1,358.6 ms | 26.68 | 32.61 / 4.87 | 23.79 | 0.892 | `0.0017` / `95.70%` | `0.0015` / `96.48%` |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`d27519738ea5`) | 4,047.50 | 6.04 | `pp12` 252.6 ms / `pp21` 267.7 ms | 12.95 | 70.56 / 6.66 | - | - | `0.0016` / `97.66%` | `0.0016` / `98.44%` |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-Mobilint-ARIES) | W4A16 mixed-W8 Had+GPTQ Global8 `M=64` (`11739de26815`) | 3,015.00 | 4.88 | `pp128` 554.6 ms / `pp512` 2,217.6 ms | 16.35 | 53.62 / 7.55 | 24.03 | 1.470 | `0.0437` / `92.58%` | `0.0604` / `89.06%` |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`a319d038bd83`) | 7,610.56 | 14.74 | `pp12` 442.7 ms / `pp21` 475.5 ms | 7.31 | 129.14 / 7.69 | - | - | `0.0011` / `96.88%` | `0.0014` / `99.22%` |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-Mobilint-ARIES) | W4A16 mixed-W8 Had+GPTQ Global8 `M=64` (`8cc7d670d9ff`) | 5,622.56 | 11.03 | `pp128` 807.1 ms / `pp512` 3,180.2 ms | 9.55 | 96.64 / 8.12 | 24.71 | 2.589 | `0.0299` / `92.58%` | `0.0397` / `92.58%` |
| [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/Xylolabs/MiMo-V2.6-Distill-Qwen-9B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`80ddabee6ce8`) | 7,610.56 | 14.30 | `pp12` 441.2 ms / `pp21` 467.1 ms | 7.30 | 129.13 / 7.81 | 25.00 | 3.424 | `0.0012` / `98.05%` | `0.0024` / `96.88%` |
| [cellgemma-e4b](https://huggingface.co/Xylolabs/cellgemma-e4b-Mobilint-ARIES) | W8A16 Global8 `M=64` (`6a0acc3b403d`) | 4,546.25 | 8.57 | `pp12` 262.6 ms / `pp21` 271.2 ms | 11.37 | 81.85 / 6.09 | 24.14 | 2.123 | `0.0196` / `94.53%` | `0.0099` / `94.92%` |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`258ea2808a4f`) | 2,174.69 | 2.95 | `pp13` 101.3 ms / `pp19` 100.3 ms | 22.47 | 40.42 / 4.09 | 23.98 | 1.067 | `0.0043` / `95.31%` | `0.0073` / `95.70%` |
| [kanana-2-1.3b-instruct](https://huggingface.co/Xylolabs/kanana-2-1.3b-instruct-Mobilint-ARIES) | W8A16 Global8 `M=64` (`b11817c7e871`) | 1,257.88 | 1.54 | `pp13` 67.9 ms / `pp19` 69.4 ms | 35.80 | 24.22 / 3.72 | - | - | `0.0055` / `96.09%` | `0.0047` / `97.66%` |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-Mobilint-ARIES) | W8A16 Global8 `M=64` (`b49e86ab7241`) | 3,069.31 | 4.00 | `pp13` 190.3 ms / `pp19` 188.7 ms | 17.22 | 54.22 / 3.86 | 24.65 | 1.432 | `0.0036` / `97.66%` | `0.0046` / `96.48%` |
| [granite-4.2-8b](https://huggingface.co/Xylolabs/granite-4.2-8b-Mobilint-ARIES) | W8A16 Global8 `M=64` (`31dd708f3153`) | 8,050.25 | 14.09 | `pp128` 911.7 ms / `pp512` 3,617.0 ms | 6.96 | 137.18 / 6.53 | 25.04 | 3.599 | `0.0077` / `97.66%` | `0.0048` / `98.83%` |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`9a2b38d39a30`) | 1,668.50 | 2.35 | `pp128` 140.8 ms / `pp512` 589.9 ms | 30.41 | 30.11 / 2.77 | 24.06 | 0.791 | `0.0023` / `97.27%` | `0.0031` / `96.48%` |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-Mobilint-ARIES) | W8A16 Global8 `M=64` (`662d6abb9b74`) | 1,130.62 | 1.83 | `pp128` 105.3 ms / `pp512` 392.7 ms | 45.22 | 20.34 / 1.77 | - | - | `0.0026` / `97.27%` | `0.0035` / `98.44%` |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-Mobilint-ARIES) | W8A16 Global8 `M=64` (`951ad50c3324`) | 1,130.62 | 1.69 | `pp128` 98.5 ms / `pp512` 373.8 ms | 45.34 | 20.37 / 1.68 | - | - | `0.0073` / `96.48%` | `0.0026` / `97.27%` |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`34fd75c41b08`) | 2,599.62 | 3.40 | `pp128` 207.3 ms / `pp512` 829.4 ms | 20.20 | 46.27 / 3.24 | 24.54 | 1.215 | `0.0067` / `95.31%` | `0.0033` / `98.05%` |

Both `kanana-2` models are distributed under Kakao's Kanana Open License (development and own services only; commercial distribution embedded on third-party devices requires a separate license from Kakao Corp.), and the four Liquid AI models are distributed under the LFM Open License v1.0 (commercial use at or above $10M annual revenue requires a separate license from Liquid AI, Inc.). `medgemma-2-E4B-it` also ships a Global8 `M=64` 12-layer Conformer audio sidecar (`437a1818b259`, `313.22 MB`, `299.7 ms` live audio encode, `14.23 tok/s` downstream decode, `0-ULP` parity and `13/13` verbatim ASR).

## `mxcc`-compiled Qwen3 decoders

W8A16, W8A8, and W4A16 mixed decoders for `Qwen/Qwen3-1.7B` (28L), `Qwen/Qwen3-4B` (36L), and `Qwen/Qwen3-8B` (36L) compiled from Hugging Face BF16 weights with `aries-open-compiler` before v0.1.0 (MXQP v2 `a16_s8s8_v1` for W8A16/W4A16, `hadamard_block_v1` for W8A8/W4A16; 0 `mxcc validate` errors/warnings) and run directly on `/dev/aries0` with `aries-open-runtime` and `aries-open-driver`, both before v0.1.0 (parallel `Single`-mode local cores across 4 DDR banks, batch 1 greedy `tg128`, MTP off; card power is 10 Hz `hwmon` over decode without its first second). A dash in the power columns means the run has no decode-only average.

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp51`) | Decode `tg128` (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | WikiText-2 KL (Top-1) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`4227286d786b`) | 1,661.94 | 2.43 | `pp12` 71.1 ms / `pp21` 73.6 ms | 29.69 | 30.37 / 3.31 | 23.92 | 0.806 | `0.0146` (`97.66%`, 256-tok) | 0-ULP |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W8A16 8-core (`58672707a4ea`) | 1,699.31 | 1.90 | 1,707.4 ms (`29.9 tok/s`) | 24.73 | 37.27 / 3.16 | - | - | `0.0086` (`96.14%`) | 8/8 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W8A8 4-core (`1de75323f467`) | 1,670.81 | 1.18 | 1,639.5 ms (`31.1 tok/s`) | 25.37 | 35.95 / 3.47 | - | - | `0.0208` (`91.55%`) | 8/8 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W4A16 mixed 8-core (`faafd0505ddd`) | 1,315.31 | 1.83 | 1,373.9 ms (`37.1 tok/s`) | 27.99 | 31.90 / 3.83 | 21.97 | 0.785 | `0.0962` (`87.99%`) | 8/8 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W8A16 4-core (`02bf9cc4bcad`) | 3,883.19 | 4.11 | 3,867.7 ms (`13.2 tok/s`) | 11.40 | 78.82 / 8.93 | - | - | `0.0023` (`98.00%`) | 8/8 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W8A8 4-core (`c2abeb9930f9`) | 3,874.06 | 2.48 | 3,723.5 ms (`13.7 tok/s`) | 11.72 | 76.42 / 8.90 | - | - | `0.0341` (`89.50%`) | 8/8 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W4A16 mixed 8-core (`d655ebe85600`) | 2,927.31 | 3.27 | 3,027.9 ms (`16.8 tok/s`) | 13.92 | 63.06 / 8.77 | 22.61 | 1.624 | `0.1028` (`88.13%`) | 8/8 |
| [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) | W8A16 4-core (`0bc9b6773161`) | 7,264.81 | 7.32 | 6,647.4 ms (`7.7 tok/s`) | 6.88 | 136.24 / 9.08 | - | - | `0.0013` (`98.73%`) | 8/8 |
| [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) | W8A8 4-core (`f5ac31f8ec18`) | 7,264.56 | 5.07 | 6,508.9 ms (`7.8 tok/s`) | 7.02 | 133.40 / 9.11 | - | - | `0.0275` (`89.89%`) | 8/8 |

## `mxcc`-compiled Llama 3 decoders

W8A16 and W8A8 decoders for `meta-llama/Llama-3.2-1B-Instruct` (16L), `meta-llama/Llama-3.2-3B-Instruct` (28L), and `meta-llama/Llama-3.1-8B-Instruct` (32L) compiled from Hugging Face BF16 weights with `aries-open-compiler` before v0.1.0 (MXQP v2 `a16_s8s8_v1` + `hadamard_block_v1` for W8A16, `hadamard_block_v1` for W8A8; 0 `mxcc validate` errors/warnings) and run directly on `/dev/aries0` with `aries-open-runtime` and `aries-open-driver`, both before v0.1.0 (parallel `Single`-mode local cores across 4 DDR banks, batch 1 greedy `tg128`, MTP off, runtime default chat date `17 Dec 2026`; card power is 10 Hz `hwmon` over decode without its first second). A dash in the power columns means the run has no decode-only average.

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp74`) | Decode `tg128` (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | WikiText-2 KL (Top-1) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) | W8A16 8-core (`57526935e232`) | 1,212.56 | 1.43 | 1,637.2 ms (`45.2 tok/s`) | 35.09 | 26.03 / 2.47 | 22.99 | 0.655 | `0.0014` (`97.85%`) | 7/8 (= FP32) |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) | W8A8 4-core (`8d3ea2427d25`) | 1,196.31 | 0.97 | 1,569.6 ms (`47.1 tok/s`) | 36.88 | 24.63 / 2.48 | - | - | `0.0134` (`92.14%`) | 8/8 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) | W8A16 Global8 `M=64` (`ca27c62538ad`) | 3,099.44 | 4.85 | `pp13` 183.3 ms / `pp19` 181.5 ms | 17.64 | 54.10 / 2.59 | - | - | `0.0292` (`93.36%`, 256-tok) | 0-ULP |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) | W8A16 4-core (`d71228fd61b9`) | 3,093.81 | 2.89 | 4,292.4 ms (`17.2 tok/s`) | 14.55 | 62.39 / 6.34 | - | - | `0.0009` (`98.58%`) | 8/8 |

## `mxcc`-compiled `openpilot` driving and driver monitoring

43 `W8A16O16` `.mxqpack` (`onnx_pack_v1`) packs from 36 [commaai/openpilot](https://github.com/commaai/openpilot) checkpoints (27 driving, 16 driver monitoring), compiled from the unmodified multi-input ONNX graphs and measured on `/dev/aries0` (`aries-open-compiler`, `aries-open-runtime` and `aries-open-driver` before v0.1.1, firmware `1.2.8`, IOMMU `DMA`) on 2026-12-22, with 3 warm-up and 100 timed iterations. The split policies are much faster, so they ran longer to give the power sensor time: 1,000 for Filet o Fish and 5,000 for the other six, in a second session. Dense convolutions and linear layers (`88.7%` to `99.8%` of MACs) run as resident GEMM subgraphs on the NPU; depthwise convolutions, elementwise activations, normalizations and N-D ops run on the host. The host takes 50% to 80% of the frame in 18 of the 43 packs, and the NPU calls take most of it in the other 25. `FPS` is 1000 / mean frame time and `Med` the median; `NPU Call` includes per-row activation quantization and PCIe transfers on the host, `Wait` is the time blocked on the device, and `NPU Call + Host` is the mean frame time. NPU time follows the number of 64-row GEMM dispatches (about 48 µs each), which is why Falcon Punch, Moonrise, Hot Coffee, DM v0.9.7 and Quarter Pounder Deluxe, with their full-resolution early convs, are the slow rows. `EV6 Cos` is the mean cosine against ONNX Runtime FP32 over 30 real Kia EV6 frames, run on the card. 36 packs were rebuilt with real-frame calibration, which raised the split vision packs from 0.64-0.98 to 0.995-0.997 and driver monitoring from 0.80-0.99 to 0.990-1.000; the first-release figures are in the model repo's BENCHMARKS. `global8` is the requested mode; 73-97 % of the NPU dispatches in each convolution model run single-core after the per-layer step-down; power is card power sampled at 10 Hz and averaged over the timed run without its first second. Published in [Xylolabs/openpilot-Mobilint-ARIES](https://huggingface.co/Xylolabs/openpilot-Mobilint-ARIES).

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
