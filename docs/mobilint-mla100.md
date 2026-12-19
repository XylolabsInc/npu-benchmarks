# Mobilint MLA100 (ARIES)

Measurements on a Mobilint MLA100 card (PCIe 4.0 x8 at 16 GT/s, ARIES NPU, 2 clusters / 8 local cores + 2 global cores, 16 GiB LPDDR4X across 4 x 4 GiB banks, 1,250 MHz NPU / 1,000 MHz NoC active clocks, firmware `1.2.8`; host: AMD Ryzen 5 9600X 6C/12T, AMD B850, 64 GB [2x32 GB] DDR5-5200, 2 TB NVMe SSD PCIe 5.0 x4 at 32 GT/s, Ubuntu 26.04.1 LTS / Linux `7.0.0-48-generic`, IOMMU `DMA`) using our open Linux kernel driver ([aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), `1.15.0`, commit `a1bfa28`), pure-Rust runtime ([aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), commits `215992d` / `514ed02` / `5f6424e` / `2f87b3b`), and open-source compiler ([aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), `mxcc` v4 / `277c94f`).

[aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) · [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) · [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) · [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) · [A.X-3.1-Light-Mobilint-ARIES](https://huggingface.co/Xylolabs/A.X-3.1-Light-Mobilint-ARIES) · [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) · [E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) · [E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) · [12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) · [12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) · [Llama-3.2-1B](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) · [Llama-3.2-3B](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) · [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES) · [Open-stack CSV](../data/mobilint-mla100.csv) · [Official fw 1.2.8 CSV](../data/mobilint-mla100-official.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/mla100-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/mla100-runtime-comparison-light.png">
  <img alt="Mobilint MLA100 aries-open-runtime vs official qbruntime 1.6.0 comparison" src="../assets/charts/mla100-runtime-comparison-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/mobilint-mla100-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/mobilint-mla100-summary-light.png">
  <img alt="Mobilint MLA100 LLM and VLM throughput scaling and card energy" src="../assets/charts/mobilint-mla100-summary-light.png" width="100%">
</picture>

## `mxcc`-compiled LLM (`skt/A.X-3.1-Light`, `aries-open-compiler`)

Full 32-layer `skt/A.X-3.1-Light` (7.26B, MHA 32/32, `hidden_size = 4096`, `intermediate_size = 10880`, `vocab_size = 102400`) compiled from Hugging Face weights by our open compiler (`mxcc`) across all 4 DDR banks and executed directly on `/dev/aries0` (`aries-open-driver@a1bfa28`, firmware `1.2.8`, AVX-512 host ops, batch 1, greedy, MTP off). Quantized `.mxqpack` bundles are published at [Xylolabs/A.X-3.1-Light-Mobilint-ARIES](https://huggingface.co/Xylolabs/A.X-3.1-Light-Mobilint-ARIES). All 7 linear projections per layer and LM-head shards run on the NPU; RMSNorm, RoPE, SwiGLU, and cached attention run on the host.

| Quantization arm | Prompt | Resident DDR (MiB) | Load (s) | Decode (tokens/s) | Total / NPU / Host (ms/tok) | Verification |
| --- | --- | ---: | ---: | ---: | --- | --- |
| W4A8 + W8 head, 4-core fused + `--mmap-imem` (`516` subgraphs) | KO / EN chat (16 out) | 3,497.31 | 3.51 | 14.70 / 14.69 | 68.05 / 66.93 / 1.12 (68.08 / 66.90 / 1.18) | Coherent KO/EN; bit-identical vs 2-core and 8-core fused |
| W4A8 + W8 head, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | KO / EN chat (16 out) | 3,521.31 | 3.44 | 14.51 / 14.46 | 68.93 / 67.30 / 1.63 (69.18 / 67.44 / 1.74) | Coherent KO/EN; bit-identical vs 2-core and 4-core fused |
| W4A8 + W8 head, 2-core fused + `--mmap-imem` (`258` subgraphs) | KO / EN chat (16 out) | 3,489.31 | 4.05 | 14.08 / 14.07 | 71.00 / 69.86 / 1.14 (71.05 / 69.87 / 1.18) | Coherent KO/EN; bit-identical vs 4-core and 8-core fused |
| W4A8 + W8 head, 1-core `--parallel-qkv` (`225` subgraphs) | EN / KO chat (16 out) | 3,483.25 | 4.28 | 11.87 / 11.84 | 84.27 / 81.66 / 2.61 (84.47 / 81.73 / 2.74) | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W8A8, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | EN / KO chat (9 / 16 out) | 6,593.31 | 6.51 | 8.37 / 8.36 | 119.48 / 117.87 / 1.60 (119.60 / 117.94 / 1.67) | Clean EOS on EN chat (`Seoul.`); Layer-0 7/7 bit-exact |
| W8A8, 1-core (`225` subgraphs) | EN / KO (16 out) | 6,546.94 | 9.30 | 6.56 / 6.54 | 152.37 / 149.42 / 2.95 (152.97 / 149.46 / 3.51) | Answers `Seoul.` on capital prompt; Layer-0 7/7 bit-exact |

All 17 `mxcc` DMA and INT8/W4 GEMM micro-probes (`64x64` through `10880x4096` and `4096x10880`) passed bit-exact against simulation on firmware `1.2.8` (`max_err = 0`, `cos = 1.000000`, `77.01 ms` total), alongside all 14 real Layer-0 W4A8 (`40.03 ms`) and W8A8 (`73.17 ms`) weight projections.

## `mxcc`-compiled Gemma 4 text decoders (`aries-open-compiler@277c94f`/`09a322d`/`ba74607`/`65fa45c`/`d234df2` + `aries-open-runtime@2f87b3b`/`3713242`/`ee28b29`/`f632dec`/`ffffacf`)

W8A16, W4A16 mixed, W8A8, and W4A8 text decoders for `google/gemma-4-E2B` / `E2B-it` (35L), `google/gemma-4-E4B-it` (42L), and `google/gemma-4-12B` / `12B-it` (48L) compiled from Hugging Face BF16 weights with `aries-open-compiler` (Global8 overlapped batched prefill `M=64`/`M=128` across all 8 cores, plus legacy 4-core `Single` builds) and run directly on `/dev/aries0` with `aries-open-runtime` on `aries-open-driver@a1bfa28` (batch 1 greedy, MTP off, end-to-end decode including host time and excluding weight load, 10 Hz `hwmon` card power). Quality reports live 256-token WikiText-2/Chat KL and Top-1 vs HF FP32 (Global8 bundles, byte-identical to CPU reference) or 2,048-token WikiText-2 KL and Top-1 vs BF16 (`*`, 4-core bundles), zero-shot MMLU-1000 on the pinned 1,000-question stratified `cais/mmlu` test subset with BF16 retention %, and live `8/8` EN/KO/math/code checks on instruction-tuned models.

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp50`/`pp54` or `pp128`/`pp512`) | Decode (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | Wiki KL / Top-1 | Chat KL / Top-1 | MMLU-1000 (`% BF16`) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | :---: |
| [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`00524f8ce128`) | 2,218.38 | 4.40 | `pp128` 210.5 ms / `pp512` 995.8 ms | 21.21 (`tg32`) | 42.16 / 4.97 | 20.49 | 0.966 | `0.0172` / `94.53%` | `0.0151` / `94.53%` | `52.60%` (`96.7%` of `54.40%`) | - (base) |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A16 Global8 `M=64` (`da7028950ba9`) | 2,218.38 | 4.55 | `pp128` 211.1 ms / `pp512` 988.6 ms | 21.19 (`tg32`) | 42.21 / 4.98 | 19.81 | 0.935 | `0.0171` / `97.27%` | `0.0425` / `95.70%` | `57.50%` (`100.7%` of `57.10%`) | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A16 4-core (`bed7be88ae0f`) | 2,226.62 | 3.80 | 2,476.2 ms (`20.2 tok/s`) | 16.88 (`tg128`) | 54.08 / 5.16 | 21.28 | 1.261 | `0.0154` / `95.36%`* | - | - | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A8 4-core (`19a2ed1dcea1`) | 2,220.81 | 2.75 | 2,452.7 ms (`20.4 tok/s`) | 17.21 (`tg128`) | 52.29 / 5.80 | 21.86 | 1.270 | `0.0291` / `92.48%`* | - | - | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W4A8 mixed 4-core (`ddd6cc4dedcf`) | 1,661.56 | 2.85 | 1,930.1 ms (`25.9 tok/s`) | 19.88 (`tg128`) | 43.43 / 6.88 | 20.98 | 1.055 | `0.2201` / `81.59%`* | - | - | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W8A16 4-core (`855195cc3836`) | 4,495.88 | 6.02 | 4,451.8 ms (`11.2 tok/s`) | 9.53 (`tg128`) | 97.57 / 7.33 | 22.29 | 2.338 | `0.0087` / `95.31%` (`0.0108` / `96.34%`*) | `0.0155` / `94.92%` | - | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W8A8 4-core (`93d2065d7180`) | 4,484.81 | 3.88 | 4,364.9 ms (`11.5 tok/s`) | 9.71 (`tg128`) | 94.29 / 8.75 | 23.02 | 2.372 | `0.0505` / `92.38%`* | - | - | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W4A8 mixed 4-core (`55bf8c3c3ae8`) | 3,282.31 | 3.69 | 3,335.4 ms (`15.0 tok/s`) | 12.32 (`tg128`) | 73.97 / 7.23 | 22.17 | 1.800 | `0.1778` / `83.30%`* | - | - | 8/8 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W8A16 Global8 `M=128` (`e38b507716fd`) | 11,451.56 | 19.69 | `pp128` 1,401.0 ms / `pp512` 4,735.4 ms | 4.89 (`tg32`) | 194.09 / 10.37 | 21.67 | 4.430 | `0.0020` / `98.83%` | `0.0019` / `98.44%` | `72.40%` (`100.0%` of `72.40%`) | - (base) |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W4A16 mixed Global8 `M=128` (`fd62c579cd65`) | 8,976.56 | 13.70 | `pp128` 1,360.2 ms / `pp512` 4,579.9 ms | 6.13 (`tg32`) | 153.59 / 9.60 | 22.02 | 3.593 | `0.0521` / `94.92%` | `0.0831` / `88.28%` | `70.50%` (`97.4%` of `72.40%`) | - (base) |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W8A16 Global8 `M=128` (`7ce04a619b46`) | 11,451.56 | 19.54 | `pp128` 1,391.5 ms / `pp512` 4,741.7 ms | 4.89 (`tg32`) | 194.14 / 10.15 | 21.50 | 4.393 | `0.0662` / `93.36%` | `0.0319` / `93.36%` | `71.10%` (`100.3%` of `70.90%`) | 8/8 |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W4A16 mixed Global8 `M=128` (`e5a8b9ec20a4`) | 9,876.56 | 16.01 | `pp128` 1,402.1 ms / `pp512` 4,688.5 ms | 5.63 (`tg32`) | 168.11 / 9.65 | 21.80 | 3.875 | `0.2272` / `84.38%` | `0.1889` / `87.11%` | `68.40%` (`96.5%` of `70.90%`) | 8/8 |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W8A8 4-core (`1a840469b3a7`) | 11,419.56 | 4.89 | 10,860.0 ms (`5.0 tok/s`) | 4.44 (`tg128`) | 207.97 / 17.15 | 24.14 | 5.435 | `0.5007` / `79.64%`* | - | - | 8/8 |

`*` Measured over 2,048 WikiText-2 tokens (`4 x 512` chunks) vs BF16. All MMLU-1000 results ran directly on MLA100 silicon (`aries-rt pack-llm --mmlu-eval`).

## `mxcc`-compiled Qwen3 decoders (`aries-open-compiler@277c94f`/`09a322d`/`ba74607` + `aries-open-runtime@3713242`/`ee28b29`/`f632dec`)

W8A16, W8A8, and W4A16 mixed decoders for `Qwen/Qwen3-1.7B` (28L), `Qwen/Qwen3-4B` (36L), and `Qwen/Qwen3-8B` (36L) compiled from Hugging Face BF16 weights with `aries-open-compiler` (MXQP v2 `a16_s8s8_v1` for W8A16/W4A16, `hadamard_block_v1` for W8A8/W4A16; 0 `mxcc validate` errors/warnings) and run directly on `/dev/aries0` with `aries-open-runtime` on `aries-open-driver@a1bfa28` (parallel `Single`-mode local cores across 4 DDR banks, batch 1 greedy `tg128`, MTP off, 10 Hz `hwmon` card power).

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp51`) | Decode `tg128` (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | WikiText-2 KL (Top-1) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W8A16 8-core (`58672707a4ea`) | 1,699.31 | 1.90 | 1,707.4 ms (`29.9 tok/s`) | 24.73 | 37.27 / 3.16 | 22.18 | 0.897 | `0.0086` (`96.14%`) | 8/8 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W8A8 4-core (`1de75323f467`) | 1,670.81 | 1.18 | 1,639.5 ms (`31.1 tok/s`) | 25.37 | 35.95 / 3.47 | 22.90 | 0.903 | `0.0208` (`91.55%`) | 8/8 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-Mobilint-ARIES) | W4A16 mixed 8-core (`faafd0505ddd`) | 1,315.31 | 1.83 | 1,373.9 ms (`37.1 tok/s`) | 27.99 | 31.90 / 3.83 | 21.22 | 0.758 | `0.0962` (`87.99%`) | 8/8 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W8A16 4-core (`02bf9cc4bcad`) | 3,883.19 | 4.11 | 3,867.7 ms (`13.2 tok/s`) | 11.40 | 78.82 / 8.93 | 22.81 | 2.002 | `0.0023` (`98.00%`) | 8/8 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W8A8 4-core (`c2abeb9930f9`) | 3,874.06 | 2.48 | 3,723.5 ms (`13.7 tok/s`) | 11.72 | 76.42 / 8.90 | 23.29 | 1.987 | `0.0341` (`89.50%`) | 8/8 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-Mobilint-ARIES) | W4A16 mixed 8-core (`d655ebe85600`) | 2,927.31 | 3.27 | 3,027.9 ms (`16.8 tok/s`) | 13.92 | 63.06 / 8.77 | 22.45 | 1.613 | `0.1028` (`88.13%`) | 8/8 |
| [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) | W8A16 4-core (`0bc9b6773161`) | 7,264.81 | 7.32 | 6,647.4 ms (`7.7 tok/s`) | 6.88 | 136.24 / 9.08 | 23.65 | 3.437 | `0.0013` (`98.73%`) | 8/8 |
| [Qwen3-8B](https://huggingface.co/Xylolabs/Qwen3-8B-Mobilint-ARIES) | W8A8 4-core (`f5ac31f8ec18`) | 7,264.56 | 5.07 | 6,508.9 ms (`7.8 tok/s`) | 7.02 | 133.40 / 9.11 | 24.17 | 3.445 | `0.0275` (`89.89%`) | 8/8 |

## `mxcc`-compiled Llama 3 decoders (`aries-open-compiler@09a322d`/`ba74607` + `aries-open-runtime@ee28b29`/`f632dec`)

W8A16 and W8A8 decoders for `meta-llama/Llama-3.2-1B-Instruct` (16L), `meta-llama/Llama-3.2-3B-Instruct` (28L), and `meta-llama/Llama-3.1-8B-Instruct` (32L) compiled from Hugging Face BF16 weights with `aries-open-compiler` (MXQP v2 `a16_s8s8_v1` + `hadamard_block_v1` for W8A16, `hadamard_block_v1` for W8A8; 0 `mxcc validate` errors/warnings) and run directly on `/dev/aries0` with `aries-open-runtime` on `aries-open-driver@a1bfa28` (parallel `Single`-mode local cores across 4 DDR banks, batch 1 greedy `tg128`, MTP off, runtime default chat date `17 Dec 2026`, 10 Hz `hwmon` card power).

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp74`) | Decode `tg128` (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | WikiText-2 KL (Top-1) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) | W8A16 8-core (`57526935e232`) | 1,212.56 | 1.43 | 1,637.2 ms (`45.2 tok/s`) | 35.09 | 26.03 / 2.47 | 21.55 | 0.614 | `0.0014` (`97.85%`) | 7/8 (= FP32) |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) | W8A8 4-core (`8d3ea2427d25`) | 1,196.31 | 0.97 | 1,569.6 ms (`47.1 tok/s`) | 36.88 | 24.63 / 2.48 | 22.16 | 0.601 | `0.0134` (`92.14%`) | 8/8 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) | W8A16 4-core (`d71228fd61b9`) | 3,093.81 | 2.89 | 4,292.4 ms (`17.2 tok/s`) | 14.55 | 62.39 / 6.34 | 22.93 | 1.576 | `0.0009` (`98.58%`) | 8/8 |

## Pure-Rust LLMs, VLMs, and ASR (`aries-open-runtime` on public `mobilint/*` MXQv8 bundles)

Batch-1 greedy runs on `aries-open-driver@a1bfa28` (firmware `1.2.8`, IOMMU `DMA`) with zero vendor runtime libraries. On-chip transformer blocks, vision/audio encoders, KV cache, and LM head execute on ARIES; host handles tokenization, mel filterbank, and embedding lookup.

| Model | Core mode | Resident DDR (MiB) | Encoder / Prefill (ms) | TTFT (ms) | Decode (tokens/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global8` | 1,628.0 | 10.62 | 10.72 | 137.84 | 5 in / 24 out EN (`514ed02`); deterministic KV replay |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global4` | 1,675.9 | 8.16 | 8.25 | 130.02 | 2 in / 3 out EN (`215992d`) |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `single` | 489.1 | 11.68 | 11.77 | 119.63 | 2 in / 2 out EN (`215992d`) |
| `mobilint/Qwen3-0.6B-aries-rb` | `global8` | 2,720.4 | 19.11 | 19.21 | 70.20 | 5 in / 24 out EN (`514ed02`) |
| `mobilint/Llama-3.2-1B-Instruct-aries-rb` | `global8` | 3,420.4 | 17.97 | 18.06 | 72.18 | 6 in / 24 out EN (`514ed02`) |
| `mobilint/Qwen3-1.7B-aries-rb` | `global8` | 3,516.7 | 26.48 | 26.59 | 47.48 | 5 in / 24 out EN (`514ed02`) |
| `mobilint/Llama-3.1-8B-Instruct-aries-rb` | `global8` | 7,550.8 | 87.72 | 87.83 | 13.92 | 6 in / 24 out EN (`514ed02`); spans DDR Banks 0 and 1 |
| `mobilint/Qwen2-VL-2B-Instruct` (E2E VLM) | `global8` | - | 99.81 / 90.16 | 189.97 | 18.62 | 64 vision tokens, IEEE-754 FP16 (`0x8003`) + 10-core RMI (`514ed02`) |
| `mobilint/Qwen3-VL-2B-Instruct` (E2E VLM) | `global8` | - | 128.87 / 204.57 | 339.54 | 21.74 | 234 merged vision tokens + 3 DeepStack streams + 3-D M-RoPE (`514ed02`) |
| `mobilint/Qwen3-ASR-1.7B` (E2E ASR, EN 1.97 s) | `global8` | - | 33.14 / 69.15 | 69.16 | 17.46 | Exact EN transcript, 2 chunks / 26 audio tokens (`5f6424e`) |
| `mobilint/Qwen3-ASR-1.7B` (E2E ASR, KO 3.06 s) | `global8` | - | 62.48 / 92.71 | 92.71 | 17.45 | Exact KO transcript, 4 chunks / 40 audio tokens (`5f6424e`) |

## Vision classification parity and throughput (`fw 1.2.8`)

Quiet-host parity and throughput across four ImageNet classification MXQs (`224x224` INT8) comparing `aries-open-runtime` (`5f6424e` on `aries-open-driver@a1bfa28`, IOMMU `DMA`) against official `qbruntime 1.6.0` on firmware `1.2.8`. Every model and core mode matched `200/200` ImageNet validation images with `max_abs_diff = 0.0` and identical top-1 accuracy (92.6% to 100.4% of official throughput).

| Model | Mode | Open FPS (`aries-rt bench`) | Official FPS (`qbruntime 1.6.0`) | 1-in-flight C ABI (ms) | 200-image parity | Card power (W, official `fw 1.2.8`) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `AlexNet` | `single` | 1,027.5 | 1,023.3 | 1.59 | 200/200 exact (`0.0`, Top-1 `52.5%`) | 25.55 |
| `AlexNet` | `multi` | 501.2 | 502.5 | 4.06 | 200/200 exact (`0.0`, Top-1 `52.5%`) | 23.09 |
| `AlexNet` | `global4` | 961.4 | 966.9 | 1.54 | 200/200 exact (`0.0`, Top-1 `52.5%`) | 24.93 |
| `AlexNet` | `global8` | 680.8 | 695.3 | 1.51 | 200/200 exact (`0.0`, Top-1 `52.5%`) | 22.48 |
| `EfficientNet_B0` | `single` | 4,230.7 | 4,290.7 | 1.23 | 200/200 exact (`0.0`, Top-1 `72.5%`) | 24.79 |
| `EfficientNet_B0` | `multi` | 1,077.5 | 1,082.4 | 1.64 | 200/200 exact (`0.0`, Top-1 `72.5%`) | 22.89 |
| `EfficientNet_B0` | `global4` | 1,902.9 | 1,941.8 | 0.97 | 200/200 exact (`0.0`, Top-1 `72.5%`) | 21.38 |
| `EfficientNet_B0` | `global8` | 1,063.9 | 1,094.5 | 0.98 | 200/200 exact (`0.0`, Top-1 `72.5%`) | 19.46 |
| `MobileNet_V2.tv2_in1k` | `single` | 9,834.1 | 10,253.9 | 0.63 | 200/200 exact (`0.0`, Top-1 `70.0%`) | 25.89 |
| `MobileNet_V2.tv2_in1k` | `multi` | 2,680.5 | 2,802.0 | 0.77 | 200/200 exact (`0.0`, Top-1 `70.0%`) | 23.08 |
| `MobileNet_V2.tv2_in1k` | `global4` | 5,103.8 | 5,461.0 | 0.41 | 200/200 exact (`0.0`, Top-1 `70.0%`) | 21.87 |
| `MobileNet_V2.tv2_in1k` | `global8` | 2,832.2 | 3,059.8 | 0.40 | 200/200 exact (`0.0`, Top-1 `70.0%`) | 19.73 |
| `ResNet50.tv1_in1k` | `single` | 1,976.2 | 1,990.5 | 1.61 | 200/200 exact (`0.0`, Top-1 `73.5%`) | 27.65 |
| `ResNet50.tv1_in1k` | `multi` | 742.1 | 750.1 | 2.66 | 200/200 exact (`0.0`, Top-1 `73.5%`) | 25.63 |
| `ResNet50.tv1_in1k` | `global4` | 1,356.9 | 1,389.3 | 1.28 | 200/200 exact (`0.0`, Top-1 `73.5%`) | 25.15 |
| `ResNet50.tv1_in1k` | `global8` | 862.0 | 889.4 | 1.19 | 200/200 exact (`0.0`, Top-1 `73.5%`) | 22.04 |

## Official runtime LLM, VLM, and ASR catalog (`qbruntime 1.6.0`, `fw 1.2.8`)

Official `qbruntime 1.6.0` (`transformers-mblt`, `fw 1.2.8`) runs across public `mobilint/*` bundles with driver `hwmon` total card power sampled at 2 Hz. Batch-1 and multi-batch (`batch 8` or `batch 16`) highlights at `prefill 128 / decode 128` alongside 30 s Whisper ASR; full `1,024` / `2,048` / `4,096` context rows (`114` runs across `51` models) are in [mobilint-mla100-official.csv](../data/mobilint-mla100-official.csv).

| Model | Batch | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | Vision (ms @224) | Card power (W) | Energy (J/tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | 1 / 16 | 7,496.1 / 22,660.4 | 129.52 / 773.50 | 17.1 / 90.4 | - | 21.94 / 20.92 | 0.169 / 0.027 |
| `Qwen3-0.6B` | 1 | 4,160.0 | 65.77 | 30.8 | - | 22.94 | 0.349 |
| `Llama-3.2-1B-Instruct` | 1 / 16 | 4,168.2 / 8,765.6 | 69.47 / 461.68 | 30.7 / 233.6 | - | 23.50 / 23.21 | 0.338 / 0.050 |
| `Qwen2.5-1.5B-Instruct` | 1 / 16 | 3,282.4 / 3,879.0 | 52.90 / 328.53 | 39.0 / 528.0 | - | 23.33 / 22.22 | 0.442 / 0.067 |
| `Qwen3-1.7B` | 1 / 16 | 2,885.6 / 2,399.8 | 47.06 / 251.66 | 44.4 / 853.4 | - | 23.53 / 22.37 | 0.500 / 0.089 |
| `kanana-1.5-2.1b-instruct` | 1 / 16 | 2,382.2 / 1,804.1 | 40.27 / 204.14 | 53.7 / 1,135.2 | - | 23.60 / 22.66 | 0.586 / 0.111 |
| `Llama-3.2-3B-Instruct` | 1 / 16 | 1,538.2 / 1,477.6 | 28.97 / 160.39 | 83.2 / 1,386.0 | - | 24.19 / 23.37 | 0.835 / 0.146 |
| `Qwen2.5-3B-Instruct` | 1 / 16 | 1,828.7 / 1,921.5 | 29.50 / 190.70 | 70.0 / 1,065.8 | - | 23.97 / 23.16 | 0.813 / 0.120 |
| `Qwen3-4B` | 1 / 16 | 1,153.2 / 1,080.7 | 22.57 / 117.24 | 111.0 / 1,895.1 | - | 24.08 / 23.25 | 1.067 / 0.198 |
| `A.X-4.0-Light` | 1 / 16 | 805.8 / 903.7 | 15.16 / 106.55 | 158.8 / 2,266.2 | - | 24.80 / 24.26 | 1.634 / 0.226 |
| `Qwen2.5-7B-Instruct` | 1 / 16 | 796.7 / 902.7 | 14.77 / 104.76 | 160.7 / 2,268.9 | - | 24.80 / 24.21 | 1.679 / 0.229 |
| `Tri-7B` | 1 / 8 | 734.1 / 599.2 | 13.43 / 56.18 | 174.4 / 1,708.8 | - | 24.64 / 23.74 | 1.833 / 0.423 |
| `Llama-3.1-8B-Instruct` | 1 / 16 | 721.8 / 755.7 | 13.91 / 85.71 | 177.3 / 2,709.9 | - | 24.86 / 24.25 | 1.788 / 0.282 |
| `Qwen3-8B` | 1 / 16 | 701.7 / 746.3 | 13.53 / 79.92 | 182.4 / 2,744.1 | - | 24.73 / 24.13 | 1.828 / 0.301 |
| `DeepSeek-R1-0528-Qwen3-8B` | 1 / 16 | 703.6 / 745.1 | 13.53 / 80.40 | 181.9 / 2,748.5 | - | 24.61 / 24.18 | 1.819 / 0.300 |
| `SOLAR-10.7B-Instruct-v1.0` | 1 / 8 | 496.4 / 511.4 | 9.61 / 42.92 | 257.9 / 2,002.2 | - | 24.65 / 24.23 | 2.564 / 0.562 |
| `Qwen2-VL-2B-Instruct` (VLM) | 1 | 907.9 | 19.91 | 141.0 | 98.5 | 21.19 | 1.065 |
| `Qwen3-VL-2B-Instruct` (VLM) | 1 / 16 | 1,340.7 / 4,230.7 | 22.14 / 236.06 | 97.3 / 484.1 | 36.6 / 42.3 | 19.91 / 22.56 | 0.897 / 0.094 |
| `Qwen3-VL-4B-Instruct` (VLM) | 1 / 16 | 685.7 / 1,778.0 | 10.53 / 118.47 | 186.7 / 1,151.9 | 36.4 / 43.0 | 20.22 / 23.64 | 1.917 / 0.197 |
| `Qwen3-VL-8B-Instruct` (VLM) | 1 / 16 | 400.0 / 1,040.4 | 6.92 / 79.71 | 321.1 / 1,968.4 | 56.8 / 75.3 | 20.83 / 24.14 | 3.009 / 0.300 |
| `whisper-large-v3-turbo` (ASR, 30 s) | 1 | - | 86.78 | 951.3 | - | 23.00 | - |
| `whisper-medium` / `whisper-small` (ASR, 30 s) | 1 | - | 26.51 / 69.15 | 489.0 / 179.7 | - | 21.67 / 19.84 | - |

These are single runs. Re-measuring 12 of the bundles on the next day (`fw 1.2.8`) gave decode for 3B+ models and prefill and TTFT at 1024+ tokens within about 1.3%, 128-token prefill and TTFT within about ±20%, and decode for models under 2B within about ±5%.

## Official vision, detection, pose, segmentation, ReID, and TTS catalog (`341` models, `fw 1.2.8`)

[mobilint-mla100-official.csv](../data/mobilint-mla100-official.csv) records `1,665` deduplicated `fw 1.2.8` runs across `341` non-LLM models under `qbruntime 1.6.0` (`193` classification, `96` detection, `26` segmentation, `12` ReID, `10` pose, and `4` TTS encoder/decoder graphs), with measured card power (`hwmon`) and subset accuracy (`ImageNet val 5,000` at 5/class and `COCO val2017` first 500 images).

| Model | Category | Input | Peak FPS (mode) | `global8` FPS | Card power (W, peak mode) | Subset accuracy |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `ShuffleNet_V2_X1_0` | Classification | `224x224` | 12,466.0 (`single`) | 4,440.2 | 24.75 | ImageNet-5k Top-1 `69.40%`, Top-5 `88.42%` |
| `MobileNet_V2.tv2_in1k` | Classification | `224x224` | 10,253.9 (`single`) | 3,059.8 | 25.89 | 200-img parity Top-1 `70.0%` |
| `ResNet50.tv2_in1k` | Classification | `224x224` | 2,013.2 (`single`) | 905.1 | 27.44 | ImageNet-5k Top-1 `80.74%`, Top-5 `95.50%` |
| `ConvNeXt_Base` | Classification | `224x224` | 330.3 (`single`) | 161.8 | 29.74 | - |
| `ViT_Base_Patch16_224` | Classification | `224x224` | 109.0 (`global4`) | 81.3 | 24.32 | ImageNet-5k Top-1 `85.52%`, Top-5 `97.68%` |
| `DeiT3_Large_Patch16_384` | Classification | `384x384` | 18.6 (`global4`) | 16.3 | 26.67 | ImageNet-5k Top-1 `86.40%`, Top-5 `97.70%` |
| `YOLOv8n` | Detection | `640x640` | 1,888.5 (`single`) | 1,376.9 | 26.60 | COCO-500 mAP50-95 `39.84%`, mAP50 `55.48%` |
| `YOLO11n` | Detection | `640x640` | 1,792.7 (`single`) | 1,144.8 | 25.70 | COCO-500 mAP50-95 `41.79%`, mAP50 `57.42%` |
| `YOLO11s` | Detection | `640x640` | 954.7 (`single`) | 641.1 | 27.45 | COCO-500 mAP50-95 `49.99%`, mAP50 `66.64%` |
| `YOLOv8s-seg` | Segmentation | `640x640` | 780.6 (`single`) | 577.6 | 28.85 | COCO-500 mAP50-95 `40.47%`, mAP50 `61.93%` |
| `YOLO11n-pose` | Pose | `640x640` | 1,645.0 (`single`) | 980.4 | 26.52 | COCO-500 mAP50-95 `49.48%`, mAP50 `80.60%` |
| `CLIP_ReID_RN50_Market1501` | ReID | - | 808.9 (`single`) | 320.6 | 25.30 | - |
| `MeloTTS-English-v3` (enc / dec) | TTS | - | 2,938.2 / 66.9 (`single`) | - | 25.09 / 26.64 | - |
| `MeloTTS-Korean` (enc / dec) | TTS | - | 3,304.2 / 45.6 (`single`) | - | 26.22 / 26.43 | - |

## Output quality vs `llama.cpp Q4_K_M` (FP32 KL divergence and 33-item check)

Four official `mobilint/*` bundles running on MLA100 (`qbruntime 1.6.0`, `transformers-mblt 0.8.0`, `fw 1.2.8`) were scored against identical FP32 next-token references across 8 chat prompts and 8 x 511 WikiText-2 rows alongside stock `llama.cpp Q4_K_M` (no imatrix) on NVIDIA H200. Device KL averages `KL(FP32 || device)` over the top-2048 reference tokens per row (`0.990` to `0.996` mean probability mass) plus one tail bucket; `Q4_K_M` uses full-vocabulary KL. The 33-item prompt set compares each quantized output against the model's own BF16 run.

| Model (`mobilint/*` bundle) | WikiText KL (MLA100 / `Q4_K_M`, ratio) | Chat KL (MLA100 / `Q4_K_M`, ratio) | WikiText PPL (MLA100 / `Q4_K_M` / FP32) | 33-item check (MLA100 vs `Q4_K_M`) |
| --- | --- | --- | --- | --- |
| `Qwen3-1.7B-aries-rb` | 0.219 / 0.115 (`1.9x`) | 0.110 / 0.180 (`0.61x`) | 25.83 / 25.67 / 22.87 | `28/33` (2 below BF16) vs `28/33` (0 below BF16) |
| `Qwen3-VL-2B-Instruct` (text `W4V8`) | 0.159 / 0.061 (`2.6x`) | 0.383 / 0.136 (`2.8x`) | 20.17 / 18.18 / 16.83 | `26/33` (3 below BF16) vs `29/33` (0 below BF16) |
| `Qwen3-8B-aries-rb` | 0.145 / 0.047 (`3.1x`) | 0.144 / 0.056 (`2.6x`) | 15.31 / 14.22 / 13.90 | `30/33` (1 below BF16) vs `31/33` (0 below BF16) |
| `Llama-3.1-8B-Instruct-aries-rb` | 0.111 / 0.024 (`4.7x`) | 0.170 / 0.206 (`0.82x`) | 12.67 / 11.61 / 11.30 | `26/33` (1 below BF16) vs `30/33` (0 below BF16) |

Across these four bundles, WikiText-2 KL stays `1.9x` to `4.7x` above `llama.cpp Q4_K_M` while WikiText-2 perplexity remains within `1%` to `10%` of `Q4_K_M`. Chat-row KL is lower than `Q4_K_M` on `Qwen3-1.7B` (`0.61x`) and `Llama-3.1-8B-Instruct` (`0.82x`), and higher on `Qwen3-VL-2B` (`2.8x`) and `Qwen3-8B` (`2.6x`). On the 33-item check, both 8B bundles stay within 1 item of BF16, while the 1.7B and 2B bundles drop 2 to 3 items relative to BF16.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
