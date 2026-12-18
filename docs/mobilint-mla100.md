# Mobilint MLA100 (ARIES)

Measurements on a Mobilint MLA100 card (PCIe 4.0 x8 at 16 GT/s, ARIES NPU, 2 clusters / 8 local cores + 2 global cores, 16 GiB LPDDR4X across 4 x 4 GiB banks, 1,250 MHz NPU / 1,000 MHz NoC active clocks, firmware `1.2.8`; host: AMD Ryzen 5 9600X 6C/12T, AMD B850, 64 GB [2x32 GB] DDR5-5200, 2 TB NVMe SSD PCIe 5.0 x4 at 32 GT/s, Ubuntu 26.04.1 LTS / Linux `7.0.0-48-generic`, IOMMU `DMA`) using our open Linux kernel driver ([aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), `1.15.0`, commit `a1bfa28`), pure-Rust runtime ([aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), commits `215992d` / `514ed02` / `5f6424e` / `2f87b3b`), and open-source compiler ([aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), `mxcc` v4 / `277c94f`).

[aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) · [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) · [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) · [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) · [A.X-3.1-Light-Mobilint-ARIES](https://huggingface.co/Xylolabs/A.X-3.1-Light-Mobilint-ARIES) · [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) · [E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) · [E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) · [12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) · [12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) · [Llama-3.2-1B](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES) · [Llama-3.2-3B](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES) · [Llama-3.1-8B](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES) · [Open-stack CSV](../data/mobilint-mla100.csv)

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

W8A16, W4A16 mixed, W8A8, and W4A8 text decoders for `google/gemma-4-E2B` / `E2B-it` (35L), `google/gemma-4-E4B-it` (42L), and `google/gemma-4-12B` / `12B-it` (48L) compiled from Hugging Face BF16 weights with `aries-open-compiler` (Global8 overlapped batched prefill `M=64`/`M=128` across all 8 cores, plus legacy 4-core `Single` builds) and run directly on `/dev/aries0` with `aries-open-runtime` on `aries-open-driver@a1bfa28` (batch 1 greedy, MTP off, 10 Hz `hwmon` card power). Quality is reported as live 256-token WikiText-2/Chat KL vs FP32 (Global8 bundles, byte-identical to CPU reference) or 2,048-token WikiText-2 KL vs BF16 (4-core bundles), alongside live `8/8` EN/KO/math/code checks on instruction-tuned models.

| Model (HF bundle) | Precision & SHA-256 | Resident DDR (MiB) | Load (s) | Prefill (`pp50`/`pp54` or `pp128`/`pp512`) | Decode (tok/s) | NPU / Host (ms/tok) | Card power (W) | Energy (J/tok) | WikiText-2 KL (Top-1) | 8-answer check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| [gemma-4-E2B](https://huggingface.co/Xylolabs/gemma-4-E2B-Mobilint-ARIES) | W8A16 Global8 `M=64` (`00524f8ce128`) | 2,218.38 | 4.40 | `pp128` 210.5 ms / `pp512` 995.8 ms | 21.21 (`tg32`) | 42.16 / 4.97 | 20.49 | 0.966 | `0.0172` (`94.53%`, Chat `0.0151`) | - (base) |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A16 Global8 `M=64` (`da7028950ba9`) | 2,218.38 | 4.55 | `pp128` 211.1 ms / `pp512` 988.6 ms | 21.19 (`tg32`) | 42.21 / 4.98 | 19.81 | 0.935 | `0.0171` (`97.27%`, Chat `0.0425`) | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A16 4-core (`bed7be88ae0f`) | 2,226.62 | 3.80 | 2,476.2 ms (`20.2 tok/s`) | 16.88 (`tg128`) | 54.08 / 5.16 | 21.28 | 1.261 | `0.0154` (`95.36%`) | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W8A8 4-core (`19a2ed1dcea1`) | 2,220.81 | 2.75 | 2,452.7 ms (`20.4 tok/s`) | 17.21 (`tg128`) | 52.29 / 5.80 | 21.86 | 1.270 | `0.0291` (`92.48%`) | 8/8 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/gemma-4-E2B-it-Mobilint-ARIES) | W4A8 mixed 4-core (`ddd6cc4dedcf`) | 1,661.56 | 2.85 | 1,930.1 ms (`25.9 tok/s`) | 19.88 (`tg128`) | 43.43 / 6.88 | 20.98 | 1.055 | `0.2201` (`81.59%`) | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W8A16 4-core (`855195cc3836`) | 4,495.88 | 6.02 | 4,451.8 ms (`11.2 tok/s`) | 9.53 (`tg128`) | 97.57 / 7.33 | 22.29 | 2.338 | `0.0108` (`96.34%`) | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W8A8 4-core (`93d2065d7180`) | 4,484.81 | 3.88 | 4,364.9 ms (`11.5 tok/s`) | 9.71 (`tg128`) | 94.29 / 8.75 | 23.02 | 2.372 | `0.0505` (`92.38%`) | 8/8 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-Mobilint-ARIES) | W4A8 mixed 4-core (`55bf8c3c3ae8`) | 3,282.31 | 3.69 | 3,335.4 ms (`15.0 tok/s`) | 12.32 (`tg128`) | 73.97 / 7.23 | 22.17 | 1.800 | `0.1778` (`83.30%`) | 8/8 |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W8A16 Global8 `M=128` (`e38b507716fd`) | 11,451.56 | 19.69 | `pp128` 1,401.0 ms / `pp512` 4,735.4 ms | 4.89 (`tg32`) | 194.09 / 10.37 | 21.67 | 4.430 | `0.0020` (`98.83%`, Chat `0.0019`) | - (base) |
| [gemma-4-12B](https://huggingface.co/Xylolabs/gemma-4-12B-Mobilint-ARIES) | W4A16 mixed Global8 `M=128` (`fd62c579cd65`) | 8,976.56 | 13.70 | `pp128` 1,360.2 ms / `pp512` 4,579.9 ms | 6.13 (`tg32`) | 153.59 / 9.60 | 22.02 | 3.593 | `0.0521` (`94.92%`, Chat `0.0831`) | - (base) |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W8A16 Global8 `M=128` (`7ce04a619b46`) | 11,451.56 | 19.54 | `pp128` 1,391.5 ms / `pp512` 4,741.7 ms | 4.89 (`tg32`) | 194.14 / 10.15 | 21.50 | 4.393 | `0.0662` (`93.36%`, Chat `0.0319`, MMLU-1000 `71.10%` vs BF16 `70.90%`) | 8/8 |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W4A16 mixed Global8 `M=128` (`e5a8b9ec20a4`) | 9,876.56 | 16.01 | `pp128` 1,402.1 ms / `pp512` 4,688.5 ms | 5.63 (`tg32`) | 168.11 / 9.65 | 21.80 | 3.875 | `0.2272` (`84.38%`, Chat `0.1889`, MMLU-1000 `68.40%` vs BF16 `70.90%`) | 8/8 |
| [gemma-4-12B-it](https://huggingface.co/Xylolabs/gemma-4-12B-it-Mobilint-ARIES) | W8A8 4-core (`1a840469b3a7`) | 11,419.56 | 4.89 | 10,860.0 ms (`5.0 tok/s`) | 4.44 (`tg128`) | 207.97 / 17.15 | 24.14 | 5.435 | `0.5007` (`79.64%`) | 8/8 |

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

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
