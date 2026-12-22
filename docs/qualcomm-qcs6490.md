# Qualcomm Hexagon NPU (QCS6490 DragonWing)

Measured on QCS6490 DragonWing (Radxa Dragon Q6A: Qualcomm Hexagon HTP v68 NPU rated at 12 TOPS, 4 x Cortex-A78 up to 2.71 GHz + 4 x Cortex-A55 up to 1.96 GHz, Adreno 643 GPU, 12 GB RAM, 128 GB UFS), Radxa OS R2 (Ubuntu 24.04.4 LTS, kernel `6.18.2-3-qcom`).
Board power is not instrumented (`power_scope=not_measured`); peak temperature (C) and RSS are recorded where available.

Data: [qualcomm-qcs6490.csv](../data/qualcomm-qcs6490.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/edge-npu-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/charts/edge-npu-summary-light.png">
  <img alt="Edge NPU benchmarks for DEEPX DX-M1 and QCS6490 DragonWing" src="../assets/charts/edge-npu-summary-light.png" width="100%">
</picture>

## Hexagon HTP v68 NPU (Xylolabs custom ports)

Compiled and quantized by Xylolabs and run 100% on Hexagon HTP v68 (`onnxruntime 1.27.0`, `onnxruntime-qnn 2.9.0` [QNN `2.53.0`], `burst`, `disable_cpu_ep_fallback=1`, 2026-12-13 to 2026-12-20). All 76 published flagship Qualcomm Hexagon NPU builds are indexed in the [QC NPU collection](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87).

### Full-model LLMs (`ctx_len=1024`, `pp128 / tg32 d0`)

| Model | Precision / Context binaries | Load (s) | pp128 (tok/s) | tg32 (tok/s) | Decode (ms/tok) | RSS (MB) | Temp (C) | Parity & speedup vs 4x Kryo A78 CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [`openbmb/MiniCPM5-1B`](https://huggingface.co/Xylolabs/MiniCPM5-1B-QC) (24L GQA) | `W4A16 + L4-W8 + UINT8 KV + W8 head` (`550 MB` AR1+head / `350 MB` AR64) | 1.22 | 611.27 | 22.04 | 45.4 | 176 | 59.8 | `6.31x` CPU `pp128` (`96.83`); 3/3 top-1 match vs BF16; exact EN/KO |
| [`LiquidAI/LFM2.5-1.2B-Instruct`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-QC) (ShortConv + GQA) | `W4A16 + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 2.09 | 475.40 | 20.54 | 48.7 | 130 | 51.5 | 3/3 top-1 match (mean cosine `0.9502` vs BF16) |
| [`LiquidAI/LFM2.5-1.2B-Thinking`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-QC) (ShortConv + GQA) | `W4A16 + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 2.13 | 456.47 | 19.33 | 51.7 | 126 | 51.9 | 3/3 top-1 match (mean cosine `0.9771` vs BF16) |
| [`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`](https://huggingface.co/Xylolabs/DeepSeek-R1-Distill-Qwen-1.5B-QC) (28L GQA) | `W4A16 + L1/L2/L26/L27-W8 + UINT8 KV + W8 head` (`925 MB` AR1+head / `702 MB` AR64) | phased | 306.75 | 14.81 | 67.5 | 167 | 52.7 | 3/3 top-1 match (mean cosine `0.9690` vs BF16) |
| [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-QC) (16L GQA) | `W4A16 + L1-W8 + UINT8 KV + W8 head` (`764 MB` AR1+head / `505 MB` AR64) | 1.66 | 294.65 | 14.52 | 68.9 | 228 | 47.3 | 3/3 top-1 match vs BF16; exact `Paris.`, `391`, `100 C`, `RGB` |
| [`openbmb/MiniCPM5-2B`](https://huggingface.co/Xylolabs/MiniCPM5-2B-QC) (42L GQA) | `W4A16 + L7/L40/L41-W8 + UINT8 KV + W8 head` (`1,288 MB` AR1+head / `1,025 MB` AR64) | 0.74 | 287.00 | 10.54 | 94.9 | 181 | 58.3 | `9.64x` CPU `pp128` (`29.76`), `1.03x` CPU `tg32` (`10.22`); exact `Paris.`, `391`, `서울` |
| [`LiquidAI/LFM3-1.7B`](https://huggingface.co/Xylolabs/LFM3-1.7B-QC) (13 ShortConv + 11 GQA) | `W4A16 + W8 gates + UINT8 KV + W8 head` (`1,006 MB` AR1+head / `748 MB` AR64) | 2.14 | 227.44 | 10.51 | 95.2 | 244 | 59.0 | `8.95x` CPU `pp128` (`25.41`); 3/3 exact top-1; exact `Paris.`, `391`, `서울` |
| [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/Xylolabs/LFM2.5-2.6B-QC) (ShortConv + GQA) | `W4A16 + UINT8 KV + W8 head` (`1.49 GB` AR1+head / `1.23 GB` AR64) | 2.20 | 238.74 | 9.60 | 104.2 | 237 | 53.5 | 3/3 top-1 match (mean cosine `0.9730` vs BF16) |
| [`HuggingFaceTB/SmolLM3-3B`](https://huggingface.co/Xylolabs/SmolLM3-3B-QC) (36L GQA) | `W4A16 + UINT8 KV + W8 head` (`1.70 GB` AR1+head / `1.44 GB` AR64) | phased | 179.60 | 8.48 | 117.9 | 243 | 54.6 | 3/3 top-1 match (mean cosine `0.9781` vs BF16); exact EN/math/KO |
| [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-3B-Instruct-QC) (36L GQA) | `W4A16 + L2/3/29/30/34/35-W8 + UINT8 KV + W8 head` (`1.78 GB` AR1+head / `1.48 GB` AR64) | phased | 270.58 | 7.23 | 138.3 | 169 | 53.2 | 3/3 top-1 match (`0.9318` EN / `0.8965` math / `0.8815` KO); exact EN/`391`/KO |
| [`Qwen/Qwen2.5-Coder-3B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Coder-3B-Instruct-QC) (36L GQA) | `W4A16 + L2/L30-W8 + UINT8 KV + W8 head` (`1.74 GB` AR1+head / `1.44 GB` AR64) | phased | 279.48 | 7.76 | 128.8 | 171 | 53.9 | Mean cosine `0.9902` vs BF16; exact EN/math/KO |
| [`google/gemma-4-E2B-it`](https://huggingface.co/Xylolabs/gemma-4-E2B-it-QC) (35L Hybrid + PLE) | `W4A16 + INT8 PLE + UINT8 KV + W8 head` (`1.38 GB` AR1+head / `984 MB` AR64) | phased | 218.46 | 7.52 | 133.0 | 488 | 53.6 | `2.08x` CPU `pp128` (`105.14`); mean cosine `0.9640` vs BF16; exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Instruct-QC) (Vision `384x384` + 28L Text) | `Vision W8A16` (`552 MB`) + `W4A16 + L2/L21..27-W8 + UINT8 KV` (`1,076 MB` AR1+head) | 0.88 | 186.58 | 7.19 | 139.2 | 265 | 48.4 | Vision `710.2 ms` (DeepStack + 3D M-RoPE); exact EN/math/KO, OCR `Okanana`, and live scene VQA |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Xylolabs/Qwen3-1.7B-QC) (28L GQA) | `W4A16 + L2/L19..27-W8 + UINT8 KV + W8 head` (`1.09 GB` AR1+head / `781.5 MB` AR64) | phased | 190.69 | 6.73 | 148.5 | 207 | 50.4 | `2.92x` CPU `pp128` (`65.22`); 3/3 top-1 (`0.969/0.933/0.991` cos); exact EN/`391`/KO |
| [`kakaocorp/kanana-2-o-1.3b`](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC) (32L Text) | `W4A16 + UINT8 KV + W8 head` (`740 MB` AR1+head / `584 MB` AR64) | 1.92 | 130.54 | 6.95 | 143.9 | 230 | 50.8 | `1.51x` CPU `pp128` (`86.38`); exact KO/EN greedy match vs PyTorch BF16 |
| `kakaocorp/kanana-2-o-1.3b` (32L Text) | `W4A16 + UINT16 KV + W8 head` | - | 132.48 | 5.92 | - | 294 | 50.4 | `1.53x` CPU `pp128` |
| [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-QC) (28L GQA) | `W4A16 + L1-W8 + UINT8 KV + W8 head` (`1.83 GB` AR1+head / `1.44 GB` AR64) | phased | 139.48 | 5.73 | 174.4 | 263 | 52.0 | `4.89x` CPU `pp128` (`28.55`); 3/3 top-1 match (mean cosine `0.9791` vs BF16) |
| [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QC) (Looped `22L x 2 = 44L`) | `Hadamard W4A16 + L1/L20/L21-W8 + UINT8 KV + W8 head` (`2,147 MB` AR1+head / `1,648 MB` AR64, 2x weight reuse) | 0.69 | 58.38 | 2.84 | 352.2 | 426 | 55.1 to 58.3 | `3.14x` CPU `pp128` (`18.57`); exact math (`391`), EN, and Korean reasoning |
| [`Qwen/Qwen3-VL-2B-Thinking`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Thinking-QC) (Vision 384x384 + 28L Text) | `Vision W8A16 (552 MB) + W4A16 + UINT8 KV` (`1.05 GB` AR1+head / `769 MB` AR64) | phased | 197.35 | 8.06 | 124.1 | 265 | 54.3 | Vision 715.8 ms; 4/4 top-1 (text + VQA); live VQA fish-in-net + EN reasoning |
| [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/Xylolabs/Phi-4-mini-instruct-QC) (32L GQA) | `W4A16 + UINT8 KV + W4 head` (`1.91 GB` AR1+head / `1.69 GB` AR64) | phased | 122.77 | 5.99 | 167.1 | 258 | 56.2 | 3/3 top-1 vs BF16; exact EN/math/KO with clean turn-end stop |
| [`tiiuae/Falcon3-3B-Instruct`](https://huggingface.co/Xylolabs/Falcon3-3B-Instruct-QC) (22L GQA) | `W4A16 + UINT8 KV + W8 head` (`1.63 GB` AR1+head / `1.24 GB` AR64) | phased | 212.83 | 5.86 | 170.6 | 196 | 52.4 | 3/3 top-1 (0.9960 cos); exact EN/math |
| [`LiquidAI/LFM2.5-VL-1.6B`](https://huggingface.co/Xylolabs/LFM2.5-VL-1.6B-QC) (Vision `384x384` + 16L Text) | `Vision W8A16` (`596.6 MB`) + `W4A16 + UINT8 KV` (`658.2 MB` AR1+head) | phased | 121.32 | 20.70 | 48.3 | 121 | 47.7 | Vision `761.9 ms` (`0.9537` cos); 4/4 exact VQA + EN/math/KO |
| [`LiquidAI/LFM2.5-VL-3B`](https://huggingface.co/Xylolabs/LFM2.5-VL-3B-QC) (Vision `384x384` + 30L Text) | `Vision W8A16` (`601.7 MB`) + `W4A16 + UINT8 KV` (`1.49 GB` AR1+head) | phased | 61.14 | 9.66 | 103.6 | 226 | 48.0 | Vision `776.7 ms` (`0.9724` cos); 4/4 exact VQA + EN/math/KO |
| [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-QC) (Vision `384x384` + 36L Text) | `Vision W8A16` (`560.7 MB`) + `W4A16 + L6/16/34/35-W8 + UINT8 KV` (`2.27 GB` AR1+head, 2-PD) | 0.43 | 85.06 | 4.28 | 233.5 | 439 | 50.0 | Vision `704.7 ms` (DeepStack + 3D M-RoPE); 4/4 top-1; exact VQA + EN/math(`391`)/KO |
| [`Qwen/Qwen3-4B`](https://huggingface.co/Xylolabs/Qwen3-4B-QC) (36L GQA) | `W4A16 + L6/16/34/35-W8 + UINT8 KV + W8 head` (`2.27 GB` AR1+head / `1.89 GB` AR64, 2-PD) | 0.41 | 79.00 | 4.25 | 235.4 | 379 | 51.2 | `8.97x` CPU `pp128` (`8.81`); 3/3 top-1; exact `Paris.`, `391`, `서울` |
| [`google/medgemma-2-E4B-it`](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-QC) (42L Hybrid + PLE) | `W4A16 + INT8 PLE + UINT8 KV + 2-part W8 head` (`2.72 GB` AR1+head / `2.08 GB` AR64, 2-PD) | 1.44 | 71.83 | 3.35 | 298.1 | 667 | 50.4 | 3/3 top-1 (`0.987–0.997` cos); exact clinical diabetes QA, `391`, `서울` |
| [`google/gemma-4-E4B-it`](https://huggingface.co/Xylolabs/gemma-4-E4B-it-QC) (42L Hybrid + PLE) | `W4A16 + L0..15-W8 + INT8 PLE + UINT8 KV + 2-part W8 head` (`2.91 GB` AR1+head / `2.26 GB` AR64, 2-PD) | 1.36 | 68.40 | 3.29 | 304.1 | 663 | 47.3 | `2.50x` CPU `pp128` (`27.32`); `0.994/0.963/0.995` cos; 3/3 exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-4B-Thinking-2507`](https://huggingface.co/Xylolabs/Qwen3-4B-Thinking-2507-QC) (36L GQA) | `W4A16 + L6/16/34/35-W8 + UINT8 KV + W8 head` (`2.27 GB` AR1+head / `1.89 GB` AR64, 2-PD) | 0.38 | 80.45 | 4.08 | 245.1 | 386 | 52.4 | 3/3 top-1 (`0.910/0.784/0.965` cos); exact CoT reasoning `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Xylolabs/Qwen3-4B-Instruct-2507-QC) (36L GQA) | `W4A16 + L6/16/32/34/35-W8 + UINT8 KV + W8 head` (`2.28 GB` AR1+head / `1.91 GB` AR64, 2-PD) | 0.43 | 79.59 | 4.17 | 239.9 | 380 | 49.6 | 3/3 top-1 (`0.970/0.958/0.985` cos); exact `Paris.`, `391`, `서울` |
| [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-QC) (32L GQA) | `W4A16 + L1-W8 + UINT8 KV + 2-part W8 head` (`4.06 GB` AR1+head / `3.55 GB` AR64, 3-PD) | 0.63 | 66.35 | 2.57 | 388.5 | 499 | 52.0 | 3/3 top-1 (`0.985/0.970/0.991` cos); exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-8B`](https://huggingface.co/Xylolabs/Qwen3-8B-QC) (36L GQA) | `W4A16 + L6/16/32..35-W8 + UINT8 KV + 2-part W8 head` (`4.27 GB` AR1+head / `3.66 GB` AR64, 4-PD) | 0.78 | 57.12 | 2.54 | 393.1 | 530 | 52.0 | `0.972/0.953/0.993` cos; 3/3 exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Xylolabs/Qwen3-VL-8B-Instruct-QC) (Vision `384x384` + 36L Text) | `Vision W8A16` (`760.7 MB`) + `W4A16 + L6/16/31..35-W8 + UINT8 KV` (`4.29 GB` AR1+head, 4-PD) | 0.91 | 62.73 | 2.55 | 391.4 | 609 | 52.4 | Vision `920.8 ms` (DeepStack + 3D M-RoPE); 4/4 top-1; exact chart VQA + `Paris.`, `391`, `서울` |
| [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-7B-Instruct-QC) (28L GQA) | `W4A16 + L3/4/25..27-W8 + UINT8 KV + 2-part W8 head` (`4.00 GB` AR1+head / `3.48 GB` AR64, 3-PD) | 0.57 | 72.85 | 2.79 | 357.9 | 424 | 52.0 | 3/3 top-1 (`0.896/0.833/0.981` cos); exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen2.5-Coder-7B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Coder-7B-Instruct-QC) (28L GQA) | `W4A16 + L3/26/27-W8 + UINT8 KV + 2-part W8 head` (`3.93 GB` AR1+head / `3.41 GB` AR64, 3-PD) | 0.60 | 73.21 | 2.92 | 342.1 | 418 | 52.0 | 3/3 top-1 (`0.984/0.978/0.977` cos); exact `Paris.`, `391`, `서울` |
| [`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`](https://huggingface.co/Xylolabs/DeepSeek-R1-Distill-Qwen-7B-QC) (28L GQA) | `W4A16 + L3/4/11/25..27-W8 + UINT8 KV + 2-part W8 head` (`4.03 GB` AR1+head / `3.51 GB` AR64, 3-PD) | 0.57 | 72.77 | 2.84 | 352.0 | 418 | 52.0 | 3/3 top-1 (`0.988/0.991/0.755` cos); exact CoT `Paris.`, `391`, `서울` |
| [`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`](https://huggingface.co/Xylolabs/DeepSeek-R1-Distill-Llama-8B-QC) (32L GQA) | `W4A16 + L1-W8 + UINT8 KV + 2-part W8 head` (`4.06 GB` AR1+head / `3.55 GB` AR64, 3-PD) | 0.63 | 66.68 | 2.51 | 398.1 | 504 | 52.0 | 3/3 top-1 (`0.966/0.958/0.980` cos); exact CoT `Paris.`, `391`, `Seoul` |
| [`Qwen/Qwen3-VL-8B-Thinking`](https://huggingface.co/Xylolabs/Qwen3-VL-8B-Thinking-QC) (Vision `384x384` + 36L Text) | `Vision W8A16` (`760.7 MB`) + `W4A16 + L6/16/31..35-W8 + UINT8 KV` (`4.29 GB` AR1+head, 4-PD) | 1.49 | 61.41 | 2.61 | 383.2 | 604 | 52.0 | Vision `924.3 ms` (pool `0.962`, DeepStack `0.984–0.995`); 4/4 top-1; exact chart VQA + CoT |
| [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/Xylolabs/Mistral-7B-Instruct-v0.3-QC) (32L GQA) | `W4A16 + L1/30/31-W8 + UINT8 KV + W8 head` (`3.73 GB` AR1+head / `3.61 GB` AR64, 3-PD) | 0.61 | 66.26 | 2.73 | 366.3 | 391 | 53.2 | `0.971/0.983/0.950` cos (3/3 top-5); exact `Paris.`, `100 °C`, `46`, `Seoul` |
| [`kakaocorp/kanana-1.5-8b-instruct-2505`](https://huggingface.co/Xylolabs/kanana-1.5-8b-instruct-2505-QC) (32L GQA) | `W4A16 + L5/11/21/30/31-W8 + UINT8 KV + 2-part W8 head` (`4.18 GB` AR1+head / `3.67 GB` AR64, 4-PD) | 0.74 | 61.96 | 2.53 | 395.7 | 580 | 51.6 | 3/3 top-1 (`0.996/0.967/0.994` cos); exact `Paris.`, `391`, `서울` |
| [`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`](https://huggingface.co/Xylolabs/DeepSeek-R1-0528-Qwen3-8B-QC) (36L GQA) | `W4A16 + L2/3/6/16/32..35-W8 + UINT8 KV + 2-part W8 head` (`4.32 GB` AR1+head / `3.71 GB` AR64, 4-PD) | 0.86 | 56.51 | 2.56 | 391.2 | 555 | 49.3 | 3/3 top-1 (`0.955/0.957/0.954` cos); exact CoT `Paris`, `23*17`, `Seoul` |
| [`Qwen/Qwen3-14B`](https://huggingface.co/Xylolabs/Qwen3-14B-QC) (40L GQA, 14.8B) | `W4A16 + L6/19/35..39-W8 + UINT8 KV + 3-part W8 head` (`7.73 GB` AR1+head / `6.97 GB` AR64, 6-PD) | 1.08 | 33.51 | 1.41 | 707.3 | 256 | 52.0 | 3/3 top-1 (`0.990/0.938/0.991` cos); exact `Paris.`, `391`, `서울` |
| [`microsoft/phi-4`](https://huggingface.co/Xylolabs/phi-4-QC) (40L GQA, 14.7B) | `W4A16 + L37-W8 + UINT8 KV + 2-part W8 head` (`7.41 GB` AR1+head / `6.91 GB` AR64, 6-PD) | 1.23 | 36.74 | 1.42 | 706.7 | 668 | 52.0 | 3/3 top-1 (`0.990/0.992/0.992` cos); exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen2.5-Coder-14B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Coder-14B-Instruct-QC) (48L GQA, 14.7B) | `W4A16 + L4/5/27/44..47-W8 + UINT8 KV + 3-part W8 head` (`7.66 GB` AR1+head / `6.96 GB` AR64, 6-PD) | 1.09 | 33.46 | 1.39 | 718.5 | 669 | 51.2 | `0.993/0.993/0.993` cos (3/3 top-5); exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen2.5-14B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-14B-Instruct-QC) (48L GQA, 14.7B) | `W4A16 + L4/5/6/44..47-W8 + UINT8 KV + 3-part W8 head` (`7.66 GB` AR1+head / `6.96 GB` AR64, 6-PD) | 1.22 | 33.29 | 1.42 | 705.3 | 619 | 51.2 | 3/3 top-1 (`0.975/0.955/0.983` cos); exact `Paris.`, `391`, `서울` |
| [`microsoft/Phi-4-reasoning-plus`](https://huggingface.co/Xylolabs/Phi-4-reasoning-plus-QC) (40L GQA, 14.7B) | `W4A16 + L32/37-W8 + UINT8 KV + 2-part W8 head` (`7.45 GB` AR1+head / `6.96 GB` AR64, 6-PD) | 1.18 | 37.08 | 1.40 | 716.8 | 668 | 51.2 | 3/3 top-1 (`0.961/0.960/0.980` cos); exact `Paris.`, `391`, `서울` |
| [`deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`](https://huggingface.co/Xylolabs/DeepSeek-R1-Distill-Qwen-14B-QC) (48L GQA, 14.7B) | `W4A16 + L4/5/6/44..47-W8 + UINT8 KV + 3-part W8 head` (`7.66 GB` AR1+head / `6.96 GB` AR64, 6-PD) | 1.14 | 33.43 | 1.41 | 708.6 | 671 | 51.2 | `0.981/0.922/0.982` cos (3/3 top-5); exact CoT `Paris`, `391`, `서울` |
| [`mistralai/Mistral-Nemo-Instruct-2407`](https://huggingface.co/Xylolabs/Mistral-Nemo-Instruct-2407-QC) (40L GQA, 12.2B) | `W4A16 + L0/2/13-W8 + UINT8 KV + 2-part W8 head` (`6.26 GB` AR1+head / `5.61 GB` AR64, 5-PD) | 0.92 | 42.94 | 1.76 | 568.0 | 660 | 50.8 | `0.842/0.858/0.938` cos; exact `Paris.`, `391`, `서울` |
| [`NousResearch/Hermes-3-Llama-3.1-8B`](https://huggingface.co/Xylolabs/Hermes-3-Llama-3.1-8B-QC) (32L GQA) | `W4A16 + L1-W8 + UINT8 KV + 2-part W8 head` (`4.06 GB` AR1+head / `3.55 GB` AR64, 3-PD) | 0.65 | 65.74 | 2.60 | 384.9 | 488 | 51.6 | 3/3 top-1 (`0.951/0.918/0.970` cos); exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen2.5-7B-Instruct-1M`](https://huggingface.co/Xylolabs/Qwen2.5-7B-Instruct-1M-QC) (28L GQA) | `W4A16 + L3/4/25..27-W8 + UINT8 KV + 2-part W8 head` (`4.00 GB` AR1+head / `3.48 GB` AR64, 3-PD) | 0.69 | 74.22 | 2.72 | 367.5 | 406 | 51.2 | 3/3 top-1 (`0.921/0.868/0.984` cos); exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen2.5-Math-7B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Math-7B-Instruct-QC) (28L GQA) | `W4A16 + L4/11/25..27-W8 + UINT8 KV + 2-part W8 head` (`4.00 GB` AR1+head / `3.48 GB` AR64, 3-PD) | 0.59 | 72.89 | 2.84 | 351.8 | 410 | 51.2 | 3/3 top-1 (`0.790/0.961/0.983` cos); exact `Paris.` & LaTeX math |
| [`Qwen/Qwen3-VL-4B-Thinking`](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Thinking-QC) (Vision `384x384` + 36L Text) | `Vision W8A16` (`560.7 MB`) + `W4A16 + L6/16/34/35-W8 + UINT8 KV` (`2.27 GB` AR1+head, 2-PD) | 0.63 | 84.82 | 4.25 | 235.5 | 430 | 45.3 | Vision `706.6 ms` (pool `0.964`, DeepStack `0.985–0.997`); 4/4 top-1; exact chart VQA + CoT |
| [`microsoft/Phi-3.5-mini-instruct`](https://huggingface.co/Xylolabs/Phi-3.5-mini-instruct-QC) (32L MHA, 3.8B) | `W4A16 + L2/4/13/25/29..31-W8 + UINT8 KV + W8 head` (`2.02 GB` AR1+head / `1.93 GB` AR64, 2-PD) | 0.48 | 98.77 | 2.67 | 374.4 | 442 | 45.7 | `0.847/0.990/0.972` cos (3/3 top-5); exact `Paris`, `391`, `서울` |
| [`microsoft/Phi-4-mini-reasoning`](https://huggingface.co/Xylolabs/Phi-4-mini-reasoning-QC) (32L GQA, 3.8B) | `W8A16 + UINT8 KV + 2-part W8 head` (`3.85 GB` AR1+head / `3.24 GB` AR64, 3-PD) | 0.55 | 75.98 | 2.85 | 351.1 | 484 | 52.0 | 3/3 top-1 (`0.960/0.848/0.993` cos); exact CoT `Paris.`, `391`, `3x+7=22 -> x=5`, `서울` |
| [`allenai/Llama-3.1-Tulu-3-8B`](https://huggingface.co/Xylolabs/Llama-3.1-Tulu-3-8B-QC) (32L GQA, 8B) | `W4A16 + L1-W8 + UINT8 KV + 2-part W8 head` (`4.06 GB` AR1+head / `3.55 GB` AR64, 3-PD) | 0.56 | 66.74 | 2.51 | 398.4 | 504 | 54.0 | `0.951/0.949/0.980` cos (3/3 top-5); exact `Paris`, `391`, `서울` |
| [`kakaocorp/kanana-1.5-2.1b-instruct-2505`](https://huggingface.co/Xylolabs/kanana-1.5-2.1b-instruct-2505-QC) (32L GQA, 2.1B) | `W4A16 + L2/12/31-W8 + UINT8 KV + W8 head` (`1.19 GB` AR1+head / `969.9 MB` AR64) | 0.09 | 147.97 | 6.21 | 161.0 | 271 | 50.4 | 3/3 top-1 (`0.986/0.948/0.976` cos); exact `Paris.`, `391`, `서울` |
| [`nvidia/Llama-3.1-Nemotron-Nano-8B-v1`](https://huggingface.co/Xylolabs/Llama-3.1-Nemotron-Nano-8B-v1-QC) (32L GQA, 8B) | `W4A16 + L1/31-W8 + UINT8 KV + 2-part W8 head` (`4.09 GB` AR1+head / `3.58 GB` AR64, 3-PD) | 0.56 | 65.51 | 2.58 | 387.6 | 501 | 52.0 | 2/3 top-1, 3/3 top-5 (`0.619/0.790/0.985` cos); exact `Paris.`, `391`, `서울` |
| [`ibm-granite/granite-4.0-micro`](https://huggingface.co/Xylolabs/granite-4.0-micro-QC) (40L GQA, 3.4B) | `W4A16 + L1/6/38/39-W8 + UINT8 KV + W8 head` (`1.89 GB` AR1+head / `1.64 GB` AR64, 2-PD) | 0.42 | 82.25 | 5.33 | 187.7 | 334 | 50.8 | 3/3 top-1 (`0.987/0.961/0.992` cos); exact `Paris.`, `391`, `서울` |
| [`ibm-granite/granite-3.3-2b-instruct`](https://huggingface.co/Xylolabs/granite-3.3-2b-instruct-QC) (40L GQA, 2.5B) | `W4A16 + L2/3/8/38/39-W8 + UINT8 KV + W8 head` (`1.37 GB` AR1+head / `1.28 GB` AR64) | 0.09 | 122.18 | 7.06 | 141.7 | 136 | 47.3 | 2/3 top-1, 3/3 top-5 (`0.960/0.929/0.956` cos); exact `Paris.`, `x=5`, `391`, `서울` |
| [`tiiuae/Falcon3-7B-Instruct`](https://huggingface.co/Xylolabs/Falcon3-7B-Instruct-QC) (28L GQA, 7.4B) | `W4A16 + UINT8 KV + W8 head` (`3.75 GB` AR1+head / `3.35 GB` AR64, 3-PD) | 0.57 | 81.72 | 2.94 | 340.1 | 413 | 50.4 | 2/3 top-1, 3/3 top-5 (`0.999/0.997/1.000` cos); exact `Paris.`, `391.`, FR `Paris.` |
| [`nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1`](https://huggingface.co/Xylolabs/Llama-3.1-Nemotron-Nano-4B-v1.1-QC) (32L GQA, 4.5B) | `W4A16 + L1/31-W8 + UINT8 KV + W8 head` (`2.30 GB` AR1+head / `1.92 GB` AR64, 2-PD) | 0.42 | 86.26 | 3.93 | 254.1 | 412 | 48.9 | 2/3 top-1, 3/3 top-5 (`0.927/0.793/0.971` cos); exact `Paris.`, `x=5`, CoT `23*17`, `서울` |
| [`tiiuae/Falcon3-10B-Instruct`](https://huggingface.co/Xylolabs/Falcon3-10B-Instruct-QC) (40L GQA, 10.3B) | `W4A16 + UINT8 KV + W8 head` (`5.18 GB` AR1+head / `4.79 GB` AR64, 4-PD) | 0.80 | 57.69 | 2.14 | 467.3 | 516 | 53.2 | 3/3 top-1 (`0.999/0.996/1.000` cos); exact `Paris.`, `391.`, FR `Paris.` |
| [`ibm-granite/granite-3.3-8b-instruct`](https://huggingface.co/Xylolabs/granite-3.3-8b-instruct-QC) (40L GQA, 8.2B) | `W4A16 + L2/4/5/19/26/35..39-W8 + UINT8 KV + W8 head` (`4.41 GB` AR1+head / `4.23 GB` AR64, 3-PD) | 0.64 | 54.53 | 2.46 | 406.4 | 386 | 52.0 | 3/3 top-1 (`0.979/0.948/0.980` cos); exact `Paris.`, `391.`, `서울` |
| [`Qwen/Qwen2.5-14B-Instruct-1M`](https://huggingface.co/Xylolabs/Qwen2.5-14B-Instruct-1M-QC) (48L GQA, 14.7B) | `W4A16 + L4/5/6/44..47-W8 + UINT8 KV + 2-part W8 head` (`7.66 GB` AR1+head / `6.96 GB` AR64, 6-PD) | 1.14 | 31.72 | 1.42 | 702.5 | 323 | 51.2 | 3/3 top-1 (`0.979/0.945/0.994` cos); exact `Paris.`, `391`, `서울` |
| [`ibm-granite/granite-3.2-8b-instruct`](https://huggingface.co/Xylolabs/granite-3.2-8b-instruct-QC) (40L GQA, 8.2B) | `W4A16 + L2/4/5/19/26/35..39-W8 + UINT8 KV + W8 head` (`4.41 GB` AR1+head / `4.23 GB` AR64, 3-PD) | 0.62 | 55.75 | 2.48 | 402.8 | 393 | 47.7 | 2/3 top-1, 3/3 top-5 (`0.911/0.920/0.990` cos); exact `Paris.`, `391.`, `서울` |
| [`Qwen/Qwen2-7B-Instruct`](https://huggingface.co/Xylolabs/Qwen2-7B-Instruct-QC) (28L GQA, 7.6B) | `W4A16 + L3/26/27-W8 + UINT8 KV + 2-part W8 head` (`3.93 GB` AR1+head / `3.41 GB` AR64, 3-PD) | 0.62 | 73.41 | 2.81 | 355.4 | 401 | 49.6 | 3/3 top-1 (`0.815/0.954/0.991` cos); exact `Paris.`, `391`, `서울` |
| [`NousResearch/Hermes-3-Llama-3.2-3B`](https://huggingface.co/Xylolabs/Hermes-3-Llama-3.2-3B-QC) (28L GQA, 3.2B) | `W4A16 + L1/27-W8 + UINT8 KV + W8 head` (`1.84 GB` AR1+head / `1.46 GB` AR64, 2-PD) | 0.53 | 110.98 | 4.68 | 213.8 | 410 | 52.0 | 3/3 top-1 (`0.966/0.954/0.981` cos); exact `Paris.`, `391.`, `서울` |
| [`01-ai/Yi-1.5-9B-Chat`](https://huggingface.co/Xylolabs/Yi-1.5-9B-Chat-QC) (48L GQA, 8.8B) | `W4A16 + L1/8/47-W8 + UINT8 KV + W8 head` (`4.51 GB` AR1+head / `4.26 GB` AR64, 4-PD) | 0.71 | 68.01 | 2.83 | 353.7 | 491 | 57.1 | 3/3 top-1 (`0.938/0.940/0.949` cos); exact `Paris.`, `391.`, `서울` |
| [`mistralai/Mistral-7B-Instruct-v0.2`](https://huggingface.co/Xylolabs/Mistral-7B-Instruct-v0.2-QC) (32L GQA, 7.2B) | `W4A16 + L1/30/31-W8 + UINT8 KV + W8 head` (`3.73 GB` AR1+head / `3.61 GB` AR64, 3-PD) | 0.70 | 65.66 | 2.72 | 367.4 | 396 | 55.9 | 3/3 top-1 (`0.960/0.982/0.980` cos); exact `Paris.`, `100 °C`, `46`, `Seoul` |
| [`microsoft/Phi-3-mini-4k-instruct`](https://huggingface.co/Xylolabs/Phi-3-mini-4k-instruct-QC) (32L MHA, 3.8B) | `W4A16 + L2/4/13/25/29/31-W8 + UINT8 KV + W8 head` (`2.00 GB` AR1+head / `1.91 GB` AR64, 2-PD) | 0.46 | 97.19 | 2.62 | 381.9 | 452 | 54.3 | 3/3 top-1 (`0.999/0.999/0.999` cos); exact `Paris.`, `391`, `서울특별시` |
| [`microsoft/Phi-3-mini-128k-instruct`](https://huggingface.co/Xylolabs/Phi-3-mini-128k-instruct-QC) (32L MHA, 3.8B) | `W4A16 + L2/4/25/29/31-W8 + UINT8 KV + W8 head` (`1.99 GB` AR1+head / `1.90 GB` AR64, 2-PD) | 0.45 | 98.19 | 2.65 | 376.8 | 448 | 54.3 | 2/3 top-1, 3/3 top-5 (`0.989/0.997/0.997` cos); exact `Paris.`, `391`, `서울` |
| [`deepseek-ai/deepseek-coder-6.7b-instruct`](https://huggingface.co/Xylolabs/deepseek-coder-6.7b-instruct-QC) (32L MHA, 6.7B) | `W4A16 + L2/11/29/31-W8 + UINT8 KV + W8 head` (`3.49 GB` AR1+head / `3.36 GB` AR64, 3-PD) | 0.65 | 60.27 | 1.85 | 541.7 | 586 | 54.7 | 3/3 top-1 (`0.994/0.996/0.997` cos); exact Python `is_prime`, `O(log n)`, `서울` |
| [`ibm-granite/granite-3.1-8b-instruct`](https://huggingface.co/Xylolabs/granite-3.1-8b-instruct-QC) (40L GQA, 8.2B) | `W4A16 + L2/4/5/19/26/35..39-W8 + UINT8 KV + W8 head` (`4.41 GB` AR1+head / `4.23 GB` AR64, 3-PD) | 0.60 | 54.55 | 2.48 | 403.9 | 409 | 56.7 | 3/3 top-1 (`0.863/0.973/0.993` cos); exact `Paris.`, `391`, `서울` |
| [`allenai/Llama-3.1-Tulu-3-8B-DPO`](https://huggingface.co/Xylolabs/Llama-3.1-Tulu-3-8B-DPO-QC) (32L GQA, 8.0B) | `W4A16 + L1-W8 + UINT8 KV + 2-part W8 head` (`4.06 GB` AR1+head / `3.55 GB` AR64, 3-PD) | 0.60 | 66.51 | 2.54 | 393.1 | 501 | 55.5 | 1/3 top-1, 3/3 top-5 (`0.958/0.953/0.977` cos); exact `Paris.`, `391`, `서울` |
| [`nvidia/AceReason-Nemotron-7B`](https://huggingface.co/Xylolabs/AceReason-Nemotron-7B-QC) (28L GQA, 7.6B) | `W4A16 + L3/4/11/25..27-W8 + UINT8 KV + 2-part W8 head` (`4.03 GB` AR1+head / `3.51 GB` AR64, 3-PD) | 0.54 | 72.14 | 2.84 | 351.5 | 414 | 55.9 | 2/3 top-1, 3/3 top-5 (`0.993/0.993/0.902` cos); clean `</think>` exact `Paris.`, `391`, `서울` |
| [`deepseek-ai/deepseek-llm-7b-chat`](https://huggingface.co/Xylolabs/deepseek-llm-7b-chat-QC) (30L MHA, 6.9B) | `W4A16 + L1/27/29-W8 + UINT8 KV + W8 head` (`3.55 GB` AR1+head / `3.14 GB` AR64, 3-PD) | 0.63 | 61.89 | 1.91 | 524.7 | 608 | 55.1 | 3/3 top-1 (`0.976/0.984/0.973` cos); exact `Paris.`, `100 °C`, `42`, `factorial(n)`, `서울` |
| [`microsoft/Phi-3-medium-4k-instruct`](https://huggingface.co/Xylolabs/Phi-3-medium-4k-instruct-QC) (40L GQA, 14.0B) | `W4A16 + L5/17/31..33/38/39-W8 + UINT8 KV + W8 head` (`7.33 GB` AR1+head / `7.19 GB` AR64, 6-PD) | 1.10 | 31.80 | 1.41 | 707.0 | 481 | 56.7 | 2/3 top-1, 3/3 top-5 (`0.992/0.992/0.988` cos); exact `Paris.`, `391.`, `서울` |

### Autonomous driving (100% HTP v68)

The published `Xylolabs/openpilot-QC` binaries on board 1 (performance governor), `onnxruntime 1.32.0` + `onnxruntime-qnn 2.9.0` (QNN 2.53.0), `burst`, 2026-12-21. Latency is the median of 3 interleaved rounds of 5 warmups + 50 `sess.run` calls with float32 inputs and outputs, so it includes the host copy and FastRPC (about 0.8-1.1 ms of the camera graphs' wall time); after 100 warmups and 300 runs the same binaries sustain 251.3 / 479.4 FPS (Super Leicht 2) and 142.7 / 205.8 FPS (Springbock). Scarab has the same weights as Springbock.

| Model | Precision / Artifact | Median latency (ms) | Throughput | Cosine vs FP32 | Parity | RSS (MB) | Temp (C) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QC) (DM) | `W8A16` per-channel (`5.95 MB`) | 3.257 | 307.0 FPS | 0.995365 | 4 held-out Kia EV6 frames | 130.2 | 46.5 |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QC) (DM) | `W8A8` per-channel (`5.73 MB`) | 2.072 | 482.6 FPS | 0.986699 | 4 held-out Kia EV6 frames | 127.1 | 45.3 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QC) (Driving) | `W8A16` per-channel (`42.68 MB`) | 6.409 | 156.0 FPS | 0.999769 | 4 held-out Kia EV6 frames | 125.7 | 48.8 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QC) (Driving) | `W8A8` per-channel (`42.47 MB`) | 4.059 | 246.4 FPS | 0.974535 | 4 held-out Kia EV6 frames | 125.7 | 46.5 |

### Speech recognition and multimodal towers (100% HTP v68)

| Model | Precision / Artifact | Encoder (ms) | Decode (tok/s) | RTF | RSS (MB) | Temp (C) | Date | Parity / input |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-QC) (32L + 4L) | `W8A16` + `UINT16` KV (`1.09 GB`) | 1,480.2 | 27.24 | 0.105 (30 s) | 256 | 56.2 | 2026-12-22 | WER 2.39% on 207 LibriSpeech clips (FP32 2.28%); CER 3.12% on 100 Korean FLEURS clips (FP32 3.06%) |
| [`distil-whisper/distil-large-v3.5`](https://huggingface.co/Xylolabs/distil-large-v3.5-QC) (32L + 2L) | `W8A16` + `UINT16` KV (`1.13 GB`) | 5,275.1 | 31.62 | 0.211 (30 s) | 171 | 48.5 | 2026-12-19 | 3/3 clean LibriSpeech transcripts |
| [`openai/whisper-large-v3`](https://huggingface.co/Xylolabs/whisper-large-v3-QC) (32L + 32L) | `W8A16` + `UINT16` KV (`1.96 GB`, phased) | 5,695.1 | 3.79 | 0.5802 (30 s) | 682 | 51.9 | 2026-12-15 | Char-exact EN & KO vs FP32 |
| [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Xylolabs/Qwen3-ASR-1.7B-QC) (Audio `8 s` + 28L) | `W8A16` + `UINT8` KV (`2.10 GB`, phased) | 204.2 | 7.92 | 0.4408 (8 s) | 207 | 49.6 | 2026-12-15 | Audio cos `0.9962`; exact KO & EN transcripts |
| `kanana-2-o-1.3b` Audio Tower v2 | `W8A16` (`121.8 MB` QNN ctx) | 63.9 | - | 0.0125 (5.12 s) | - | 48.9 | 2026-12-13 | 0.9907 cos vs FP32 |
| `kanana-2-o-1.3b` Vision Tower v2 | `W8A16` (`129.2 MB` QNN ctx) | 748.3 | - | - | - | 48.9 | 2026-12-13 | 0.9860 cos vs FP32 (`384x384` image) |

End-to-end omnimodal pipelines running 100% on HTP v68 (`50.0 to 51.6 C`): Vision+Text (`757.5 ms` vision + `122.8` tokens per second prefill), Audio+Text spoken Korean QA (`64.5 ms` audio + `107.6` tokens per second prefill), and Korean ASR (`66.1 ms` audio).

### Vendor-prebuilt NPU speech reference (Qualcomm AI Hub)

Kept strictly as a speech baseline alongside Kryo CPU runs (not a Xylolabs port; see [methodology.md](methodology.md#execution-rules)). Qualcomm AI Hub precompiled `w8a16` (`qualcomm_qcs6490`, `v0.63.0`) on `onnxruntime 1.27.0` + `onnxruntime-qnn 2.6.0` (QAIRT `2.50.40`), `burst`, 40 Korean utterances (fanless with airflow).

| Model | Precision | Runtime | Mean latency (ms) | RTF | CER (%) | RSS (GB) | Peak temp (C) | Date | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Whisper-small | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (burst) | 584 | 0.34 | 12.6 | 0.36 | 63 | 2026-10-04 | 40 Korean utterances; decoder ~23 ms per token |
| Whisper-large-v3-turbo | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (burst) | 1546 | 0.90 | 3.1 | 0.84 | 63 | 2026-10-04 | 40 Korean utterances; fixed 30 s encoder window |
| Whisper-large-v3-turbo (encoder 30 s) | AI Hub `w8a16` | `onnxruntime-qnn` 2.6.0 (burst) | 1341-1366 | - | - | - | - | 2026-10-07 | 4-minute steady-state alongside 8-core CPU load with fan |

## Kryo CPU offline speech recognition

40 Korean utterances (6 voice variants, ~1.7 s mean, 2026-10-04), pinned to the four big Cortex-A78 cores (`taskset -c 4-7`); eight threads across all cores was slower and hotter for every model.

| Model | Target | Precision | Runtime | Mean latency (ms) | RTF | CER (%) | RSS (GB) | Peak temp (C) | Date |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SenseVoice-Small (2024-07-17) | Kryo CPU (4 big cores) | int8 | `sherpa-onnx` 1.13.8 | 79 | 0.046 | 8.9 | 0.40 | 69 | 2026-10-04 |
| Moonshine-tiny-ko | Kryo CPU (2 big cores) | quantized | `sherpa-onnx` 1.13.8 | 92 | 0.053 | 13.1 | 0.25 | 61 | 2026-10-04 |
| Dolphin-base-CTC | Kryo CPU (4 big cores) | int8 | `sherpa-onnx` 1.13.8 | 64 | 0.037 | 18.3 | 0.24 | 76 | 2026-10-04 |
| Zipformer-Korean-offline | Kryo CPU (2 big cores) | int8 | `sherpa-onnx` 1.13.8 | 72 | 0.042 | 30.7 | 0.22 | 66 | 2026-10-04 |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | int8 | `sherpa-onnx` 1.13.8 | 996 | 0.58 | 5.1 | 1.60 | 83 | 2026-10-04 |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | GGUF `Q4_K_M` | `llama.cpp` `11fe021` `llama-server` | 786 | 0.46 | 4.2 | 1.60 | 87 | 2026-10-04 |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | GGUF `Q8_0` | `llama.cpp` `11fe021` `llama-server` | 860 | 0.50 | 3.1 | 2.10 | 85 | 2026-10-04 |
| Whisper-base | Kryo CPU (4 big cores) | GGUF `q8_0` | `whisper.cpp` | 943 | 0.55 | 8.4 | 0.18 | 84 | 2026-10-04 |
| Whisper-small | Kryo CPU (4 big cores) | GGUF `q8_0` | `whisper.cpp` | 3038 | 1.76 | 5.6 | 0.43 | 88 | 2026-10-04 |

## Kryo CPU real-time speech recognition (speaking pace)

End-of-speech to final text latency replayed in real time, including ~275 ms Silero VAD hangover (zero missed, split, or false turns across all four runs).

| Pipeline | Target | Precision | Mean latency (ms) | CER (%) | Conditions |
| --- | --- | --- | ---: | ---: | --- |
| SenseVoice-Small | Kryo CPU (4 big cores) | int8 | 274 | 7.0 | Speaking pace incl. ~275 ms VAD wait; p95 379 ms |
| SenseVoice-Small | Kryo CPU (2 little cores) | int8 | 641 | 7.0 | Speaking pace; p95 890 ms |
| Qwen3-ASR-0.6B | Kryo CPU (4 big cores) | GGUF `Q4_K_M` | 978 | 3.3 | Speaking pace; p95 1464 ms |
| SenseVoice + Qwen3-ASR refine | Kryo CPU (4 big cores) | int8 + `Q4_K_M` | 286 | 3.1 | Fast draft 286 ms (CER 7.0%), refined 1153 ms (p95 1684 ms, CER 3.1%) |

## Kryo CPU text-to-speech

Four-sentence Korean paragraph (12.4 s for Piper, 13.3 s for Supertonic 3) and a short command on 4 big cores; round-trip CER transcribed with Qwen3-ASR and SenseVoice FP32.

| Model | Precision | Runtime | First sentence (ms) | Sentence RTF | Round-trip CER (%) | Peak temp (C) | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Piper KSS (`ko_KR-kss-medium`) | fp32 | `onnxruntime` / `piper-tts` | 274 | 0.082 | 13-15 | - | First sentence 274 ms; short command 86 ms; 1.0 s for 12.4 s paragraph |
| Supertonic 3 | int8 | `sherpa-onnx` | 1400 | 0.42 | 4.5-8.6 | 91-97 | First sentence 1.4 s; short command 705 ms; 4.5 s for 13.3 s paragraph |
| Supertonic 3 | fp32 | `onnxruntime` (official) | 1400 | 0.41 | 5.5-7.2 | 91-97 | First sentence 1.4 s; short command 661 ms; 4.6 s for 13.3 s paragraph |

25-minute simultaneous soak (SenseVoice small int8 on 2 big threads + Supertonic 3 int8 on 4 big threads): 170 iterations, flat STT latency (107 to 113 ms mean, 225 ms max), constant 4.5 s paragraph synthesis, zero throttling, 765 MB peak RSS, 97.4 C peak.

## Kryo CPU local LLMs

`llama.cpp` compiled for ARMv8.2-A `dotprod`, `fp16`, and KleidiAI (`llama.cpp` Hexagon backend requires HTP v73+; OpenCL does not support Adreno 643).

| Model | Precision | Target | Runtime | Test coordinate | Prefill (tok/s) | Decode (tok/s) | First token (ms) | Date | Conditions |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Kanana-2-o-1.3b | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 86.38 | 19.71 | - | 2026-12-13 | 4 big Cortex-A78 cores |
| Nanbeige4.3-3B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 18.57 | 4.24 | - | 2026-12-13 | 4 big Cortex-A78 cores |
| MiniCPM5-1B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 96.83 | 25.82 | - | 2026-12-14 | 4 big Cortex-A78 cores (`80.2 C`) |
| MiniCPM5-2B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 29.76 | 10.22 | - | 2026-12-14 | 4 big Cortex-A78 cores (`81.4 C`) |
| LFM3-1.7B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 25.41 | 12.00 | - | 2026-12-14 | 4 big Cortex-A78 cores (`82.2 C`) |
| Qwen3-1.7B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 65.22 | 14.07 | - | 2026-12-14 | 4 big Cortex-A78 cores (`78.7 C`) |
| Llama-3.2-3B-Instruct | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 28.55 | 7.61 | - | 2026-12-14 | 4 big Cortex-A78 cores (`81.4 C`) |
| Qwen3-4B | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 8.81 | 5.11 | - | 2026-12-14 | 4 big Cortex-A78 cores (`84.5 C`) |
| gemma-4-E2B-it | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 105.14 | 8.01 | - | 2026-12-14 | 4 big Cortex-A78 cores (`70.5 C`) |
| gemma-4-E4B-it | GGUF `Q4_K_M` | Kryo CPU (4 big cores) | `llama.cpp b13171` | `pp128 / tg32 d0` | 27.32 | 4.35 | - | 2026-12-14 | 4 big Cortex-A78 cores (`73.6 C`) |
| Qwen3.5-0.8B | GGUF `Q4_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg / short-prompt pp | 124-154 | 18.90 | 270 | 2026-10-08 | 4 threads: 18.7; first spoken chunk 0.82 s |
| Qwen3.5-2B | GGUF `Q4_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg / short-prompt pp | 61-78 | 8.80 | 500 | 2026-10-08 | 4 threads: 9.0; first spoken chunk 1.59 s |
| Qwen3-1.7B | GGUF `Q4_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg | - | 9.00 | 440 | 2026-10-08 | Requantized from Q8_0; first spoken chunk 1.47 s |
| Qwen3-1.7B | GGUF `Q8_0` | Kryo CPU (3 big cores) | `llama.cpp b9acf13` | `llama-bench` default tg | - | 5.00 | 550 | 2026-10-08 | First spoken chunk 2.64 s |

## Same-set comparison against Raspberry Pi 5

Identical speech scripts on QCS6490 DragonWing (Radxa Dragon Q6A) and Raspberry Pi 5 (4 x Cortex-A76 at 2.8 GHz, 8 GB RAM).

| Workload | Dataset | Raspberry Pi 5 | QCS6490 DragonWing (Kryo CPU) |
| --- | --- | --- | --- |
| SenseVoice-Small int8, 4 threads | 40 Korean utterances (~1.7 s) | 119 ms (RTF of 0.069) | 79 ms (RTF of 0.046) |
| `whisper.cpp` base `q8_0`, 4 threads | 40 Korean utterances (~1.7 s) | RTF of 0.88 | RTF of 0.55 |
| Qwen3-ASR-0.6B int8, 2 threads | 40 Korean utterances (~1.7 s) | RTF of 1.00 | RTF of 0.68 |
| Piper KSS fp32, best thread count | Korean 4-sentence paragraph (12.4 s) | RTF of 0.159 | RTF of 0.082 |
| Supertonic 3 int8, best thread count | Korean 4-sentence paragraph (13.3 s) | RTF of 0.61 | RTF of 0.42 |

System CPU and memory microbenchmarks (`7-Zip`, `openssl speed`, `stress-ng --stream`, 2026-10-07):

| Microbenchmark | Raspberry Pi 5 (2.8 GHz) | QCS6490 DragonWing | Ratio (DragonWing / Pi 5) |
| --- | ---: | ---: | ---: |
| 7-Zip single-thread (MIPS) | 4,504 | 4,146 | 0.92 |
| 7-Zip all-thread (MIPS) | 13,937 | 18,055 | 1.30 |
| SHA-256 single-thread (KB/s) | 1,737,916 | 1,700,643 | 0.98 |
| AES-128-GCM single-thread (KB/s) | 2,664,595 | 2,766,422 | 1.04 |
| Memory stream read / write (MB/s) | 3,677 / 2,451 | 9,290 / 6,193 | 2.53 |
