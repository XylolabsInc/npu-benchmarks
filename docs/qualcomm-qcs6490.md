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

Compiled and quantized by Xylolabs and run 100% on Hexagon HTP v68 (`onnxruntime 1.27.0`, `onnxruntime-qnn 2.9.0` [QNN `2.53.0`], `burst`, `disable_cpu_ep_fallback=1`, 2026-12-13 to 2026-12-17). All 251 published Qualcomm Hexagon NPU builds are indexed in the [QC NPU collection](https://huggingface.co/collections/Xylolabs/qc-npu-6b20b3ad5ccd0c43fe27dd87).

### Full-model LLMs (`ctx_len=1024`, `pp128 / tg32 d0`)

| Model | Precision / Context binaries | Load (s) | pp128 (tok/s) | tg32 (tok/s) | Decode (ms/tok) | RSS (MB) | Temp (C) | Parity & speedup vs 4x Kryo A78 CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-QC) (30L GQA) | `W8A16 + UINT8 KV + W8 head` (`138 MB` AR1+head / `111 MB` AR64) | 0.71 | 527.43 | 57.40 | 17.4 | 130 | 47.3 | 3/3 top-1 match (mean cosine `0.9998` vs BF16) |
| [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-QC) (24L GQA) | `W8A16 + UINT8 KV + W8 head` (`499 MB` AR1+head / `368 MB` AR64) | 1.66 | 455.18 | 25.54 | 39.2 | 169 | 48.0 | 3/3 exact live EN/math/KO outputs on silicon |
| [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/Xylolabs/SmolLM2-360M-Instruct-QC) (32L GQA) | `W8A16 + UINT8 KV + W8 head` (`367 MB` AR1+head / `322 MB` AR64) | 1.38 | 368.07 | 23.92 | 41.8 | 126 | 47.3 | 3/3 top-1 match (mean cosine `0.9974` vs BF16) |
| [`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/Xylolabs/TinyLlama-1.1B-Chat-v1.0-QC) (22L GQA) | `W4A16 + UINT8 KV + W8 head` (`555 MB` AR1+head / `493 MB` AR64) | 1.96 | 503.36 | 22.99 | 43.5 | 121 | 53.5 | 3/3 top-1 match (mean cosine `0.9770` vs BF16) |
| [`openbmb/MiniCPM5-1B`](https://huggingface.co/Xylolabs/MiniCPM5-1B-QC) (24L GQA) | `W4A16 + L4-W8 + UINT8 KV + W8 head` (`550 MB` AR1+head / `350 MB` AR64) | 1.22 | 611.27 | 22.04 | 45.4 | 176 | 59.8 | `6.31x` CPU `pp128` (`96.83`); 3/3 top-1 match vs BF16; exact EN/KO |
| [`LiquidAI/LFM2.5-1.2B-Instruct`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-QC) (ShortConv + GQA) | `W4A16 + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 2.09 | 475.40 | 20.54 | 48.7 | 130 | 51.5 | 3/3 top-1 match (mean cosine `0.9502` vs BF16) |
| [`LiquidAI/LFM2.5-1.2B-Thinking`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-QC) (ShortConv + GQA) | `W4A16 + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 2.13 | 456.47 | 19.33 | 51.7 | 126 | 51.9 | 3/3 top-1 match (mean cosine `0.9771` vs BF16) |
| [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Coder-1.5B-Instruct-QC) (28L GQA) | `W4A16 + L1..4/L26-W8 + UINT8 KV + W8 head` (`932 MB` AR1+head / `708 MB` AR64) | phased | 315.00 | 14.92 | 67.0 | 167 | 51.9 | Mean cosine `0.9783` vs BF16 |
| [`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`](https://huggingface.co/Xylolabs/DeepSeek-R1-Distill-Qwen-1.5B-QC) (28L GQA) | `W4A16 + L1/L2/L26/L27-W8 + UINT8 KV + W8 head` (`925 MB` AR1+head / `702 MB` AR64) | phased | 306.75 | 14.81 | 67.5 | 167 | 52.7 | 3/3 top-1 match (mean cosine `0.9690` vs BF16) |
| [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-QC) (16L GQA) | `W4A16 + L1-W8 + UINT8 KV + W8 head` (`764 MB` AR1+head / `505 MB` AR64) | 1.66 | 294.65 | 14.52 | 68.9 | 228 | 47.3 | 3/3 top-1 match vs BF16; exact `Paris.`, `391`, `100 C`, `RGB` |
| [`openbmb/MiniCPM5-2B`](https://huggingface.co/Xylolabs/MiniCPM5-2B-QC) (42L GQA) | `W4A16 + L7/L40/L41-W8 + UINT8 KV + W8 head` (`1,288 MB` AR1+head / `1,025 MB` AR64) | 0.74 | 287.00 | 10.54 | 94.9 | 181 | 58.3 | `9.64x` CPU `pp128` (`29.76`), `1.03x` CPU `tg32` (`10.22`); exact `Paris.`, `391`, `서울` |
| [`LiquidAI/LFM3-1.7B`](https://huggingface.co/Xylolabs/LFM3-1.7B-QC) (13 ShortConv + 11 GQA) | `W4A16 + W8 gates + UINT8 KV + W8 head` (`1,006 MB` AR1+head / `748 MB` AR64) | 2.14 | 227.44 | 10.51 | 95.2 | 244 | 59.0 | `8.95x` CPU `pp128` (`25.41`); 3/3 exact top-1; exact `Paris.`, `391`, `서울` |
| [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/Xylolabs/LFM2.5-2.6B-QC) (ShortConv + GQA) | `W4A16 + UINT8 KV + W8 head` (`1.49 GB` AR1+head / `1.23 GB` AR64) | 2.20 | 238.74 | 9.60 | 104.2 | 237 | 53.5 | 3/3 top-1 match (mean cosine `0.9730` vs BF16) |
| [`HuggingFaceTB/SmolLM3-3B`](https://huggingface.co/Xylolabs/SmolLM3-3B-QC) (36L GQA) | `W4A16 + UINT8 KV + W8 head` (`1.70 GB` AR1+head / `1.44 GB` AR64) | phased | 179.60 | 8.48 | 117.9 | 243 | 54.6 | 3/3 top-1 match (mean cosine `0.9781` vs BF16); exact EN/math/KO |
| [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-3B-Instruct-QC) (36L GQA) | `W4A16 + L2/L30/L35-W8 + UINT8 KV + W8 head` (`1.75 GB` AR1+head / `1.45 GB` AR64) | phased | 285.62 | 8.31 | 120.4 | 170 | 53.5 | 2/3 top-1 match (cosine `0.9016` EN / `0.9253` KO) |
| [`Qwen/Qwen2.5-Coder-3B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Coder-3B-Instruct-QC) (36L GQA) | `W4A16 + L2/L30-W8 + UINT8 KV + W8 head` (`1.74 GB` AR1+head / `1.44 GB` AR64) | phased | 279.48 | 7.76 | 128.8 | 171 | 53.9 | Mean cosine `0.9902` vs BF16; exact EN/math/KO |
| [`HuggingFaceTB/SmolLM2-1.7B-Instruct`](https://huggingface.co/Xylolabs/SmolLM2-1.7B-Instruct-QC) (24L GQA) | `W4A16 + L7/L22-W8 + UINT8 KV + W8 head` (`935 MB` AR1+head / `838 MB` AR64) | phased | 312.17 | 7.56 | 132.3 | 203 | 50.8 | 3/3 top-1 match (mean cosine `0.9548` vs BF16) |
| [`google/gemma-4-E2B-it`](https://huggingface.co/Xylolabs/gemma-4-E2B-it-QC) (35L Hybrid + PLE) | `W4A16 + INT8 PLE + UINT8 KV + W8 head` (`1.38 GB` AR1+head / `984 MB` AR64) | phased | 218.46 | 7.52 | 133.0 | 488 | 53.6 | `2.08x` CPU `pp128` (`105.14`); mean cosine `0.9640` vs BF16; exact `Paris.`, `391`, `서울` |
| [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Instruct-QC) (Vision `384x384` + 28L Text) | `Vision W8A16` (`552 MB`) + `W4A16 + L2/L21..27-W8 + UINT8 KV` (`1,076 MB` AR1+head) | 0.88 | 186.58 | 7.19 | 139.2 | 265 | 48.4 | Vision `710.2 ms` (DeepStack + 3D M-RoPE); exact EN/math/KO, OCR `Okanana`, and live scene VQA |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Xylolabs/Qwen3-1.7B-QC) (28L GQA) | `W4A16 + L2/L21..27-W8 + UINT8 KV + W8 head` (`1,076 MB` AR1+head / `769 MB` AR64) | 4.09 | 186.50 | 6.99 | 143.1 | 210 | 57.7 | `2.86x` CPU `pp128` (`65.22`); 3/3 top-1 match vs BF16; exact EN/KO |
| [`kakaocorp/kanana-2-o-1.3b`](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-QC) (32L Text) | `W4A16 + UINT8 KV + W8 head` (`740 MB` AR1+head / `584 MB` AR64) | 1.92 | 130.54 | 6.95 | 143.9 | 230 | 50.8 | `1.51x` CPU `pp128` (`86.38`); exact KO/EN greedy match vs PyTorch BF16 |
| `kakaocorp/kanana-2-o-1.3b` (32L Text) | `W4A16 + UINT16 KV + W8 head` | - | 132.48 | 5.92 | - | 294 | 50.4 | `1.53x` CPU `pp128` |
| [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-QC) (28L GQA) | `W4A16 + L1-W8 + UINT8 KV + W8 head` (`1.83 GB` AR1+head / `1.44 GB` AR64) | phased | 139.48 | 5.73 | 174.4 | 263 | 52.0 | `4.89x` CPU `pp128` (`28.55`); 3/3 top-1 match (mean cosine `0.9791` vs BF16) |
| [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-QC) (Looped `22L x 2 = 44L`) | `Hadamard W4A16 + L1/L20/L21-W8 + UINT8 KV + W8 head` (`2,147 MB` AR1+head / `1,648 MB` AR64, 2x weight reuse) | 0.69 | 58.38 | 2.84 | 352.2 | 426 | 55.1 to 58.3 | `3.14x` CPU `pp128` (`18.57`); exact math (`391`), EN, and Korean reasoning |
| [`LiquidAI/LFM2-350M`](https://huggingface.co/Xylolabs/LFM2-350M-QC) (16L ShortConv+GQA) | `W4A16 + UINT8 KV + W8 head` (`215 MB` AR1+head / `148 MB` AR64) | 1.02 | 999.33 | 44.01 | 22.7 | 126 | 58.6 | 2/3 top-1 (0.9064 cos); exact EN |
| [`LiquidAI/LFM2-700M`](https://huggingface.co/Xylolabs/LFM2-700M-QC) (16L ShortConv+GQA) | `W4A16 + UINT8 KV + W8 head` (`427 MB` AR1+head / `328 MB` AR64) | 1.45 | 649.66 | 27.28 | 36.7 | 126 | 57.5 | 3/3 top-1 (0.8983 cos); exact EN/math |
| [`Qwen/Qwen2.5-Coder-0.5B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Coder-0.5B-Instruct-QC) (24L GQA) | `W8A16 + UINT8 KV + W8 head` (`499 MB` AR1+head / `368 MB` AR64) | 1.83 | 450.03 | 25.67 | 39.0 | 170 | 49.3 | 3/3 top-1 (0.9973 cos); exact EN/KO |
| [`LiquidAI/LFM2.5-1.2B-JP`](https://huggingface.co/Xylolabs/LFM2.5-1.2B-JP-QC) (16L ShortConv+GQA) | `W4A16 + UINT8 KV + W8 head` (`658 MB` AR1+head / `527 MB` AR64) | 2.04 | 440.92 | 19.75 | 50.6 | 130 | 56.2 | 3/3 top-1 (0.9661 cos); exact EN/math/KO |
| [`LiquidAI/LFM2-1.2B`](https://huggingface.co/Xylolabs/LFM2-1.2B-QC) (16L ShortConv+GQA) | `W4A16 + UINT8 KV + W8 head` (`658 MB` AR1+head / `527 MB` AR64) | 2.15 | 440.79 | 18.12 | 55.2 | 130 | 56.3 | 3/3 top-1 (0.9000 cos); exact EN/math/KO |
| [`tiiuae/Falcon3-1B-Instruct`](https://huggingface.co/Xylolabs/Falcon3-1B-Instruct-QC) (18L GQA) | `W4A16 + UINT8 KV + W8 head` (`858 MB` AR1+head / `591 MB` AR64) | 2.48 | 346.48 | 11.04 | 90.6 | 195 | 55.1 | 3/3 top-5 (0.9821 cos); exact EN/math |
| [`Qwen/Qwen2.5-Math-1.5B-Instruct`](https://huggingface.co/Xylolabs/Qwen2.5-Math-1.5B-Instruct-QC) (28L GQA) | `W8A16 + UINT8 KV + W8 head` (`1.52 GB` AR1+head / `1.17 GB` AR64) | phased | 250.46 | 9.98 | 100.3 | 167 | 57.5 | 3/3 top-1 vs BF16; exact EN + CoT math |
| [`Qwen/Qwen3-VL-2B-Thinking`](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Thinking-QC) (Vision 384x384 + 28L Text) | `Vision W8A16 (552 MB) + W4A16 + UINT8 KV` (`1.05 GB` AR1+head / `769 MB` AR64) | phased | 197.35 | 8.06 | 124.1 | 265 | 54.3 | Vision 715.8 ms; 4/4 top-1 (text + VQA); live VQA fish-in-net + EN reasoning |
| [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/Xylolabs/Phi-4-mini-instruct-QC) (32L GQA) | `W4A16 + UINT8 KV + W4 head` (`1.91 GB` AR1+head / `1.69 GB` AR64) | phased | 122.77 | 5.99 | 167.1 | 258 | 56.2 | 3/3 top-1 vs BF16; exact EN/math/KO with clean turn-end stop |
| [`tiiuae/Falcon3-3B-Instruct`](https://huggingface.co/Xylolabs/Falcon3-3B-Instruct-QC) (22L GQA) | `W4A16 + UINT8 KV + W8 head` (`1.63 GB` AR1+head / `1.24 GB` AR64) | phased | 212.83 | 5.86 | 170.6 | 196 | 52.4 | 3/3 top-1 (0.9960 cos); exact EN/math |
| [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/Xylolabs/SmolVLM-256M-Instruct-QC) (Vision `512x512` + 30L Text) | `Vision W8A16` (`150 MB`) + `W8A16 + UINT8 KV + W8 head` (`138 MB` AR1+head / `111 MB` AR64) | 1.31 | 510.98 | 51.74 | 19.3 | 118 | 46.9 | Vision `469.5 ms` (`0.9889` cos); exact text & live VQA |
| [`HuggingFaceTB/SmolVLM-500M-Instruct`](https://huggingface.co/Xylolabs/SmolVLM-500M-Instruct-QC) (Vision `512x512` + 32L Text) | `Vision W8A16` (`155 MB`) + `W8A16 + UINT8 KV + W8 head` (`367 MB` AR1+head / `323 MB` AR64) | 2.00 | 360.11 | 25.61 | 39.0 | 120 | 46.5 | Vision `475.6 ms` (`0.9891` cos); exact text, math (`391`) & VQA |
| [`Qwen/Qwen3-0.6B`](https://huggingface.co/Xylolabs/Qwen3-0.6B-QC) (28L GQA) | `W8A16 + 28.2x QK-smooth + UINT8 KV + W8 head` (`656 MB` AR1+head / `506 MB` AR64) | 2.44 | 245.76 | 10.29 | 97.2 | 220 | 47.7 | 3/3 char-exact EN/math/KO outputs vs FP32 |
| [`allenai/OLMo-2-0425-1B-Instruct`](https://huggingface.co/Xylolabs/OLMo-2-0425-1B-Instruct-QC) (16L Post-Norm GQA) | `W8A16 + UINT8 KV + W8 head` (`1,287 MB` AR1+head / `1,085 MB` AR64) | phased | 251.35 | 7.41 | 135.0 | 193 | 50.8 | 3/3 top-1 (`0.9799` cos); exact EN & math (`391`) |
| [`LiquidAI/LFM2-2.6B`](https://huggingface.co/Xylolabs/LFM2-2.6B-QC) (30L ShortConv+GQA) | `W4A16 + W8 attn gates + UINT8 KV + W8 head` (`1.36 GB` AR1+head / `1.23 GB` AR64) | 2.08 | 236.27 | 9.70 | 103.1 | 131 | 51.9 | 3/3 top-1 vs BF16 (`0.9736` EN / `0.9027` math / `0.9813` KO); exact EN/math/KO |
| [`ibm-granite/granite-3.3-2b-instruct`](https://huggingface.co/Xylolabs/granite-3.3-2b-instruct-QC) (40L GQA) | `W4A16 + L2/L3/L8/L38/L39-W8 + UINT8 KV + W8 head` (`1.37 GB` AR1+head / `1.28 GB` AR64) | phased | 127.12 | 9.08 | 110.1 | 141 | 50.8 | 2/3 top-1, 3/3 top-5 vs BF16 (`0.9498` EN / `0.9737` KO); exact EN/KO |
| [`LiquidAI/LFM2-1.2B-Extract`](https://huggingface.co/Xylolabs/LFM2-1.2B-Extract-QC) (16L ShortConv+GQA) | `W4A16 + W8 attn gates + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 1.52 | 440.52 | 19.84 | 50.4 | 126 | 50.0 | Logit cos `0.9063` EN / `0.9583` KO vs BF16; exact EN/KO |
| [`LiquidAI/LFM2-1.2B-Tool`](https://huggingface.co/Xylolabs/LFM2-1.2B-Tool-QC) (16L ShortConv+GQA) | `W4A16 + W8 attn gates + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 1.55 | 466.04 | 19.51 | 51.3 | 128 | 51.5 | 3/3 top-1 vs BF16; exact EN/math/KO |
| [`LiquidAI/LFM2-1.2B-RAG`](https://huggingface.co/Xylolabs/LFM2-1.2B-RAG-QC) (16L ShortConv+GQA) | `W4A16 + W8 attn gates + UINT8 KV + W8 head` (`658 MB` AR1+head / `526 MB` AR64) | 1.53 | 468.22 | 18.77 | 53.3 | 124 | 50.4 | 3/3 top-1 vs BF16; exact EN/math/KO |
| [`ibm-granite/granite-3.1-2b-instruct`](https://huggingface.co/Xylolabs/granite-3.1-2b-instruct-QC) (40L GQA) | `W4A16 + UINT8 KV + W8 head` (`1.38 GB` AR1+head / `1.29 GB` AR64) | phased | 125.78 | 8.76 | 114.1 | 142 | 50.8 | 3/3 exact live EN/math(`391`)/KO outputs on silicon |
| [`ibm-granite/granite-3.3-2b-base`](https://huggingface.co/Xylolabs/granite-3.3-2b-base-QC) (40L GQA) | `W4A16 + UINT8 KV + W8 head` (`1.38 GB` AR1+head / `1.29 GB` AR64) | phased | 126.08 | 8.11 | 123.4 | 141 | 50.8 | 3/3 top-1 vs BF16 (`0.9923`/`0.9935`/`0.9762`) |
| [`LiquidAI/LFM2.5-230M`](https://huggingface.co/Xylolabs/LFM2.5-230M-QC) (14L ShortConv+GQA) | `W8A16 + UINT8 KV + W8 head` (`232.6 MB` AR1+head / `166.0 MB` AR64) | 1.01 | 993.72 | 43.39 | 23.0 | 124 | 49.3 | 3/3 top-1 vs BF16; exact EN/math(`391`)/KO |
| [`LiquidAI/LFM2.5-350M`](https://huggingface.co/Xylolabs/LFM2.5-350M-QC) (16L ShortConv+GQA) | `W8A16 + UINT8 KV + W8 head` (`358.3 MB` AR1+head / `291.9 MB` AR64) | 1.30 | 899.86 | 31.03 | 32.2 | 124 | 48.9 | 3/3 top-1 vs BF16; exact EN/math(`391`)/KO |
| [`HuggingFaceTB/SmolVLM2-256M-Video-Instruct`](https://huggingface.co/Xylolabs/SmolVLM2-256M-Video-Instruct-QC) (Vision `512x512` + 30L Text) | `Vision W8A16` (`149.9 MB`) + `W8A16 + UINT8 KV` (`138.1 MB` AR1+head) | 1.33 | 511.28 | 48.14 | 20.8 | 116 | 52.0 | Vision `471.6 ms` (`0.9953` cos); exact text & live VQA |
| [`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`](https://huggingface.co/Xylolabs/SmolVLM2-500M-Video-Instruct-QC) (Vision `512x512` + 32L Text) | `Vision W8A16` (`154.7 MB`) + `W8A16 + UINT8 KV` (`366.9 MB` AR1+head) | 2.10 | 362.53 | 27.84 | 35.9 | 119 | 48.1 | Vision `469.9 ms` (`0.9928` cos); exact text & live VQA |
| [`LiquidAI/LFM2.5-VL-450M`](https://huggingface.co/Xylolabs/LFM2.5-VL-450M-QC) (Vision `512x512` + 16L Text) | `Vision W8A16` (`162.0 MB`) + `W8A16 + UINT8 KV` (`358.3 MB` AR1+head) | 1.77 | 891.11 | 33.57 | 29.8 | 119 | 48.9 | Vision `478.0 ms` (`0.9655` cos); exact text & live VQA |
| [`LiquidAI/LFM2.5-VL-1.6B`](https://huggingface.co/Xylolabs/LFM2.5-VL-1.6B-QC) (Vision `384x384` + 16L Text) | `Vision W8A16` (`596.6 MB`) + `W4A16 + UINT8 KV` (`658.2 MB` AR1+head) | phased | 121.32 | 20.70 | 48.3 | 121 | 47.7 | Vision `761.9 ms` (`0.9537` cos); 4/4 exact VQA + EN/math/KO |
| [`LiquidAI/LFM2.5-VL-3B`](https://huggingface.co/Xylolabs/LFM2.5-VL-3B-QC) (Vision `384x384` + 30L Text) | `Vision W8A16` (`601.7 MB`) + `W4A16 + UINT8 KV` (`1.49 GB` AR1+head) | phased | 61.14 | 9.66 | 103.6 | 226 | 48.0 | Vision `776.7 ms` (`0.9724` cos); 4/4 exact VQA + EN/math/KO |
| [`LiquidAI/LFM2-350M-Math`](https://huggingface.co/Xylolabs/LFM2-350M-Math-QC) (16L ShortConv+GQA) | `W8A16 + UINT8 KV + W8 head` (`358.3 MB` AR1+head / `291.9 MB` AR64) | 1.37 | 888.40 | 28.94 | 34.6 | 124 | 47.3 | 3/3 top-1 vs BF16 (`0.9877`/`0.9912`/`0.8994`) |
| [`LiquidAI/LFM2-350M-Extract`](https://huggingface.co/Xylolabs/LFM2-350M-Extract-QC) (16L ShortConv+GQA) | `W8A16 + UINT8 KV + W8 head` (`358.3 MB` AR1+head / `291.9 MB` AR64) | 1.32 | 855.58 | 33.79 | 29.6 | 124 | 49.2 | Clean JSON & KV extraction on silicon |
| [`LiquidAI/LFM2-350M-ENJP-MT`](https://huggingface.co/Xylolabs/LFM2-350M-ENJP-MT-QC) (16L ShortConv+GQA) | `W8A16 + UINT8 KV + W8 head` (`358.3 MB` AR1+head / `291.9 MB` AR64) | 1.38 | 891.71 | 32.66 | 30.6 | 125 | 48.9 | Exact bidirectional EN/JA translation on silicon |
| [`LiquidAI/LFM3-1.7B-Base`](https://huggingface.co/Xylolabs/LFM3-1.7B-Base-QC) (24L ShortConv+GQA) | `W4A16 + W8 attn gates + UINT8 KV + W8 head` (`1.01 GB` AR1+head / `747.4 MB` AR64) | 3.02 | 259.66 | 11.56 | 86.5 | 241 | 49.2 | 3/3 exact top-1 vs BF16 |
| [`ibm-granite/granite-3.1-2b-base`](https://huggingface.co/Xylolabs/granite-3.1-2b-base-QC) (40L GQA) | `W4A16 + L2/L3/L8/L36..L39-W8 + UINT8 KV + W8 head` (`1.39 GB` AR1+head / `1.30 GB` AR64) | phased | 126.49 | 8.85 | 113.0 | 142 | 51.2 | 3/3 top-1 vs BF16 (`0.9964`/`0.9936`/`0.9878`); exact EN/math(`391`)/KO |
| [`ibm-granite/granite-3.0-2b-instruct`](https://huggingface.co/Xylolabs/granite-3.0-2b-instruct-QC) (40L GQA) | `W4A16 + L2/L3/L8/L38/L39-W8 + UINT8 KV + W8 head` (`1.37 GB` AR1+head / `1.28 GB` AR64) | phased | 126.55 | 8.50 | 117.7 | 141 | 50.4 | 3/3 top-1 vs BF16 (`0.9879`/`0.9822`/`0.9857`); exact EN/math(`391`)/KO |
| [`LiquidAI/LFM2-VL-450M`](https://huggingface.co/Xylolabs/LFM2-VL-450M-QC) (Vision `512x512` + 16L Text) | `Vision W8A16` (`164.8 MB`) + `W8A16 + UINT8 KV` (`358.3 MB` AR1+head) | 1.75 | 911.42 | 35.27 | 28.4 | 120 | 50.0 | Vision `489.8 ms` (`0.9806` cos); exact live VQA + EN/math(`391`) |
| [`LiquidAI/LFM2-VL-1.6B`](https://huggingface.co/Xylolabs/LFM2-VL-1.6B-QC) (Vision `384x384` + 16L Text) | `Vision W8A16` (`584.5 MB`) + `W4A16 + UINT8 KV` (`658.2 MB` AR1+head) | phased | 123.04 | 20.64 | 48.5 | 120 | 47.7 | Vision `741.6 ms` (`0.9762` cos); 4/4 exact VQA + EN/math(`391`)/KO |
| [`LiquidAI/LFM2-VL-3B`](https://huggingface.co/Xylolabs/LFM2-VL-3B-QC) (Vision `384x384` + 30L Text) | `Vision W8A16` (`606.0 MB`) + `W4A16 + UINT8 KV` (`1.36 GB` AR1+head) | phased | 63.54 | 10.23 | 97.7 | 127 | 47.7 | Vision `779.6 ms` (`0.9737` cos); 4/4 exact VQA + EN/math(`391`)/KO |
| [`ibm-granite/granite-4.0-350m`](https://huggingface.co/Xylolabs/granite-4.0-350m-QC) (28L GQA) | `W8A16 + UINT8 KV + W8 head` (`356.9 MB` AR1+head / `256.2 MB` AR64) | 1.33 | 424.73 | 29.97 | 33.4 | 149 | 47.3 | 3/3 top-5 vs BF16 (`0.9893`/`0.9834`/`0.9872`); exact EN/math(`391`) |
| [`PleIAs/Baguettotron`](https://huggingface.co/Xylolabs/Baguettotron-QC) (80L GQA) | `W8A16 + UINT8 KV + W8 head` (`329.5 MB` AR1+head / `295.3 MB` AR64) | 1.53 | 198.60 | 18.59 | 53.8 | 157 | 45.7 | 3/3 top-5 (`2/3` top-1) across 80L (`0.9921`/`0.9870`/`0.9968`) |
| [`HuggingFaceTB/SmolLM-135M-Instruct`](https://huggingface.co/Xylolabs/SmolLM-135M-Instruct-QC) (30L GQA) | `W8A16 + UINT8 KV + W8 head` (`138.0 MB` AR1+head / `110.8 MB` AR64) | 0.76 | 524.36 | 53.43 | 18.7 | 130 | 45.7 | 3/3 top-5 (`2/3` top-1) vs BF16 (`0.9998`/`0.9998`/`0.9998`); exact Paris |
| [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/Xylolabs/SmolLM2-135M-QC) (30L GQA) | `W8A16 + UINT8 KV + W8 head` (`138.0 MB` AR1+head / `110.8 MB` AR64) | 0.79 | 522.14 | 50.98 | 19.6 | 132 | 45.7 | 3/3 exact top-1 vs BF16 (`0.9921`/`0.9995`/`0.9998`) |
| [`HuggingFaceTB/SmolLM-360M-Instruct`](https://huggingface.co/Xylolabs/SmolLM-360M-Instruct-QC) (32L GQA) | `W8A16 + UINT8 KV + W8 head` (`366.8 MB` AR1+head / `322.5 MB` AR64) | 1.52 | 364.78 | 24.07 | 41.5 | 127 | 46.1 | 3/3 exact top-1 vs BF16 (`0.9997`/`0.9992`/`0.9987`); exact Paris |
| [`HuggingFaceTB/SmolLM2-360M`](https://huggingface.co/Xylolabs/SmolLM2-360M-QC) (32L GQA) | `W8A16 + UINT8 KV + W8 head` (`366.8 MB` AR1+head / `322.5 MB` AR64) | 1.45 | 364.90 | 22.87 | 43.7 | 126 | 46.5 | 3/3 exact top-1 vs BF16 (`0.9991`/`0.9993`/`0.9993`); exact Paris |

### Edge vision, depth, and autonomous driving (100% HTP v68, 2026-12-14 to 2026-12-17)

| Model | Precision / Artifact | Median latency (ms) | Throughput | Cosine vs FP32 | Parity | RSS (MB) | Temp (C) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| [`MobileNetV2`](https://huggingface.co/Xylolabs/MobileNetV2-QC) (`224x224`) | `W8A8` per-channel (`5.52 MB`) | 1.474 | 678.29 FPS | 0.989937 | 16/16 top-1 | 75.5 | 55.1 |
| [`MobileNetV2`](https://huggingface.co/Xylolabs/MobileNetV2-QC) (`224x224`) | `W8A16` per-channel (`5.53 MB`) | 2.065 | 484.25 FPS | 0.993184 | 16/16 top-1 | 75.5 | 56.3 |
| [`ResNet-50`](https://huggingface.co/Xylolabs/ResNet-50-QC) (`224x224`) | `W8A8` per-channel (`25.93 MB`) | 2.884 | 346.72 FPS | 0.987328 | 15/16 top-1 | 75.5 | 59.0 |
| [`ResNet-50`](https://huggingface.co/Xylolabs/ResNet-50-QC) (`224x224`) | `W8A16` per-channel (`25.96 MB`) | 4.615 | 216.66 FPS | 0.995487 | 16/16 top-1 | 75.5 | 61.4 |
| [`YOLO11n`](https://huggingface.co/Xylolabs/YOLO11n-QC) (`640x640`) | `W8A8` per-channel (`3.39 MB`) | 14.552 | 68.72 FPS | 0.999032 | 3 heads | 141.8 | 56.3 |
| [`YOLO11n`](https://huggingface.co/Xylolabs/YOLO11n-QC) (`640x640`) | `W8A16` per-channel (`3.60 MB`) | 27.824 | 35.94 FPS | 0.999729 | 3 heads | 141.6 | 58.3 |
| [`facebook/dinov2-small`](https://huggingface.co/Xylolabs/dinov2-small-QC) (`224x224`) | `W8A16` per-channel (`60.0 MB`) | 42.0 | 23.8 img/s | 0.9867 | CLS `0.9867` / patch `0.9885` | 75.0 | 38.7 |
| [`facebook/dinov2-base`](https://huggingface.co/Xylolabs/dinov2-base-QC) (`224x224`) | `W8A16` per-channel (`163.7 MB`) | 106.4 | 9.4 img/s | 0.9770 | CLS `0.9770` / patch `0.9790` | 76.0 | 39.1 |
| [`facebook/dinov2-large`](https://huggingface.co/Xylolabs/dinov2-large-QC) (`224x224`) | `W8A16` per-channel (`473.2 MB`) | 281.0 | 3.56 img/s | 0.9909 | CLS `0.9909` / patch `0.9897` | 76.0 | 47.7 |
| [`Depth-Anything-V2-Small`](https://huggingface.co/Xylolabs/Depth-Anything-V2-Small-QC) (`518x518`) | `W8A16` per-channel (`70.2 MB`) | 301.2 | 3.32 FPS | 0.999862 | Pearson r `0.999547` (`0.0169` std MAE) | 105.0 | 41.1 |
| [`Depth-Anything-V2-Base`](https://huggingface.co/Xylolabs/Depth-Anything-V2-Base-QC) (`518x518`) | `W8A16` per-channel (`194.1 MB`) | 717.1 | 1.39 FPS | 0.999831 | Pearson r `0.999018` (`0.0218` std MAE) | 105.0 | 41.8 |
| [`Depth-Anything-V2-Large`](https://huggingface.co/Xylolabs/Depth-Anything-V2-Large-QC) (`518x518`) | `W8A16` per-channel (`545.2 MB`) | 2,100.6 | 0.48 FPS | 0.999971 | Pearson r `0.999911` | 91.0 | 48.4 |
| [`google/siglip2-base-patch16-224`](https://huggingface.co/Xylolabs/siglip2-base-patch16-224-QC) (Vision `224x224`) | `W8A16` per-channel (`153.1 MB`) | 77.6 | 12.9 FPS | 0.9904 | Zero-shot top-1 match | 382.0 | 43.4 |
| [`google/siglip2-so400m-patch14-384`](https://huggingface.co/Xylolabs/siglip2-so400m-patch14-384-QC) (Vision `384x384`) | `W8A16` per-channel (`932.1 MB`) | 1,376.0 | 0.73 FPS | 0.9915 | Zero-shot top-1 match | 382.0 | 43.8 |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QC) (DM) | `W8A16` per-channel (`5.95 MB`) | 5.927 | 168.73 FPS | 0.999370 | 30 EV6 frames (`0.0269` MAE) | 235.5 | 44.2 |
| [`openpilot Super Leicht 2`](https://huggingface.co/Xylolabs/openpilot-QC) (DM) | `W8A8` per-channel (`5.73 MB`) | 3.472 | 287.99 FPS | 0.977452 | 30 EV6 frames (`0.1191` MAE) | 235.4 | 44.2 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QC) (Driving) | `W8A16` per-channel (`42.69 MB`) | 8.753 | 114.25 FPS | 0.999612 | 30 EV6 frames (`0.143m` x, `0.017m` y) | 184.2 | 46.9 |
| [`openpilot Springbock`](https://huggingface.co/Xylolabs/openpilot-QC) (Driving) | `W8A8` per-channel (`42.47 MB`) | 6.349 | 157.50 FPS | 0.976225 | 30 EV6 frames (`2.868m` x, `0.150m` y) | 184.3 | 45.7 |
| [`microsoft/resnet-18`](https://huggingface.co/Xylolabs/resnet-18-QC) (`224x224`) | `W8A8` per-channel (`11.85 MB`) | 1.569 | 637.52 FPS | 0.997892 | 16/16 top-1 | 78.1 | 50.4 |
| [`microsoft/resnet-18`](https://huggingface.co/Xylolabs/resnet-18-QC) (`224x224`) | `W8A16` per-channel (`11.85 MB`) | 2.436 | 410.56 FPS | 0.999414 | 16/16 top-1 | 78.3 | 50.4 |
| [`microsoft/resnet-34`](https://huggingface.co/Xylolabs/resnet-34-QC) (`224x224`) | `W8A8` per-channel (`22.01 MB`) | 1.993 | 501.65 FPS | 0.996529 | 15/16 top-1 | 78.3 | 50.0 |
| [`microsoft/resnet-34`](https://huggingface.co/Xylolabs/resnet-34-QC) (`224x224`) | `W8A16` per-channel (`22.01 MB`) | 3.221 | 310.50 FPS | 0.998971 | 16/16 top-1 | 78.4 | 52.3 |
| [`google/efficientnet-b0`](https://huggingface.co/Xylolabs/efficientnet-b0-QC) (`224x224`) | `W8A16` per-channel (`11.12 MB`) | 3.130 | 319.53 FPS | 0.998165 | 15/16 top-1 | 78.4 | 51.5 |
| [`microsoft/resnet-101`](https://huggingface.co/Xylolabs/resnet-101-QC) (`224x224`) | `W8A8` per-channel (`45.06 MB`) | 4.036 | 247.75 FPS | 0.998190 | 14/16 top-1 | 77.6 | 55.4 |
| [`microsoft/resnet-101`](https://huggingface.co/Xylolabs/resnet-101-QC) (`224x224`) | `W8A16` per-channel (`45.09 MB`) | 6.391 | 156.47 FPS | 0.999186 | 15/16 top-1 | 77.8 | 58.5 |
| [`google/efficientnet-b1`](https://huggingface.co/Xylolabs/efficientnet-b1-QC) (`240x240`) | `W8A16` per-channel (`16.21 MB`) | 4.758 | 210.19 FPS | 0.998453 | 16/16 top-1 | 79.5 | 53.9 |
| [`microsoft/resnet-152`](https://huggingface.co/Xylolabs/resnet-152-QC) (`224x224`) | `W8A8` per-channel (`60.97 MB`) | 5.017 | 199.32 FPS | 0.999186 | 15/16 top-1 | 77.6 | 57.0 |
| [`microsoft/resnet-152`](https://huggingface.co/Xylolabs/resnet-152-QC) (`224x224`) | `W8A16` per-channel (`61.01 MB`) | 8.065 | 123.99 FPS | 0.998683 | 15/16 top-1 | 77.8 | 59.7 |
| [`google/efficientnet-b2`](https://huggingface.co/Xylolabs/efficientnet-b2-QC) (`260x260`) | `W8A16` per-channel (`18.52 MB`) | 7.849 | 127.40 FPS | 0.998727 | 16/16 top-1 | 81.4 | 54.6 |
| [`google/efficientnet-b3`](https://huggingface.co/Xylolabs/efficientnet-b3-QC) (`300x300`) | `W8A16` per-channel (`24.92 MB`) | 12.459 | 80.26 FPS | 0.999015 | 16/16 top-1 | 85.7 | 55.4 |
| [`facebook/deit-tiny-patch16-224`](https://huggingface.co/Xylolabs/deit-tiny-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`13.66 MB`) | 12.686 | 78.82 FPS | 0.995201 | 15/16 top-1 | 78.4 | 54.0 |
| [`facebook/convnext-tiny-224`](https://huggingface.co/Xylolabs/convnext-tiny-224-QC) (`224x224`) | `W8A16` per-channel (`40.29 MB`) | 15.381 | 65.01 FPS | 0.997898 | 15/16 top-1 | 77.8 | 53.5 |
| [`facebook/deit-small-patch16-224`](https://huggingface.co/Xylolabs/deit-small-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`43.27 MB`) | 22.664 | 44.12 FPS | 0.989880 | 16/16 top-1 | 77.8 | 53.9 |
| [`google/efficientnet-b4`](https://huggingface.co/Xylolabs/efficientnet-b4-QC) (`380x380`) | `W8A16` per-channel (`38.69 MB`) | 23.146 | 43.20 FPS | 0.999579 | 16/16 top-1 | 95.0 | 57.4 |
| [`facebook/convnext-small-224`](https://huggingface.co/Xylolabs/convnext-small-224-QC) (`224x224`) | `W8A16` per-channel (`73.46 MB`) | 25.008 | 39.99 FPS | 0.998960 | 16/16 top-1 | 77.9 | 57.0 |
| [`facebook/convnext-base-224`](https://huggingface.co/Xylolabs/convnext-base-224-QC) (`224x224`) | `W8A16` per-channel (`119.37 MB`) | 39.269 | 25.47 FPS | 0.998872 | 16/16 top-1 | 77.9 | 57.0 |
| [`microsoft/swin-tiny-patch4-window7-224`](https://huggingface.co/Xylolabs/swin-tiny-patch4-window7-224-QC) (`224x224`) | `W8A16` per-channel (`52.92 MB`) | 40.335 | 24.79 FPS | 0.994115 | 16/16 top-1 | 77.8 | 49.6 |
| [`facebook/dinov2-with-registers-small`](https://huggingface.co/Xylolabs/dinov2-with-registers-small-QC) (`224x224`) | `W8A16` per-channel (`59.63 MB`) | 41.73 | 24.0 img/s | 0.9966 | CLS `0.9966` / patch `0.9949` | 74.0 | 54.3 |
| [`google/efficientnet-b5`](https://huggingface.co/Xylolabs/efficientnet-b5-QC) (`456x456`) | `W8A16` per-channel (`57.32 MB`) | 45.759 | 21.85 FPS | 0.999660 | 16/16 top-1 | 106.7 | 58.1 |
| [`google/vit-base-patch16-224`](https://huggingface.co/Xylolabs/vit-base-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`129.25 MB`) | 59.152 | 16.91 FPS | 0.948987 | 13/16 top-1 | 77.6 | 52.3 |
| [`facebook/deit-base-patch16-224`](https://huggingface.co/Xylolabs/deit-base-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`129.24 MB`) | 59.253 | 16.88 FPS | 0.994555 | 15/16 top-1 | 77.8 | 55.0 |
| [`facebook/convnext-large-224`](https://huggingface.co/Xylolabs/convnext-large-224-QC) (`224x224`) | `W8A16` per-channel (`243.34 MB`) | 60.228 | 16.60 FPS | 0.998896 | 15/16 top-1 | 77.9 | 58.5 |
| [`microsoft/swin-small-patch4-window7-224`](https://huggingface.co/Xylolabs/swin-small-patch4-window7-224-QC) (`224x224`) | `W8A16` per-channel (`103.41 MB`) | 70.292 | 14.23 FPS | 0.995586 | 16/16 top-1 | 77.9 | 53.1 |
| [`microsoft/swin-base-patch4-window7-224`](https://huggingface.co/Xylolabs/swin-base-patch4-window7-224-QC) (`224x224`) | `W8A16` per-channel (`147.90 MB`) | 94.466 | 10.59 FPS | 0.990529 | 16/16 top-1 | 78.0 | 53.1 |
| [`facebook/dinov2-with-registers-base`](https://huggingface.co/Xylolabs/dinov2-with-registers-base-QC) (`224x224`) | `W8A16` per-channel (`162.94 MB`) | 107.51 | 9.3 img/s | 0.9974 | CLS `0.9974` / patch `0.9959` | 73.0 | 52.8 |
| [`google/siglip2-base-patch16-384`](https://huggingface.co/Xylolabs/siglip2-base-patch16-384-QC) (Vision `384x384`) | `W8A16` per-channel (`145.1 MB`) | 194.21 | 5.1 FPS | 0.9932 | Dual-encoder | 375.0 | 52.0 |
| [`google/siglip2-large-patch16-256`](https://huggingface.co/Xylolabs/siglip2-large-patch16-256-QC) (Vision `256x256`) | `W8A16` per-channel (`389.6 MB`) | 226.91 | 4.4 FPS | 0.9951 | Dual-encoder | 375.0 | 52.3 |
| [`facebook/dinov2-with-registers-large`](https://huggingface.co/Xylolabs/dinov2-with-registers-large-QC) (`224x224`) | `W8A16` per-channel (`472.15 MB`) | 285.25 | 3.5 img/s | 0.9946 | CLS `0.9946` / patch `0.9932` | 74.0 | 52.3 |
| [`google/siglip2-so400m-patch14-224`](https://huggingface.co/Xylolabs/siglip2-so400m-patch14-224-QC) (Vision `224x224`) | `W8A16` per-channel (`495.1 MB`) | 295.49 | 3.4 FPS | 0.9921 | Dual-encoder | 375.0 | 53.1 |
| [`google/siglip2-large-patch16-384`](https://huggingface.co/Xylolabs/siglip2-large-patch16-384-QC) (Vision `384x384`) | `W8A16` per-channel (`449.8 MB`) | 573.74 | 1.7 FPS | 0.9934 | Dual-encoder | 375.0 | 54.0 |
| [`MobileNetV3-Large`](https://huggingface.co/Xylolabs/MobileNetV3-Large-QC) (`224x224`) | `W8A8` per-channel (`8.87 MB`) | 1.211 | 825.76 FPS | 0.975604 | 15/16 top-1 | 78.4 | 48.0 |
| [`MobileNetV3-Small`](https://huggingface.co/Xylolabs/MobileNetV3-Small-QC) (`224x224`) | `W8A16` per-channel (`4.48 MB`) | 1.341 | 745.70 FPS | 0.991260 | 12/16 top-1 | 78.4 | 47.3 |
| [`MobileNetV3-Large`](https://huggingface.co/Xylolabs/MobileNetV3-Large-QC) (`224x224`) | `W8A16` per-channel (`8.87 MB`) | 2.388 | 418.72 FPS | 0.996556 | 16/16 top-1 | 78.4 | 50.0 |
| [`YOLOv8n`](https://huggingface.co/Xylolabs/YOLOv8n-QC) (`640x640`) | `W8A8` / `W8A16` (`3.69` / `3.85 MB`) | 7.242 / 18.715 | 138.08 / 53.43 FPS | 0.999044 / 0.999806 | 3 raw heads | 302.1 | 48.4 / 50.4 |
| [`YOLOv8s`](https://huggingface.co/Xylolabs/YOLOv8s-QC) (`640x640`) | `W8A8` / `W8A16` (`11.72` / `11.98 MB`) | 8.394 / 19.637 | 119.13 / 50.92 FPS | 0.999555 / 0.999925 | 3 raw heads | 303.7 | 53.5 / 54.6 |
| [`facebook/convnextv2-atto-1k-224`](https://huggingface.co/Xylolabs/convnextv2-atto-1k-224-QC) (`224x224`) | `W8A16` per-channel (`9.72 MB`) | 9.474 | 105.56 FPS | 0.994281 | 15/16 top-1 | 78.5 | 48.4 |
| [`facebook/convnextv2-femto-1k-224`](https://huggingface.co/Xylolabs/convnextv2-femto-1k-224-QC) (`224x224`) | `W8A16` per-channel (`10.16 MB`) | 10.902 | 91.72 FPS | 0.992592 | 16/16 top-1 | 78.5 | 49.2 |
| [`YOLO11s`](https://huggingface.co/Xylolabs/YOLO11s-QC) (`640x640`) | `W8A8` / `W8A16` (`10.66` / `10.98 MB`) | 12.834 / 21.499 | 77.92 / 46.51 FPS | 0.999357 / 0.999850 | 3 raw heads | 303.5 | 51.2 / 53.5 |
| [`facebook/convnextv2-pico-1k-224`](https://huggingface.co/Xylolabs/convnextv2-pico-1k-224-QC) (`224x224`) | `W8A16` per-channel (`14.67 MB`) | 13.454 | 74.33 FPS | 0.995485 | 16/16 top-1 | 78.5 | 50.4 |
| [`openai/clip-vit-base-patch32`](https://huggingface.co/Xylolabs/clip-vit-base-patch32-QC) (Vision `224x224`) | `W8A16` per-channel (`100.5 MB`) | 18.45 | 54.2 FPS | 0.9865 | 99.87% zero-shot | 102.0 | 48.0 |
| [`facebook/convnextv2-nano-1k-224`](https://huggingface.co/Xylolabs/convnextv2-nano-1k-224-QC) (`224x224`) | `W8A16` per-channel (`23.92 MB`) | 19.346 | 51.69 FPS | 0.988940 | 16/16 top-1 | 78.3 | 50.8 |
| [`YOLO11m`](https://huggingface.co/Xylolabs/YOLO11m-QC) (`640x640`) | `W8A8` / `W8A16` (`22.03` / `23.18 MB`) | 22.201 / 46.290 | 45.04 / 21.60 FPS | 0.999462 / 0.999784 | 3 raw heads | 302.3 | 54.3 / 57.0 |
| [`facebook/convnextv2-tiny-1k-224`](https://huggingface.co/Xylolabs/convnextv2-tiny-1k-224-QC) (`224x224`) | `W8A16` per-channel (`42.07 MB`) | 28.607 | 34.96 FPS | 0.993160 | 16/16 top-1 | 77.8 | 50.8 |
| [`openai/clip-vit-base-patch16`](https://huggingface.co/Xylolabs/clip-vit-base-patch16-QC) (Vision `224x224`) | `W8A16` per-channel (`128.5 MB`) | 68.29 | 14.6 FPS | 0.9943 | 99.99% zero-shot | 102.0 | 48.0 |
| [`facebook/convnextv2-base-1k-224`](https://huggingface.co/Xylolabs/convnextv2-base-1k-224-QC) (`224x224`) | `W8A16` per-channel (`120.68 MB`) | 70.138 | 14.26 FPS | 0.997226 | 15/16 top-1 | 78.0 | 51.9 |
| [`google/efficientnet-b6`](https://huggingface.co/Xylolabs/efficientnet-b6-QC) (`528x528`) | `W8A16` per-channel (`81.80 MB`) | 80.208 | 12.47 FPS | 0.999063 | 16/16 top-1 | 119.7 | 56.2 |
| [`google/efficientnet-b7`](https://huggingface.co/Xylolabs/efficientnet-b7-QC) (`600x600`) | `W8A16` per-channel (`118.72 MB`) | 136.629 | 7.32 FPS | 0.999651 | 16/16 top-1 | 134.6 | 56.2 |
| [`facebook/regnet-y-008`](https://huggingface.co/Xylolabs/regnet-y-008-QC) (`224x224`) | `W8A8` / `W8A16` (`7.40` / `7.41 MB`) | 1.025 / 1.627 | 975.32 / 614.63 FPS | 0.994987 / 0.998025 | 15/16 / 16/16 top-1 | 75.8 | 52.7 / 54.3 |
| [`facebook/regnet-y-004`](https://huggingface.co/Xylolabs/regnet-y-004-QC) (`224x224`) | `W8A8` / `W8A16` (`6.08` / `6.14 MB`) | 1.303 / 2.469 | 767.47 / 405.04 FPS | 0.995214 / 0.999000 | 13/16 / 15/16 top-1 | 75.7 | 52.4 / 52.3 |
| [`facebook/regnet-y-016`](https://huggingface.co/Xylolabs/regnet-y-016-QC) (`224x224`) | `W8A8` / `W8A16` (`13.96` / `13.98 MB`) | 2.014 / 2.997 | 496.40 / 333.72 FPS | 0.994630 / 0.999354 | 14/16 / 16/16 top-1 | 75.9 | 53.9 / 56.2 |
| [`facebook/regnet-y-040`](https://huggingface.co/Xylolabs/regnet-y-040-QC) (`224x224`) | `W8A8` / `W8A16` (`21.32` / `21.36 MB`) | 2.041 / 3.496 | 490.04 / 286.01 FPS | 0.964988 / 0.967835 | 14/16 / 14/16 top-1 | 75.8 | 58.5 / 60.5 |
| [`facebook/regnet-y-032`](https://huggingface.co/Xylolabs/regnet-y-032-QC) (`224x224`) | `W8A8` / `W8A16` (`23.18` / `23.23 MB`) | 2.983 / 4.829 | 335.21 / 207.10 FPS | 0.989366 / 0.999035 | 16/16 / 16/16 top-1 | 75.8 | 55.0 / 56.6 |
| [`google/siglip2-base-patch16-256`](https://huggingface.co/Xylolabs/siglip2-base-patch16-256-QC) (Vision `256x256`) | `W8A16` per-channel (`135.9 MB`) | 71.10 | 14.1 FPS | 0.9841 | Live sigmoid 45.1% vs 0.0% | 373.0 | 53.1 |
| [`google/siglip-base-patch16-224`](https://huggingface.co/Xylolabs/siglip-base-patch16-224-QC) (Vision `224x224`) | `W8A16` per-channel (`153.1 MB`) | 78.59 | 12.7 FPS | 0.9951 | Live sigmoid 59.8% vs 0.0% | 105.0 | 49.6 |
| [`facebook/convnext-base-384`](https://huggingface.co/Xylolabs/convnext-base-384-QC) (`384x384`) | `W8A16` per-channel (`123.66 MB`) | 97.401 | 10.27 FPS | 0.998802 | 16/16 top-1 | 93.2 | 59.3 |
| [`google/siglip-base-patch16-384`](https://huggingface.co/Xylolabs/siglip-base-patch16-384-QC) (Vision `384x384`) | `W8A16` per-channel (`145.1 MB`) | 197.81 | 5.1 FPS | 0.9951 | Live sigmoid 95.0% vs 0.0% | 109.0 | 50.0 |
| [`google/siglip-large-patch16-256`](https://huggingface.co/Xylolabs/siglip-large-patch16-256-QC) (Vision `256x256`) | `W8A16` per-channel (`387.4 MB`) | 228.40 | 4.4 FPS | 0.9982 | Live sigmoid 86.2% vs 0.0% | 107.0 | 51.2 |
| [`google/siglip2-base-patch16-512`](https://huggingface.co/Xylolabs/siglip2-base-patch16-512-QC) (Vision `512x512`) | `W8A16` per-channel (`152.3 MB`) | 476.94 | 2.1 FPS | 0.9916 | Live sigmoid 28.6% vs 0.0% | 373.0 | 51.9 |
| [`google/siglip-large-patch16-384`](https://huggingface.co/Xylolabs/siglip-large-patch16-384-QC) (Vision `384x384`) | `W8A16` per-channel (`449.8 MB`) | 570.50 | 1.8 FPS | 0.9978 | Live sigmoid 38.9% vs 0.0% | 109.0 | 51.9 |
| [`google/siglip2-large-patch16-512`](https://huggingface.co/Xylolabs/siglip2-large-patch16-512-QC) (Vision `512x512`) | `W8A16` per-channel (`441.3 MB`) | 955.00 | 1.0 FPS | 0.9951 | Live sigmoid 96.8% vs 0.0% | 373.0 | 54.3 |
| [`google/siglip-so400m-patch14-384`](https://huggingface.co/Xylolabs/siglip-so400m-patch14-384-QC) (Vision `384x384`) | `W8A16` per-channel (`932.0 MB`) | 1,389.02 | 0.7 FPS | 0.9966 | Live sigmoid 97.0% vs 0.0% | 109.0 | 51.9 |
| [`facebook/regnet-y-064`](https://huggingface.co/Xylolabs/regnet-y-064-QC) (`224x224`) | `W8A8` / `W8A16` (`40.86` / `40.94 MB`) | 4.280 / 7.487 | 233.65 / 133.56 FPS | 0.993618 / 0.999456 | 16/16 / 16/16 top-1 | 75.3 | 51.5 / 52.7 |
| [`facebook/regnet-y-080`](https://huggingface.co/Xylolabs/regnet-y-080-QC) (`224x224`) | `W8A8` / `W8A16` (`43.76` / `43.81 MB`) | 4.581 / 7.906 | 218.29 / 126.48 FPS | 0.995354 / 0.999594 | 16/16 / 16/16 top-1 | 75.2 | 51.5 / 52.7 |
| [`facebook/regnet-y-160`](https://huggingface.co/Xylolabs/regnet-y-160-QC) (`224x224`) | `W8A8` / `W8A16` (`94.10` / `94.29 MB`) | 7.923 / 16.548 | 126.22 / 60.43 FPS | 0.991075 / 0.999379 | 15/16 / 16/16 top-1 | 75.2 | 51.9 / 51.9 |
| [`facebook/deit-tiny-distilled-patch16-224`](https://huggingface.co/Xylolabs/deit-tiny-distilled-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`13.86 MB`) | 12.830 | 77.94 FPS | 0.997496 | 16/16 top-1 | 75.9 | 48.4 |
| [`facebook/regnet-y-320`](https://huggingface.co/Xylolabs/regnet-y-320-QC) (`224x224`) | `W8A8` / `W8A16` (`160.15` / `160.28 MB`) | 19.132 / 29.967 | 52.27 / 33.37 FPS | 0.994756 / 0.999076 | 15/16 / 16/16 top-1 | 75.3 | 51.2 / 53.1 |
| [`facebook/deit-small-distilled-patch16-224`](https://huggingface.co/Xylolabs/deit-small-distilled-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`43.68 MB`) | 22.884 | 43.70 FPS | 0.997925 | 16/16 top-1 | 75.4 | 50.4 |
| [`facebook/deit-base-distilled-patch16-224`](https://huggingface.co/Xylolabs/deit-base-distilled-patch16-224-QC) (`224x224`) | `W8A16` per-channel (`130.05 MB`) | 60.511 | 16.53 FPS | 0.997956 | 16/16 top-1 | 75.2 | 51.2 |
| [`google/siglip-base-patch16-256`](https://huggingface.co/Xylolabs/siglip-base-patch16-256-QC) (Vision `256x256`) | `W8A16` per-channel (`135.9 MB`) | 71.51 | 14.0 FPS | 0.9962 | Live sigmoid 70.2% vs 0.0% | 107.0 | 48.8 |
| [`facebook/convnext-large-384`](https://huggingface.co/Xylolabs/convnext-large-384-QC) (`384x384`) | `W8A16` per-channel (`255.42 MB`) | 181.838 | 5.50 FPS | 0.999044 | 15/16 top-1 | 93.1 | 53.9 |
| [`google/siglip-base-patch16-512`](https://huggingface.co/Xylolabs/siglip-base-patch16-512-QC) (Vision `512x512`) | `W8A16` per-channel (`152.4 MB`) | 469.62 | 2.1 FPS | 0.9973 | Live sigmoid 95.5% vs 0.0% | 113.0 | 48.8 |
| [`facebook/convnextv2-tiny-22k-384`](https://huggingface.co/Xylolabs/convnextv2-tiny-22k-384-QC) (`384x384`) | `W8A16` per-channel (`43.88 MB`) | 77.815 | 12.85 FPS | 0.996167 | 15/16 top-1 | 93.7 | 50.8 |
| [`torchvision SqueezeNet-1.1`](https://huggingface.co/Xylolabs/SqueezeNet-1.1-QC) (`224x224`) | `W8A8` / `W8A16` (`1.44` / `1.44 MB`) | 0.597 / 0.768 | 1,674.58 / 1,302.10 FPS | 0.999810 / 0.999901 | 15/16 / 16/16 top-1 | 76.5 | 46.9 / 46.5 |
| [`torchvision ShuffleNetV2-x0.5`](https://huggingface.co/Xylolabs/ShuffleNetV2-x0.5-QC) (`224x224`) | `W8A8` / `W8A16` (`1.80` / `1.81 MB`) | 0.663 / 1.081 | 1,507.18 / 924.96 FPS | 0.985679 / 0.993742 | 15/16 / 15/16 top-1 | 76.1 | 46.1 / 45.3 |
| [`torchvision RegNetX-400MF`](https://huggingface.co/Xylolabs/regnet-x-004-QC) (`224x224`) | `W8A8` / `W8A16` (`6.95` / `6.98 MB`) | 0.881 / 1.279 | 1,134.90 / 782.01 FPS | 0.984899 / 0.993697 | 15/16 / 16/16 top-1 | 76.6 | 46.1 / 46.5 |
| [`torchvision RegNetX-800MF`](https://huggingface.co/Xylolabs/regnet-x-008-QC) (`224x224`) | `W8A8` / `W8A16` (`8.48` / `8.49 MB`) | 0.918 / 1.789 | 1,089.77 / 559.06 FPS | 0.986145 / 0.996077 | 14/16 / 15/16 top-1 | 77.2 | 47.7 / 48.0 |
| [`torchvision MNASNet-1.0`](https://huggingface.co/Xylolabs/MNASNet-1.0-QC) (`224x224`) | `W8A8` / `W8A16` (`9.47` / `9.47 MB`) | 1.046 / 1.537 | 955.97 / 650.65 FPS | 0.988635 / 0.997420 | 15/16 / 15/16 top-1 | 76.6 | 46.5 / 48.0 |
| [`torchvision MNASNet-0.5`](https://huggingface.co/Xylolabs/MNASNet-0.5-QC) (`224x224`) | `W8A16` per-channel (`4.73 MB`) | 1.137 | 879.38 FPS | 0.992659 | 14/16 top-1 | 76.4 | 46.1 |
| [`torchvision RegNetX-1.6GF`](https://huggingface.co/Xylolabs/regnet-x-016-QC) (`224x224`) | `W8A8` / `W8A16` (`11.31` / `11.32 MB`) | 1.250 / 2.654 | 800.08 / 376.73 FPS | 0.980542 / 0.994948 | 14/16 / 15/16 top-1 | 76.7 | 49.2 / 49.6 |
| [`torchvision ShuffleNetV2-x1.0`](https://huggingface.co/Xylolabs/ShuffleNetV2-x1.0-QC) (`224x224`) | `W8A8` / `W8A16` (`3.25` / `3.25 MB`) | 1.287 / 1.956 | 776.95 / 511.34 FPS | 0.989931 / 0.995382 | 12/16 / 12/16 top-1 | 76.7 | 46.1 / 46.1 |
| [`torchvision ShuffleNetV2-x1.5`](https://huggingface.co/Xylolabs/ShuffleNetV2-x1.5-QC) (`224x224`) | `W8A8` / `W8A16` (`4.73` / `4.75 MB`) | 1.421 / 2.220 | 703.50 / 450.44 FPS | 0.979935 / 0.992702 | 11/16 / 13/16 top-1 | 76.6 | 47.7 / 46.5 |
| [`torchvision ShuffleNetV2-x2.0`](https://huggingface.co/Xylolabs/ShuffleNetV2-x2.0-QC) (`224x224`) | `W8A8` / `W8A16` (`9.16` / `9.27 MB`) | 2.184 / 4.023 | 457.97 / 248.55 FPS | 0.975538 / 0.994256 | 14/16 / 14/16 top-1 | 76.7 | 46.5 / 46.5 |
| [`torchvision RegNetX-3.2GF`](https://huggingface.co/Xylolabs/regnet-x-032-QC) (`224x224`) | `W8A8` / `W8A16` (`20.85` / `20.86 MB`) | 2.286 / 3.298 | 437.52 / 303.21 FPS | 0.987690 / 0.995819 | 15/16 / 16/16 top-1 | 76.6 | 50.4 / 53.5 |
| [`torchvision EfficientNetV2-S`](https://huggingface.co/Xylolabs/efficientnet-v2-s-QC) (`384x384`) | `W8A16` per-channel (`32.58 MB`) | 14.853 | 67.32 FPS | 0.998648 | 15/16 top-1 | 94.3 | 56.6 |
| [`torchvision EfficientNetV2-M`](https://huggingface.co/Xylolabs/efficientnet-v2-m-QC) (`480x480`) | `W8A16` per-channel (`79.38 MB`) | 40.681 | 24.58 FPS | 0.994498 | 16/16 top-1 | 108.9 | 57.4 |
| [`torchvision SqueezeNet-1.0`](https://huggingface.co/Xylolabs/SqueezeNet-1.0-QC) (`224x224`) | `W8A8` / `W8A16` (`1.46` / `1.47 MB`) | 0.586 / 1.123 | 1,707.66 / 890.15 FPS | 0.999804 / 0.999941 | 16/16 / 16/16 top-1 | 76.7 | 48.4 / 48.4 |
| [`torchvision MNASNet-0.75`](https://huggingface.co/Xylolabs/MNASNet-0.75-QC) (`224x224`) | `W8A8` / `W8A16` (`6.82` / `6.83 MB`) | 0.801 / 1.243 | 1,248.47 / 804.75 FPS | 0.982778 / 0.995630 | 15/16 / 13/16 top-1 | 76.7 | 46.5 / 48.0 |
| [`torchvision MNASNet-1.3`](https://huggingface.co/Xylolabs/MNASNet-1.3-QC) (`224x224`) | `W8A8` / `W8A16` (`12.69` / `12.69 MB`) | 1.129 / 1.880 | 885.51 / 532.01 FPS | 0.983794 / 0.989882 | 14/16 / 15/16 top-1 | 76.5 | 48.0 / 49.6 |
| [`torchvision ResNeXt-50-32x4d`](https://huggingface.co/Xylolabs/ResNeXt-50-32x4d-QC) (`224x224`) | `W8A8` / `W8A16` (`26.38` / `26.41 MB`) | 2.620 / 4.114 | 381.74 / 243.08 FPS | 0.993981 / 0.997754 | 16/16 / 15/16 top-1 | 76.6 | 51.9 / 54.3 |
| [`torchvision RegNetX-8GF`](https://huggingface.co/Xylolabs/regnet-x-080-QC) (`224x224`) | `W8A8` / `W8A16` (`43.18` / `43.24 MB`) | 3.332 / 6.571 | 300.09 / 152.19 FPS | 0.987275 / 0.996753 | 16/16 / 16/16 top-1 | 76.0 | 52.3 / 53.5 |
| [`torchvision DenseNet-169`](https://huggingface.co/Xylolabs/DenseNet-169-QC) (`224x224`) | `W8A8` / `W8A16` (`15.21` / `15.49 MB`) | 4.075 / 8.501 | 245.38 / 117.63 FPS | 0.968129 / 0.999207 | 14/16 / 16/16 top-1 | 76.7 | 49.6 / 50.4 |
| [`torchvision RegNetX-16GF`](https://huggingface.co/Xylolabs/regnet-x-160-QC) (`224x224`) | `W8A8` / `W8A16` (`55.04` / `55.12 MB`) | 5.930 / 11.556 | 168.63 / 86.54 FPS | 0.992128 / 0.997796 | 16/16 / 16/16 top-1 | 76.0 | 54.3 / 55.8 |
| [`torchvision Wide-ResNet-50-2`](https://huggingface.co/Xylolabs/Wide-ResNet-50-2-QC) (`224x224`) | `W8A8` / `W8A16` (`69.36` / `69.42 MB`) | 6.052 / 9.832 | 165.23 / 101.71 FPS | 0.990540 / 0.997536 | 16/16 / 16/16 top-1 | 75.9 | 51.5 / 53.5 |
| [`torchvision DenseNet-121`](https://huggingface.co/Xylolabs/DenseNet-121-QC) (`224x224`) | `W8A16` per-channel (`8.91 MB`) | 6.492 | 154.03 FPS | 0.999142 | 15/16 top-1 | 76.5 | 50.0 |
| [`torchvision DenseNet-161`](https://huggingface.co/Xylolabs/DenseNet-161-QC) (`224x224`) | `W8A8` / `W8A16` (`32.28` / `32.51 MB`) | 7.494 / 17.464 | 133.43 / 57.26 FPS | 0.973884 / 0.999226 | 14/16 / 15/16 top-1 | 76.7 | 50.4 / 50.4 |
| [`torchvision ResNeXt-101-32x8d`](https://huggingface.co/Xylolabs/ResNeXt-101-32x8d-QC) (`224x224`) | `W8A8` / `W8A16` (`90.91` / `91.00 MB`) | 8.630 / 14.197 | 115.88 / 70.44 FPS | 0.993022 / 0.998082 | 15/16 / 16/16 top-1 | 76.6 | 52.3 / 53.9 |
| [`torchvision DenseNet-201`](https://huggingface.co/Xylolabs/DenseNet-201-QC) (`224x224`) | `W8A16` per-channel (`21.77 MB`) | 10.796 | 92.63 FPS | 0.999191 | 16/16 top-1 | 76.5 | 50.0 |
| [`torchvision Wide-ResNet-101-2`](https://huggingface.co/Xylolabs/Wide-ResNet-101-2-QC) (`224x224`) | `W8A8` / `W8A16` (`127.69` / `127.75 MB`) | 11.164 / 16.876 | 89.58 / 59.26 FPS | 0.977152 / 0.995678 | 16/16 / 16/16 top-1 | 75.8 | 51.5 / 53.5 |
| [`torchvision RegNetX-32GF`](https://huggingface.co/Xylolabs/regnet-x-320-QC) (`224x224`) | `W8A8` / `W8A16` (`124.89` / `125.06 MB`) | 14.919 / 26.348 | 67.03 / 37.95 FPS | 0.993705 / 0.998781 | 15/16 / 16/16 top-1 | 76.0 | 52.7 / 53.5 |
| [`YOLOv8m`](https://huggingface.co/Xylolabs/YOLOv8m-QC) (`640x640`) | `W8A8` / `W8A16` (`26.87` / `27.74 MB`) | 21.933 / 47.231 | 45.59 / 21.17 FPS | 0.999462 / 0.999928 | 3 raw heads | 302.8 | 54.6 / 57.0 |
| [`YOLO11l`](https://huggingface.co/Xylolabs/YOLO11l-QC) (`640x640`) | `W8A8` / `W8A16` (`27.59` / `29.01 MB`) | 25.858 / 56.963 | 38.67 / 17.56 FPS | 0.999338 / 0.999779 | 3 raw heads | 299.5 | 55.4 / 57.4 |
| [`YOLOv8l`](https://huggingface.co/Xylolabs/YOLOv8l-QC) (`640x640`) | `W8A8` / `W8A16` (`44.78` / `46.34 MB`) | 31.410 / 73.639 | 31.84 / 13.58 FPS | 0.999619 / 0.999939 | 3 raw heads | 300.4 | 57.4 / 60.1 |

### Text embeddings, reranking, and multimodal text encoders (100% HTP v68, 2026-12-15 to 2026-12-17)

| Model | Precision / Artifact | Median latency (ms) | Throughput | Parity | RSS (MB) | Temp (C) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/Xylolabs/all-MiniLM-L6-v2-QC) (6L, `seq=256`) | `W8A16` (`20.4 MB`) | 18.2 | 55.08 emb/s | 0.9483 cos vs FP32; EN `0.7616/-0.0195` | 85 | 46.5 |
| [`google/siglip2-base-patch16-224`](https://huggingface.co/Xylolabs/siglip2-base-patch16-224-QC) (Text `64` tok) | `W8A16` (`97.0 MB`) | 18.4 | 54.5 QPS | 0.9982 cos vs FP32 | 382 | 43.4 |
| [`sentence-transformers/all-MiniLM-L12-v2`](https://huggingface.co/Xylolabs/all-MiniLM-L12-v2-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 38.8 | 25.76 emb/s | 0.9301 cos vs FP32; EN `0.5853/-0.0017` | 85 | 46.9 |
| [`BAAI/bge-small-en-v1.5`](https://huggingface.co/Xylolabs/bge-small-en-v1.5-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 39.3 | 25.46 emb/s | 0.9781 cos vs FP32; EN `0.8011/0.3906` | 85 | 47.3 |
| [`intfloat/multilingual-e5-small`](https://huggingface.co/Xylolabs/multilingual-e5-small-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 39.5 | 25.33 emb/s | 0.9911 cos vs FP32; EN `0.8998/0.7646`, KO `0.8972/0.6768` | 358 | 46.5 |
| [`intfloat/e5-small-v2`](https://huggingface.co/Xylolabs/e5-small-v2-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 40.0 | 25.02 emb/s | 0.9892 cos vs FP32; EN `0.8988/0.7220` | 85 | 46.9 |
| [`intfloat/e5-base-v2`](https://huggingface.co/Xylolabs/e5-base-v2-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 70.4 | 14.20 emb/s | 0.9854 cos vs FP32; EN `0.8708/0.6655` | 87 | 48.4 |
| [`Snowflake/snowflake-arctic-embed-m-v1.5`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-m-v1.5-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 70.4 | 14.21 emb/s | 0.9873 cos vs FP32; EN `0.9272/0.5549` | 87 | 47.7 |
| [`BAAI/bge-reranker-base`](https://huggingface.co/Xylolabs/bge-reranker-base-QC) (12L, `seq=256`) | `W8A16` (`127.2 MB`) | 70.6 | 14.16 pairs/s | EN `0.9997` vs `0.0037` | 363 | 50.0 |
| [`BAAI/bge-base-en-v1.5`](https://huggingface.co/Xylolabs/bge-base-en-v1.5-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 70.8 | 14.12 emb/s | 0.9848 cos vs FP32; EN `0.8210/0.3229` | 87 | 48.0 |
| [`intfloat/multilingual-e5-base`](https://huggingface.co/Xylolabs/multilingual-e5-base-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 71.1 | 14.07 emb/s | 0.9880 cos vs FP32; EN `0.8790/0.7217`, KO `0.8806/0.6734` | 360 | 51.2 |
| [`google/siglip2-so400m-patch14-384`](https://huggingface.co/Xylolabs/siglip2-so400m-patch14-384-QC) (Text `64` tok) | `W8A16` (`450.2 MB`) | 71.1 | 14.1 QPS | 0.9985 cos vs FP32 | 382 | 43.8 |
| [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-QC) (28L, `seq=128`) | `W8A16` (`451.2 MB`, 2 shards) | 161.3 | 6.20 docs/s | 0.9375 cos vs FP32; EN `0.8831` / KO `0.7857` vs `0.6024` | 165 | 42.6 |
| [`BAAI/bge-m3`](https://huggingface.co/Xylolabs/bge-m3-QC) (24L, `seq=256`) | `W8A16` (`372.9 MB`, 2 shards) | 218.5 | 4.58 emb/s | 0.9987 cos vs FP32; EN `0.7681/0.2786`, KO `0.7539/0.3308` | 368 | 42.6 |
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/Xylolabs/bge-reranker-v2-m3-QC) (24L, `seq=256`) | `W8A16` (`373.9 MB`, 2 shards) | 224.3 | 4.46 pairs/s | EN/KO `0.9994` vs `0.0006` | 366 | 46.9 |
| [`BAAI/bge-large-en-v1.5`](https://huggingface.co/Xylolabs/bge-large-en-v1.5-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 224.7 | 4.45 emb/s | 0.9711 cos vs FP32; EN `0.7478/0.3080` | 90 | 49.2 |
| [`intfloat/e5-large-v2`](https://huggingface.co/Xylolabs/e5-large-v2-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 225.6 | 4.43 emb/s | 0.9940 cos vs FP32; EN `0.8582/0.7110` | 90 | 48.0 |
| [`BAAI/bge-reranker-large`](https://huggingface.co/Xylolabs/bge-reranker-large-QC) (24L, `seq=256`) | `W8A16` (`373.9 MB`, 2 shards) | 225.9 | 4.43 pairs/s | EN/KO `0.9996` vs `0.0001` | 366 | 48.4 |
| [`Snowflake/snowflake-arctic-embed-l-v2.0`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-l-v2.0-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 226.6 | 4.41 emb/s | 0.9868 cos vs FP32; EN `0.7560/0.0874`, KO `0.7198/0.0970` | 364 | 48.0 |
| [`intfloat/multilingual-e5-large`](https://huggingface.co/Xylolabs/multilingual-e5-large-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 229.0 | 4.37 emb/s | 0.9953 cos vs FP32; EN `0.8727/0.7215`, KO `0.8691/0.6634` | 364 | 50.4 |
| [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Xylolabs/Qwen3-Reranker-0.6B-QC) (28L, `seq=256`) | `W8A16` (`456.3 MB`, 2 shards) | 417.7 | 2.39 pairs/s | 6/6 EN+KO separation (`0.87-1.00` vs `<0.01`) | 169 | 44.2 |
| [`Snowflake/snowflake-arctic-embed-xs`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-xs-QC) (6L, `seq=256`) | `W8A16` (`20.4 MB`) | 18.9 | 52.76 emb/s | 0.9938 cos vs FP32; EN `0.9301/0.6591` | 85 | 50.0 |
| [`sentence-transformers/paraphrase-MiniLM-L6-v2`](https://huggingface.co/Xylolabs/paraphrase-MiniLM-L6-v2-QC) (6L, `seq=256`) | `W8A16` (`20.4 MB`) | 19.2 | 52.07 emb/s | 0.9588 cos vs FP32; EN `0.7457/0.0289` | 95 | 46.5 |
| [`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`](https://huggingface.co/Xylolabs/multi-qa-MiniLM-L6-cos-v1-QC) (6L, `seq=256`) | `W8A16` (`20.5 MB`) | 20.9 | 47.83 emb/s | 0.9477 cos vs FP32; EN `0.7672/0.0065` | 85 | 50.4 |
| [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/Xylolabs/ms-marco-MiniLM-L6-v2-QC) (6L reranker, `seq=256`) | `W8A16` (`20.7 MB`) | 20.9 | 47.78 pairs/s | EN pos `0.9996` vs neg `0.0035` | 87 | 50.4 |
| [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/Xylolabs/bge-small-zh-v1.5-QC) (4L, `seq=256`) | `W8A16` (`22.0 MB`) | 22.8 | 43.80 emb/s | 0.9609 cos vs FP32 | 83 | 46.1 |
| [`cross-encoder/ms-marco-MiniLM-L12-v2`](https://huggingface.co/Xylolabs/ms-marco-MiniLM-L12-v2-QC) (12L reranker, `seq=256`) | `W8A16` (`41.1 MB`) | 38.3 | 26.10 pairs/s | EN pos `0.9996` vs neg `0.0045` | 86 | 50.4 |
| [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/Xylolabs/paraphrase-multilingual-MiniLM-L12-v2-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 38.5 | 25.96 emb/s | 0.9960 cos vs FP32; EN `0.8024/0.0086`, KO `0.8314/-0.0452` | 358 | 48.1 |
| [`thenlper/gte-small`](https://huggingface.co/Xylolabs/gte-small-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 38.7 | 25.84 emb/s | 0.9886 cos vs FP32; EN `0.9213/0.7049` | 85 | 48.0 |
| [`Snowflake/snowflake-arctic-embed-s`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-s-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 39.5 | 25.29 emb/s | 0.9662 cos vs FP32; EN `0.9532/0.7424` | 85 | 47.7 |
| [`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`](https://huggingface.co/Xylolabs/paraphrase-multilingual-mpnet-base-v2-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 69.3 | 14.44 emb/s | 0.9964 cos vs FP32; EN `0.8139/0.0611`, KO `0.8266/-0.0611` | 361 | 50.4 |
| [`thenlper/gte-base`](https://huggingface.co/Xylolabs/gte-base-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 69.5 | 14.39 emb/s | 0.9883 cos vs FP32; EN `0.9425/0.7130` | 87 | 49.3 |
| [`intfloat/multilingual-e5-large-instruct`](https://huggingface.co/Xylolabs/multilingual-e5-large-instruct-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`) | 224.4 | 4.46 emb/s | 0.9961 cos vs FP32; EN `0.9021/0.7152`, KO `0.9089/0.6732` | 364 | 50.0 |
| [`BAAI/bge-large-zh-v1.5`](https://huggingface.co/Xylolabs/bge-large-zh-v1.5-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`) | 225.7 | 4.43 emb/s | 0.9850 cos vs FP32 | 89 | 48.4 |
| [`thenlper/gte-large`](https://huggingface.co/Xylolabs/gte-large-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`) | 227.3 | 4.40 emb/s | 0.9706 cos vs FP32; EN `0.9162/0.6882` | 90 | 51.2 |
| [`google/siglip2-base-patch16-384`](https://huggingface.co/Xylolabs/siglip2-base-patch16-384-QC) (Text `64` tok) | `W8A16` (`97.0 MB`) | 18.4 | 54.3 QPS | 0.9991 cos vs FP32 | 375 | 52.0 |
| [`google/siglip2-large-patch16-384`](https://huggingface.co/Xylolabs/siglip2-large-patch16-384-QC) (Text `64` tok) | `W8A16` (`333.6 MB`) | 49.3 | 20.3 QPS | 0.9992 cos vs FP32 | 375 | 54.0 |
| [`google/siglip2-large-patch16-256`](https://huggingface.co/Xylolabs/siglip2-large-patch16-256-QC) (Text `64` tok) | `W8A16` (`333.6 MB`) | 53.5 | 18.7 QPS | 0.9992 cos vs FP32 | 375 | 52.3 |
| [`google/siglip2-so400m-patch14-224`](https://huggingface.co/Xylolabs/siglip2-so400m-patch14-224-QC) (Text `64` tok) | `W8A16` (`450.3 MB`) | 69.1 | 14.5 QPS | 0.9987 cos vs FP32 | 375 | 53.1 |
| [`openai/clip-vit-base-patch32`](https://huggingface.co/Xylolabs/clip-vit-base-patch32-QC) (Text `77` tok) | `W8A16` (`50.6 MB`) | 14.9 | 67.2 QPS | 0.9860 cos vs FP32 | 102 | 48.0 |
| [`openai/clip-vit-base-patch16`](https://huggingface.co/Xylolabs/clip-vit-base-patch16-QC) (Text `77` tok) | `W8A16` (`50.6 MB`) | 15.1 | 66.3 QPS | 0.9948 cos vs FP32 | 102 | 48.0 |
| [`sentence-transformers/all-distilroberta-v1`](https://huggingface.co/Xylolabs/all-distilroberta-v1-QC) (6L, `seq=256`) | `W8A16` (`63.4 MB`) | 36.5 | 27.38 emb/s | 0.9808 cos vs FP32; EN `0.6927/-0.0264` | 106 | 48.4 |
| [`BAAI/bge-small-en`](https://huggingface.co/Xylolabs/bge-small-en-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 39.2 | 25.53 emb/s | 0.9901 cos vs FP32; EN `0.9134/0.7289` | 85 | 46.5 |
| [`intfloat/e5-small`](https://huggingface.co/Xylolabs/e5-small-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 40.8 | 24.52 emb/s | 0.9794 EN cos vs FP32; EN `0.9430/0.7796` | 85 | 46.5 |
| [`BAAI/bge-base-en`](https://huggingface.co/Xylolabs/bge-base-en-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 69.6 | 14.37 emb/s | 0.9936 cos vs FP32; EN `0.9326/0.6966` | 87 | 50.0 |
| [`intfloat/e5-base`](https://huggingface.co/Xylolabs/e5-base-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 70.3 | 14.23 emb/s | 0.9912 cos vs FP32; EN `0.8778/0.6724` | 88 | 49.6 |
| [`Snowflake/snowflake-arctic-embed-m`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-m-QC) (12L, `seq=256`) | `W8A16` (`126.6 MB`) | 70.6 | 14.17 emb/s | 0.9875 cos vs FP32; EN `0.8624/0.5691` | 87 | 48.0 |
| [`Dongjin-kr/ko-reranker`](https://huggingface.co/Xylolabs/ko-reranker-QC) (24L reranker, `seq=256`) | `W8A16` (`373.9 MB`, 2 shards) | 226.7 | 4.41 pairs/s | EN `+9.25/-7.69`, KO `+9.04/-3.33` | 366 | 50.4 |
| [`dragonkue/BGE-m3-ko`](https://huggingface.co/Xylolabs/BGE-m3-ko-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 227.1 | 4.40 emb/s | 0.9926 cos vs FP32; EN `0.7668/0.1552`, KO `0.7627/0.2016` | 364 | 50.0 |
| [`nlpai-lab/KURE-v1`](https://huggingface.co/Xylolabs/KURE-v1-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 227.5 | 4.40 emb/s | 0.9934 cos vs FP32; EN `0.7682/0.2347`, KO `0.7584/0.2754` | 364 | 48.0 |
| [`BAAI/bge-large-en`](https://huggingface.co/Xylolabs/bge-large-en-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 229.0 | 4.37 emb/s | 0.9877 cos vs FP32; EN `0.8966/0.7015` | 90 | 48.4 |
| [`intfloat/e5-large`](https://huggingface.co/Xylolabs/e5-large-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 229.6 | 4.36 emb/s | 0.9967 cos vs FP32; EN `0.9141/0.6933` | 91 | 49.6 |
| [`Snowflake/snowflake-arctic-embed-l`](https://huggingface.co/Xylolabs/snowflake-arctic-embed-l-QC) (24L, `seq=256`) | `W8A16` (`375.0 MB`, 2 shards) | 229.6 | 4.36 emb/s | 0.9961 cos vs FP32; EN `0.8758/0.5725` | 90 | 50.0 |
| [`cross-encoder/ms-marco-MiniLM-L2-v2`](https://huggingface.co/Xylolabs/ms-marco-MiniLM-L2-v2-QC) (2L reranker, `seq=256`) | `W8A16` (`7.0 MB`) | 6.8 | 147.58 pairs/s | EN `+6.72/-6.21` (MAE `0.25`) | 84 | 49.6 |
| [`sentence-transformers/paraphrase-MiniLM-L3-v2`](https://huggingface.co/Xylolabs/paraphrase-MiniLM-L3-v2-QC) (3L, `seq=256`) | `W8A16` (`10.3 MB`) | 11.6 | 86.04 emb/s | 0.9646 cos vs FP32; EN `0.6894/0.0623` | 83 | 52.0 |
| [`cross-encoder/ms-marco-MiniLM-L4-v2`](https://huggingface.co/Xylolabs/ms-marco-MiniLM-L4-v2-QC) (4L reranker, `seq=256`) | `W8A16` (`13.8 MB`) | 12.7 | 78.79 pairs/s | EN `+7.62/-7.26` (MAE `0.28`) | 84 | 51.5 |
| [`google/siglip-base-patch16-224`](https://huggingface.co/Xylolabs/siglip-base-patch16-224-QC) (Text `64` tok) | `W8A16` (`97.1 MB`) | 18.2 | 55.0 QPS | 0.9974 cos vs FP32 | 105 | 49.6 |
| [`google/siglip2-base-patch16-256`](https://huggingface.co/Xylolabs/siglip2-base-patch16-256-QC) (Text `64` tok) | `W8A16` (`97.1 MB`) | 18.2 | 55.0 QPS | 0.9991 cos vs FP32 | 373 | 53.1 |
| [`google/siglip2-base-patch16-512`](https://huggingface.co/Xylolabs/siglip2-base-patch16-512-QC) (Text `64` tok) | `W8A16` (`97.0 MB`) | 18.3 | 54.6 QPS | 0.9990 cos vs FP32 | 373 | 51.9 |
| [`google/siglip-base-patch16-384`](https://huggingface.co/Xylolabs/siglip-base-patch16-384-QC) (Text `64` tok) | `W8A16` (`97.1 MB`) | 18.5 | 54.2 QPS | 0.9973 cos vs FP32 | 109 | 50.0 |
| [`google/siglip-large-patch16-256`](https://huggingface.co/Xylolabs/siglip-large-patch16-256-QC) (Text `64` tok) | `W8A16` (`333.6 MB`) | 50.0 | 20.0 QPS | 0.9997 cos vs FP32 | 107 | 51.2 |
| [`google/siglip-large-patch16-384`](https://huggingface.co/Xylolabs/siglip-large-patch16-384-QC) (Text `64` tok) | `W8A16` (`333.6 MB`) | 50.2 | 19.9 QPS | 0.9994 cos vs FP32 | 109 | 51.9 |
| [`google/siglip2-large-patch16-512`](https://huggingface.co/Xylolabs/siglip2-large-patch16-512-QC) (Text `64` tok) | `W8A16` (`333.6 MB`) | 50.8 | 19.7 QPS | 0.9994 cos vs FP32 | 373 | 54.3 |
| [`google/siglip-so400m-patch14-384`](https://huggingface.co/Xylolabs/siglip-so400m-patch14-384-QC) (Text `64` tok) | `W8A16` (`450.3 MB`) | 69.9 | 14.3 QPS | 0.9988 cos vs FP32 | 109 | 51.9 |
| [`sentence-transformers/all-roberta-large-v1`](https://huggingface.co/Xylolabs/all-roberta-large-v1-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 228.8 | 4.37 emb/s | 0.9921 cos vs FP32; EN `0.7094/0.0933` | 105 | 53.9 |
| [`google/siglip-base-patch16-256`](https://huggingface.co/Xylolabs/siglip-base-patch16-256-QC) (Text `64` tok) | `W8A16` (`97.1 MB`) | 18.3 | 54.6 QPS | 0.9981 cos vs FP32 | 107 | 48.8 |
| [`google/siglip-base-patch16-512`](https://huggingface.co/Xylolabs/siglip-base-patch16-512-QC) (Text `64` tok) | `W8A16` (`97.1 MB`) | 18.4 | 54.4 QPS | 0.9973 cos vs FP32 | 113 | 48.8 |
| [`ibm-granite/granite-embedding-30m-english`](https://huggingface.co/Xylolabs/granite-embedding-30m-english-QC) (6L, `seq=256`) | `W8A16` (`20.5 MB`) | 21.0 | 47.62 emb/s | 0.9120 cos vs FP32; EN `0.8910/0.5339` | 116 | 46.9 |
| [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/Xylolabs/granite-embedding-107m-multilingual-QC) (6L, `seq=256`) | `W8A16` (`20.5 MB`) | 21.5 | 46.59 emb/s | 0.9656 cos vs FP32; EN `0.9304/0.4730`, KO `0.9200/0.4863` | 372 | 47.7 |
| [`sentence-transformers/paraphrase-MiniLM-L12-v2`](https://huggingface.co/Xylolabs/paraphrase-MiniLM-L12-v2-QC) (12L, `seq=256`) | `W8A16` (`40.9 MB`) | 38.7 | 25.82 emb/s | 0.9372 cos vs FP32; EN `0.7513/0.0444` | 83 | 46.5 |
| [`mixedbread-ai/mxbai-embed-xsmall-v1`](https://huggingface.co/Xylolabs/mxbai-embed-xsmall-v1-QC) (6L, `seq=256`) | `W8A16` (`20.4 MB`) | 18.8 | 53.27 emb/s | 0.9493 cos vs FP32; EN `0.7561/-0.0031`, KO `0.9061/0.1339` | 84 | 48.9 |
| [`ibm-granite/granite-embedding-278m-multilingual`](https://huggingface.co/Xylolabs/granite-embedding-278m-multilingual-QC) (12L, `seq=256`) | `W8A16` (`126.9 MB`, 2 shards) | 71.8 | 13.93 emb/s | 0.9213 cos vs FP32; EN `0.9023/0.4980`, KO `0.8703/0.4852` | 360 | 47.7 |
| [`ibm-granite/granite-embedding-125m-english`](https://huggingface.co/Xylolabs/granite-embedding-125m-english-QC) (12L, `seq=256`) | `W8A16` (`126.9 MB`, 2 shards) | 72.1 | 13.86 emb/s | 0.9454 cos vs FP32; EN `0.9369/0.6855` | 105 | 47.7 |
| [`mixedbread-ai/mxbai-embed-large-v1`](https://huggingface.co/Xylolabs/mxbai-embed-large-v1-QC) (24L, `seq=256`) | `W8A16` (`372.8 MB`, 2 shards) | 228.4 | 4.38 emb/s | 0.9695 cos vs FP32; EN `0.8017/0.2872`, KO `0.8579/0.3268` | 89 | 48.8 |

### Speech recognition and multimodal towers (100% HTP v68)

| Model | Precision / Artifact | Encoder (ms) | Decode (tok/s) | RTF | RSS (MB) | Temp (C) | Date | Parity / input |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [`FunAudioLLM/SenseVoiceSmall`](https://huggingface.co/Xylolabs/SenseVoiceSmall-QC) (SANM CTC `11.04 s`) | `W8A16` (`381.8 MB`) | 93.4 | - | 0.0134 (75x RT) | 113 | 47.7 | 2026-12-15 | 0.9977-0.9995 cos; EN/KO/JA/ZH/YUE exact |
| [`openai/whisper-tiny`](https://huggingface.co/Xylolabs/whisper-tiny-QC) (4L + 4L) | `W8A16` + `UINT16` KV (`53.9 MB`) | 173.0 | 95.2 | 0.0222 (30 s) | 172 | 39.5 | 2026-12-15 | 0.00% WER diff vs FP32; EN + KO verbatim |
| [`openai/whisper-base`](https://huggingface.co/Xylolabs/whisper-base-QC) (6L + 6L) | `W8A16` + `UINT16` KV (`107.4 MB`) | 348.7 | 49.5 | 0.0416 (30 s) | 195 | 38.7 | 2026-12-15 | Char-exact vs FP32; EN + KO verbatim |
| [`openai/whisper-small`](https://huggingface.co/Xylolabs/whisper-small-QC) (12L + 12L) | `W8A16` + `UINT16` KV (`335.4 MB`) | 1,053.6 | 17.2 | 0.1160 (30 s) | 259 | 40.3 | 2026-12-15 | 0.00% WER diff vs FP32; EN + KO news |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/Xylolabs/whisper-large-v3-turbo-QC) (32L + 4L) | `W8A16` + `UINT16` KV (`1.19 GB`) | 5,421.0 | 18.22 | 0.246 (30 s) | 204 | 48.1 | 2026-12-14 | 0.9994 cos vs FP32; exact LibriSpeech |
| [`openai/whisper-large-v3`](https://huggingface.co/Xylolabs/whisper-large-v3-QC) (32L + 32L) | `W8A16` + `UINT16` KV (`1.96 GB`, phased) | 5,695.1 | 3.79 | 0.5802 (30 s) | 682 | 51.9 | 2026-12-15 | Char-exact EN & KO vs FP32 |
| [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-QC) (18L + 28L) | `W8A16` + `UINT8` KV (`822.1 MB`) | 153.5 | 17.28 | 0.2583 (10 s) | 191 | 41.1 | 2026-12-15 | Audio cos `0.9913`; prefill `294.1 ms`; KO + EN |
| [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Xylolabs/Qwen3-ASR-1.7B-QC) (Audio `8 s` + 28L) | `W8A16` + `UINT8` KV (`2.10 GB`, phased) | 204.2 | 7.92 | 0.4408 (8 s) | 207 | 49.6 | 2026-12-15 | Audio cos `0.9962`; exact KO & EN transcripts |
| `kanana-2-o-1.3b` Audio Tower v2 | `W8A16` (`121.8 MB` QNN ctx) | 63.9 | - | 0.0125 (5.12 s) | - | 48.9 | 2026-12-13 | 0.9907 cos vs FP32 |
| `kanana-2-o-1.3b` Vision Tower v2 | `W8A16` (`129.2 MB` QNN ctx) | 748.3 | - | - | - | 48.9 | 2026-12-13 | 0.9860 cos vs FP32 (`384x384` image) |
| [`openai/whisper-tiny.en`](https://huggingface.co/Xylolabs/whisper-tiny.en-QC) (4L + 4L) | `W8A16` + `UINT16` KV (`53.9 MB`) | 175.3 | 91.05 | 0.0215 (30 s) | 177 | 53.2 | 2026-12-16 | English-only; 10.44 s clip clean |
| [`openai/whisper-base.en`](https://huggingface.co/Xylolabs/whisper-base.en-QC) (6L + 6L) | `W8A16` + `UINT16` KV (`107.4 MB`) | 357.4 | 48.34 | 0.0401 (30 s) | 193 | 54.0 | 2026-12-16 | English-only; 10.44 s clip clean |
| [`distil-whisper/distil-small.en`](https://huggingface.co/Xylolabs/distil-small.en-QC) (12L + 4L) | `W8A16` + `UINT16` KV (`253.8 MB`) | 1,006.8 | 45.12 | 0.0655 (30 s) | 180 | 52.8 | 2026-12-16 | Distilled EN; 10.44 s clip clean |
| [`openai/whisper-small.en`](https://huggingface.co/Xylolabs/whisper-small.en-QC) (12L + 12L) | `W8A16` + `UINT16` KV (`335.4 MB`) | 1,065.4 | 16.94 | 0.1141 (30 s) | 263 | 49.6 | 2026-12-16 | English-only; 10.44 s clip clean |
| [`distil-whisper/distil-medium.en`](https://huggingface.co/Xylolabs/distil-medium.en-QC) (24L + 2L) | `W8A16` + `UINT16` KV (`626.5 MB`) | 2,503.9 | 59.84 | 0.1069 (30 s) | 156 | 52.4 | 2026-12-16 | Distilled EN; 10.44 s clip clean |
| [`openai/whisper-medium.en`](https://huggingface.co/Xylolabs/whisper-medium.en-QC) (24L + 24L) | `W8A16` + `UINT16` KV (`1.00 GB`) | 2,819.6 | 6.02 | 0.3066 (30 s) | 468 | 55.5 | 2026-12-16 | English-only; 10.44 s clip clean |
| [`distil-whisper/distil-large-v3`](https://huggingface.co/Xylolabs/distil-large-v3-QC) (32L + 2L) | `W8A16` + `UINT16` KV (`1.13 GB`) | 5,294.8 | 46.33 | 0.2075 (30 s) | 163 | 50.4 | 2026-12-16 | Word-exact 10.44 s clip |
| [`distil-whisper/distil-large-v2`](https://huggingface.co/Xylolabs/distil-large-v2-QC) (32L + 2L) | `W8A16` + `UINT16` KV (`1.13 GB`) | 5,296.4 | 46.18 | 0.2141 (30 s) | 160 | 51.2 | 2026-12-16 | Char-exact 10.44 s clip |
| [`distil-whisper/distil-large-v3.5`](https://huggingface.co/Xylolabs/distil-large-v3.5-QC) (32L + 2L) | `W8A16` + `UINT16` KV (`1.13 GB`) | 5,499.7 | 46.53 | 0.2164 (30 s) | 163 | 54.7 | 2026-12-16 | Char-exact 10.44 s clip |
| [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/Xylolabs/ast-finetuned-audioset-10-10-0.4593-QC) (12L AST `10.24 s`, 527-class) | `W8A16` (`320.5 MB`) | 895.5 | - | 0.0875 (11.4x RT) | 75 | 49.2 | 2026-12-17 | 0.999924 cos vs FP32; 16/16 top-1 |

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
