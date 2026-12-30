# Apple Neural Engine (M4)

The Core ML packages in the first table were measured on a Mac mini with Apple M4, 32 GB memory, macOS 27.3 (26C62), Xcode 27.3 and coremltools 9.0. Each uses int8 weights and FP16 activations, with one input at a time. Core ML can assign some operations to the CPU.

Energy is the chip's estimate for CPU, GPU, Neural Engine and DRAM together, including idle power and excluding model loading. For images, loading and resizing are excluded. Each workload used two rounds of 40 seconds. The page layout runs started at no more than 1.3 W idle. The [CSV](../data/apple-neural-engine.csv) records the figures and conditions.

| Package | Input | Time | Energy | Measurement |
|---|---|---:|---:|---|
| [bge-m3](https://huggingface.co/Xylolabs/bge-m3-CoreML/blob/ba5c811f129883f80e7a92334c427751df67547d/BENCHMARKS.md#L50) | 40 queries, 20 each from Ko-StrategyQA and SciFact | 4.8 ms per query | 33 and 33 mJ per query | Mean time, two rounds |
| [gte-multilingual-base](https://huggingface.co/Xylolabs/gte-multilingual-base-CoreML/blob/e2789daab6de1b78b4904d09479c4d0b33db3eb0/BENCHMARKS.md#L27) | 40 queries, 20 each from Ko-StrategyQA and SciFact | 1.9 ms per query | 14 and 13 mJ per query | Mean time, two rounds |
| [bge-reranker-v2-m3](https://huggingface.co/Xylolabs/bge-reranker-v2-m3-CoreML/blob/3f8fac09e86e6c18537e38eb83158e4023dd9673/BENCHMARKS.md#L29) | 40 query-passage pairs, 54 to 512 tokens | 27.9 ms per pair | 176 and 183 mJ per pair | Mean time, two rounds |
| [RT-DETRv2-R18](https://huggingface.co/Xylolabs/rtdetr_v2_r18vd-CoreML/blob/19241d98a89904bab56772c276e3ca7b098fde3c/BENCHMARKS.md#L25) | 40 COCO val2017 images, 640 x 640 | 25.4 ms per image | 137 mJ per image | Mean of two rounds |
| [docling-layout-heron](https://huggingface.co/Xylolabs/docling-layout-heron-CoreML/blob/55a4c6bae919cf30c5dc10b51b916777edf38759/BENCHMARKS.md#L25) | 40 pages, 640 x 640 | 49.0 ms per page | 249 mJ per page | Mean of two rounds |

The repository cards include the scripts to run each package and their accuracy results.

## Granite Docling v2 500M vision encoder

| Input | Conditions | Time per page | Energy per page | Source |
| --- | --- | ---: | ---: | --- |
| 40 OmniDocBench pages, normal image tokens | Mac mini M4, 32 GB, macOS 27.3, FP16 Core ML encoder on the Neural Engine, 4-bit text on the GPU in MLX 0.33.0, one page at a time, two to four runs. Chip energy includes CPU, GPU, Neural Engine, memory and idle. | 4.83 s | 63 J | [Model card](https://huggingface.co/Xylolabs/granite-docling-v2-500m-vision-CoreML/blob/2ae231312404cdd670775f23e6bdb76e6f27eeee/README.md#L57) |
| 44 dense OmniDocBench pages, four times the image tokens | Mac mini M4, 32 GB, macOS 27.3, FP16 Core ML encoder on the Neural Engine, 4-bit text on the GPU in MLX 0.33.0, one page at a time, two to four runs. Chip energy includes CPU, GPU, Neural Engine, memory and idle. | 13.45 s | 198 to 199 J | [Model card](https://huggingface.co/Xylolabs/granite-docling-v2-500m-vision-CoreML/blob/2ae231312404cdd670775f23e6bdb76e6f27eeee/README.md#L59) |

## Text generation with xyloNPU

xyloNPU `v0.4.0` runs compatible `-CoreML` text-generation exports on macOS 15 or later.

The Core ML test program measured decode and prefill on a Mac mini M4 with 32 GB of memory, macOS 27.3 (26C62) and coremltools 9.0. The packages use 8-bit lookup tables and FP16 activations. Decode uses one token per call. The reported rate is the mean of the medians from five calls at each fill level named in the table.

| Model and build | Input and conditions | Decode | Source |
|---|---|---:|---|
| [Qwen3-0.6B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML) | Context of 2,048 tokens; 128 and 384 filled | 56.3 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML/blob/bbf82013a4a8d013cc6fc96379f791f6fa9a75ff/BENCHMARKS.md#L12) |
| [Qwen3-0.6B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML) | Context of 2,048 tokens; 1,664 and 1,920 filled | 44.6 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML/blob/bbf82013a4a8d013cc6fc96379f791f6fa9a75ff/BENCHMARKS.md#L12) |
| [Qwen3-0.6B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-0.6B-ctx1024-CoreML) | Context of 1,024 tokens; 0, 512 and 896 filled | 42.7 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-0.6B-ctx1024-CoreML/blob/b699d356cfcc5d925e7507e1ab2c54e3fdf9842e/BENCHMARKS.md#L11) |
| [Qwen3-1.7B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-1.7B-CoreML) | Context of 2,048 tokens; 128 and 384 filled | 28.5 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-1.7B-CoreML/blob/30865096a4b8ed8d695c1b8493ef0074a9adb50c/BENCHMARKS.md#L12) |
| [Qwen3-1.7B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-1.7B-CoreML) | Context of 2,048 tokens; 1,664 and 1,920 filled | 25.0 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-1.7B-CoreML/blob/30865096a4b8ed8d695c1b8493ef0074a9adb50c/BENCHMARKS.md#L12) |
| [Qwen3-1.7B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-1.7B-ctx1024-CoreML) | Context of 1,024 tokens; 0, 512 and 896 filled | 24.5 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-1.7B-ctx1024-CoreML/blob/020e72b8d702b148f2876f0e7efef6d59f7f4b25/BENCHMARKS.md#L11) |

Prefill in the same program, in blocks of 64 tokens, and the time to the first word from `xylo-npu serve` with 25 prompt tokens:

| Model | Context | Prefill | First word |
|---|---:|---:|---:|
| Qwen3-0.6B | 2,048, 128 and 384 filled | 2,849 tok/s | 27 ms |
| Qwen3-0.6B | 2,048, 1,664 and 1,920 filled | 1,557 tok/s | - |
| Qwen3-0.6B | 1,024 | 1,998 tok/s | 46 ms |
| Qwen3-1.7B | 2,048, 128 and 384 filled | 1,488 tok/s | 48 ms |
| Qwen3-1.7B | 2,048, 1,664 and 1,920 filled | 1,020 tok/s | - |
| Qwen3-1.7B | 1,024 | 1,217 tok/s | 68 ms |

## Larger text models

The packages run with the script in their repository (`gemma.py`, `q35.py`, `llama.py`) on a Mac mini M4 with 32 GB and macOS 27.3. Prefill uses blocks of 64 tokens. Energy is the median of three rounds of 20 seconds and includes CPU, GPU, Neural Engine, memory and idle draw.

| Model | Context | Decode | Prefill | Energy per answer token | Energy per prompt token |
|---|---|---:|---:|---:|---:|
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-CoreML/blob/13a74669ce4764480694f7b267a9fed40eaa458e/BENCHMARKS.md#L12) | 4,096 tokens; 2,048 filled | 11.81 tok/s | 538.4 tok/s | [500 mJ](https://huggingface.co/Xylolabs/gemma-4-E4B-it-CoreML/blob/13a74669ce4764480694f7b267a9fed40eaa458e/BENCHMARKS.md#L20) | 12 mJ |
| [Qwen3.5-9B](https://huggingface.co/Xylolabs/Qwen3.5-9B-CoreML/blob/7c839bc9227bad1fe1c9eb9783628fa7a4867920/BENCHMARKS.md#L12) | 4,096 tokens; 2,048 filled | 7.64 tok/s | 348.9 tok/s | [702 mJ](https://huggingface.co/Xylolabs/Qwen3.5-9B-CoreML/blob/7c839bc9227bad1fe1c9eb9783628fa7a4867920/BENCHMARKS.md#L20) | 21 mJ |
| [Llama-3.1-8B-Instruct](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-CoreML/blob/c0de736f6b90528815b691ee48721744b1321876/BENCHMARKS.md#L12) | 4,096 tokens; 2,048 filled | 6.32 tok/s | 221.3 tok/s | [954 mJ](https://huggingface.co/Xylolabs/Llama-3.1-8B-Instruct-CoreML/blob/c0de736f6b90528815b691ee48721744b1321876/BENCHMARKS.md#L20) | 32 mJ |

## Text to image

These packages were measured on a Mac mini M4 with 32 GB and macOS 27.3. Time is for the whole picture. Energy includes CPU, GPU, Neural Engine, memory and idle draw.

| Model | Size | Steps | Time per picture | Energy per picture |
|---|---|---:|---:|---:|
| [FLUX.2-klein-4B](https://huggingface.co/Xylolabs/FLUX.2-klein-4B-CoreML/blob/05c90eea1d102ce1593b6c1006a5f9156ff2ce01/BENCHMARKS.md#L9) | 512 x 512 | 4 | 8.4 s | [69 J](https://huggingface.co/Xylolabs/FLUX.2-klein-4B-CoreML/blob/05c90eea1d102ce1593b6c1006a5f9156ff2ce01/BENCHMARKS.md#L12) |
| [FLUX.2-klein-4B](https://huggingface.co/Xylolabs/FLUX.2-klein-4B-CoreML/blob/05c90eea1d102ce1593b6c1006a5f9156ff2ce01/BENCHMARKS.md#L9) | 1,024 x 1,024 | 4 | 36.2 s | 294 J |
| [Z-Image-Turbo](https://huggingface.co/Xylolabs/Z-Image-Turbo-CoreML/blob/d4d2fa7ce378404b570a5a1b6d36fc7135ef4764/BENCHMARKS.md#L9) | 512 x 512 | 8 | 20.7 s | [177 J](https://huggingface.co/Xylolabs/Z-Image-Turbo-CoreML/blob/d4d2fa7ce378404b570a5a1b6d36fc7135ef4764/BENCHMARKS.md#L12) |
| [Z-Image-Turbo](https://huggingface.co/Xylolabs/Z-Image-Turbo-CoreML/blob/d4d2fa7ce378404b570a5a1b6d36fc7135ef4764/BENCHMARKS.md#L9) | 1,024 x 1,024 | 8 | 99.7 s | 821 J |
