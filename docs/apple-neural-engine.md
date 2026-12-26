# Apple Neural Engine (M4)

The Core ML packages in the first table were measured on a Mac mini with Apple M4, 32 GB memory, macOS 27.3 (26C62), Xcode 27.3 and coremltools 9.0. Each uses int8 weights and FP16 activations, with one input at a time. Core ML can assign some operations to the CPU.

Energy is the chip's estimate for CPU, GPU, Neural Engine and DRAM together, including idle power and excluding model loading. For images, loading and resizing are excluded. Each workload used two rounds of 40 seconds. The page layout runs started at no more than 1.3 W idle. The [CSV](../data/apple-neural-engine.csv) records the figures and conditions.

| Package | Input | Time | Energy | Measurement |
|---|---|---:|---:|---|
| [bge-m3](https://huggingface.co/Xylolabs/bge-m3-CoreML/blob/ba5c811f129883f80e7a92334c427751df67547d/BENCHMARKS.md#L50) | 40 queries, 20 each from Ko-StrategyQA and SciFact | 4.8 ms per query | 33 and 33 mJ per query | Mean time, two rounds |
| [bge-reranker-v2-m3](https://huggingface.co/Xylolabs/bge-reranker-v2-m3-CoreML/blob/3f8fac09e86e6c18537e38eb83158e4023dd9673/BENCHMARKS.md#L29) | 40 query-passage pairs, 54 to 512 tokens | 27.9 ms per pair | 176 and 183 mJ per pair | Mean time, two rounds |
| [RT-DETRv2-R18](https://huggingface.co/Xylolabs/rtdetr_v2_r18vd-CoreML/blob/19241d98a89904bab56772c276e3ca7b098fde3c/BENCHMARKS.md#L25) | 40 COCO val2017 images, 640 x 640 | 25.4 ms per image | 137 mJ per image | Mean of two rounds |
| [docling-layout-heron](https://huggingface.co/Xylolabs/docling-layout-heron-CoreML/blob/55a4c6bae919cf30c5dc10b51b916777edf38759/BENCHMARKS.md#L25) | 40 pages, 640 x 640 | 49.0 ms per page | 249 mJ per page | Mean of two rounds |

The repository cards include the scripts to run each package and their accuracy results.

## Text generation with xyloNPU

xyloNPU `v0.3.0` runs compatible `-CoreML` text-generation exports on macOS 15 or later.

The Core ML test program measured decode and prefill on a Mac mini M4 with 32 GB of memory, macOS 27.3 (26C62) and coremltools 9.0. Both packages use 8-bit lookup tables and FP16 activations. Decode uses one token per call. The reported rate is the mean of the medians from five calls at each of three fill levels.

| Model and build | Input and conditions | Decode | Source |
|---|---|---:|---|
| [Qwen3-0.6B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML) | Context of 2,048 tokens; 0, 512 and 1,900 filled | 29.0 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML/blob/b010cebf2ec87e238da6db178f66676dbaa7aabc/BENCHMARKS.md#L12) |
| [Qwen3-0.6B, 8-bit](https://huggingface.co/Xylolabs/Qwen3-0.6B-ctx1024-CoreML) | Context of 1,024 tokens; 0, 512 and 896 filled | 42.7 tok/s | [BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen3-0.6B-ctx1024-CoreML/blob/b440f5a9b06a726a097ad49a737a05feb2894fe7/BENCHMARKS.md#L11) |

In the Core ML test program, prefill in 64-token blocks measured 1,295 tok/s for the 2,048-token package and 1,998 tok/s for the 1,024-token package.

With 25 prompt tokens, `xylo-npu serve` reached the first word in 79 ms for the 2,048-token package and 46 ms for the 1,024-token package.
