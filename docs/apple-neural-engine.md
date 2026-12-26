# Apple Neural Engine (M4)

These Core ML packages were measured on a Mac mini with Apple M4, 32 GB memory, macOS 27.3 (26C62), Xcode 27.3 and coremltools 9.0. Each uses int8 weights and FP16 activations, with one input at a time. Core ML can assign some operations to the CPU.

Energy is the chip's estimate for CPU, GPU, Neural Engine and DRAM together, including idle power and excluding model loading. For images, loading and resizing are excluded. Each workload used two rounds of 40 seconds. The page layout runs started at no more than 1.3 W idle. The [CSV](../data/apple-neural-engine.csv) records the figures and conditions.

| Package | Input | Time | Energy | Measurement |
|---|---|---:|---:|---|
| [bge-m3](https://huggingface.co/Xylolabs/bge-m3-CoreML/blob/ba5c811f129883f80e7a92334c427751df67547d/BENCHMARKS.md#L50) | 40 queries, 20 each from Ko-StrategyQA and SciFact | 4.8 ms per query | 33 and 33 mJ per query | Mean time, two rounds |
| [bge-reranker-v2-m3](https://huggingface.co/Xylolabs/bge-reranker-v2-m3-CoreML/blob/3f8fac09e86e6c18537e38eb83158e4023dd9673/BENCHMARKS.md#L29) | 40 query-passage pairs, 54 to 512 tokens | 27.9 ms per pair | 176 and 183 mJ per pair | Mean time, two rounds |
| [RT-DETRv2-R18](https://huggingface.co/Xylolabs/rtdetr_v2_r18vd-CoreML/blob/19241d98a89904bab56772c276e3ca7b098fde3c/BENCHMARKS.md#L25) | 40 COCO val2017 images, 640 x 640 | 25.4 ms per image | 137 mJ per image | Mean of two rounds |
| [docling-layout-heron](https://huggingface.co/Xylolabs/docling-layout-heron-CoreML/blob/55a4c6bae919cf30c5dc10b51b916777edf38759/BENCHMARKS.md#L25) | 40 pages, 640 x 640 | 49.0 ms per page | 249 mJ per page | Mean of two rounds |

The repository cards include the scripts to run each package and their accuracy results.
