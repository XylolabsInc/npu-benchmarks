# Mobilint MLA100 (ARIES)

Measurements on a Mobilint MLA100 card (PCIe 4.0 x8 at 16 GT/s, ARIES NPU, 2 clusters / 8 local cores + 2 global cores, 16 GiB LPDDR4X across 4 x 4 GiB banks, 1,250 MHz NPU / 1,000 MHz NoC active clocks, firmware `1.2.8`; host: AMD Ryzen 5 9600X 6C/12T, AMD B850, 64 GB [2x32 GB] DDR5-5200, 2 TB NVMe SSD PCIe 5.0 x4 at 32 GT/s, Ubuntu 26.04.1 LTS / Linux `7.0.0-48-generic`, IOMMU `DMA`) using our open Linux kernel driver ([aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), `1.15.0`, commit `a1bfa28`), pure-Rust runtime ([aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), commits `215992d` / `514ed02`), and clean-room compiler ([aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), `mxcc` v4).

[aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) · [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) · [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) · [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) · [MLA100 CSV](../data/mobilint-mla100.csv)

## Clean-room compiled LLM (`skt/A.X-3.1-Light`, `aries-open-compiler`)

Full 32-layer `skt/A.X-3.1-Light` (7.26B, MHA 32/32, `hidden_size = 4096`, `intermediate_size = 10880`, `vocab_size = 102400`) compiled from Hugging Face weights by our open compiler (`mxcc`) across all 4 DDR banks and executed directly on `/dev/aries0` (`aries-open-driver@a1bfa28`, firmware `1.2.8`, batch 1, greedy, MTP off). All 7 linear projections per layer and LM-head shards run on the NPU; RMSNorm, RoPE, SwiGLU, and cached attention run on the host.

| Quantization arm | Prompt | Resident DDR (MiB) | Load (s) | Decode (tokens/s) | Total / NPU / Host (ms/tok) | Verification |
| --- | --- | ---: | ---: | ---: | --- | --- |
| W4A8 + W8 head, 8-core fused + `--mmap-imem` (`1,032` subgraphs, `129` waves x 8 cores) | KO chat (16 out) | 3,521.31 | 3.51 | 14.25 | 70.19 / 67.62 / 2.57 | Coherent Korean response; token-exact vs 1-core W4A8 |
| W4A8 + W8 head, 8-core fused + `--mmap-imem` (`1,032` subgraphs, `129` waves x 8 cores) | EN chat (16 out) | 3,521.31 | 3.51 | 13.91 | 71.91 / 68.75 / 3.16 | Coherent English response; token-exact vs 1-core W4A8 |
| W4A8 + W8 head, 1-core `--parallel-qkv` (`225` subgraphs) | EN chat (16 out) | 3,483.25 | 4.28 | 11.87 | 84.27 / 81.66 / 2.61 | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W4A8 + W8 head, 1-core `--parallel-qkv` (`225` subgraphs) | KO chat (16 out) | 3,483.25 | 4.28 | 11.84 | 84.47 / 81.73 / 2.74 | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W8A8 (`225` subgraphs) | EN (7 in / 16 out) | 6,546.94 | 9.30 | 6.56 | 152.37 / 149.42 / 2.95 | Answers `Seoul.` on capital prompt; Layer-0 7/7 bit-exact (`max_err = 0`) |
| W8A8 (`225` subgraphs) | KO chat (11 in / 16 out) | 6,546.94 | 8.57 | 6.54 | 152.97 / 149.46 / 3.51 | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |

All 17 clean-room DMA and INT8/W4 GEMM micro-probes (`64x64` through `10880x4096` and `4096x10880`) passed bit-exact against simulation on firmware `1.2.8` (`max_err = 0`, `cos = 1.000000`, `77.01 ms` total), alongside all 14 real Layer-0 W4A8 (`40.03 ms`) and W8A8 (`73.17 ms`) weight projections.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
