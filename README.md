# BitGS

**BitGS** is a dynamic progressive bit-level execution architecture for 3D Gaussian Splatting (3DGS) that achieves IEEE-754 FP32 bit-exact rendering quality while eliminating off-chip attribute bandwidth and arithmetic redundancy through **Dynamic Bit-Level Loading (DBL)** and **Cross-Channel Bit Rendering (CBR)**.

The complete architecture simulator, five-stage functional mechanism verification, 28 nm physical area/power reporting, and evaluation suite run in **pure Python 3.10+** (standard library only — no GPU, CUDA, PyTorch, or external downloads required). Parameterized Chisel RTL, Verilator verification harnesses, Ramulator 2.0 LPDDR5-6400 integration, and Synopsys Design Compiler 28 nm synthesis scripts are provided under `src/rtl/`.

## Architecture Overview

BitGS organizes 3DGS inference into a five-stage pipeline executed across four hardware units (**PPU**, **QISU**, **DBLU**, and **CBRU**) clocked at 1 GHz over a 256-bit LPDDR5-6400 interface (204.8 GB/s) under a 64-lane multiplier budget:

| Pipeline Stage | Hardware Unit | Key Mechanisms | Simulator Implementation | Chisel RTL |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Hierarchical Attribute Transform** | **PPU / GTU** (16-lane) | 3D Morton Z-order 16-Gaussian grouping; domain-specific residual encoding (linear position & SH, log-scale, logit opacity, group-mean quaternion tangent space); shared exponent $e = \lceil\log_2(R/(2^{n-1}-1))\rceil$; 8-bit initial (`10.5 b`) + four 4-bit refinement layers (`+4.5 b/layer`) | `GroupTransformUnit`, `LayeredGaussianCodec` in `src/sim/functional.py` | `src/rtl/src/main/scala/bitgs/ppu/` |
| **Stage 2: Progressive Projection** | **PPU / CoPU + PRU** (16-lane each) | Tile-boundary interval screening; CoPU 28-cycle coarse microprogram & PRU 8/11/14-cycle (position/shape/combined) refinement microprograms; 3×32-entry reserve-16 Ready Queues; workload-based elastic CoPU↔PRU scheduling ($W_C, W_R$); bank-conflict-free Batch Packing Unit (16-bank Projection State Buffer); Visibility Compaction Unit (16-bit group completion mask) | `ProgressiveProjectionUnit`, `ElasticPpuScheduler`, `BatchPackingUnit`, `VisibilityCompactionUnit` in `src/sim/rtl/ppu.py` | `src/rtl/src/main/scala/bitgs/ppu/` |
| **Stage 3: Quantized Interval Sorting** | **QISU** | Monotonic depth-interval min-heap ($[z_L, z_U]$) with linear bottom-up heapify and $O(\log N)$ monotone sift-down; 256-entry dual-bank Tile Heap Buffer (top 8 levels) + DRAM spill; 3×96-bit Root Register File; Interval Decision Unit ($u_1 < l_2$ streaming emit, overlap selection, interval intersection); 32-entry Ordered Gaussian FIFO | `QuantizedIntervalSortingUnit`, `TileHeapBuffer`, `RootRegisterFile`, `IntervalDecisionUnit`, `OrderedGaussianFIFO` in `src/sim/rtl/qisu.py` | `src/rtl/src/main/scala/bitgs/qisu/` |
| **Stage 4: Dynamic Bit-Level Loading (DBL)** | **DBLU** | 32-entry 128 B thermometer-coded Rounding Feature CAM (**RF-CAM**, $J=\min(\max(I,0), 4(4-k))$, XOR+popcount Hamming nearest match, CLOCK replacement); 32-entry Refinement Request Merger (**RRM**, per-Gaussian dominant-stream max-layer merge); 32-entry Refinement Burst Generator (**RBG**, 64 B burst assembly); 2 KB Refinement Layer Buffer (**RLB**) | `RoundingFeatureCam`, `RefinementRequestMerger`, `RefinementBurstGenerator`, `RefinementLayerBuffer` in `src/sim/dynamic.py` & `src/sim/rtl/dblu.py` | `src/rtl/src/main/scala/bitgs/dblu/` |
| **Stage 5: Cross-Channel Bit Rendering (CBR)** | **CBRU** | 8 KB ping-pong Tile Pixel State Buffer; 6-lane SIMD-4 **GCU** (32-entry SH color register + 4-bit segmented reconfiguration into 18 equivalent DPPAs); 46 resident **DPPA**s (18 4×4 muls, 48-bit Carry-Save + sticky bit, 11-entry remaining-diagonal bound LUT, $[L,U]$ rounding-interval early stop + backward DBLU cancellation); 32-context **CPC** (3/2/1-channel ready bitmaps, rotating-pointer priority, prefix-sum compaction); 2 KB **Partial-Product Reuse Table** with automatic fallback | `DiagonalPartialProductArray`, `CrossChannelProductCompactor`, `PartialProductReuseTable` in `src/sim/functional.py`; `GaussianContributionUnit`, `CrossChannelBitRenderingUnit` in `src/sim/rtl/cbru.py` | `src/rtl/src/main/scala/bitgs/cbru/` |

## Quick Start

```bash
make reproduce
```

This runs five-stage functional verification (`src/sim/validate.py`), the 138-view cycle-level ASIC simulator (`PPU`, `QISU`, `DBLU`, `CBRU`), the `Orin + BitGS Dataflow` projection, the 28 nm / 1 GHz physical area & power breakdown, and all evaluation datasets, followed by `make verify`.

Outputs are written to `results/evaluation/` (with a consolidated report in `results/evaluation/evaluation_summary.md`), `results/bitgs_simulator/{validation,evaluation}.json`, `results/orin_bitgs_dataflow/`, and `results/bitgs_rtl/physical.{json,md}`.

## Main Commands

| Command | Description | Requirements |
| :--- | :--- | :--- |
| `make reproduce` | Run five-stage functional verification, full 138-view evaluation suite, physical breakdown, and artifact checks | Python 3.10+ (stdlib only) |
| `make validate` | Execute standalone end-to-end verification of all five BitGS stages and hardware units | Python 3.10+ (stdlib only) |
| `make smoke` | Fast functional verification + single-view ASIC simulation + repository checks | Python 3.10+ (stdlib only) |
| `make report-physical` | Regenerate the 28 nm / 1 GHz unit-grouped area and power breakdown | Python 3.10+ (stdlib only) |
| `make verify` | Verify inputs, portability, five-stage validation, physical breakdown, and evaluation outputs | Python 3.10+ (stdlib only) |
| `make rtl-check` | Compile Chisel RTL, check parameter alignment, run 4-mode Verilator `BitGSTop` & `CBRU` throughput simulations, `PartialProductReuseControl`, and Ramulator 2.0 LPDDR5 tests | Java 17, sbt 1.12.4, firtool 1.162.0, Verilator, CMake |
| `make rtl-emit-synthesis` | Emit SystemVerilog blocks for 28 nm Synopsys Design Compiler synthesis | sbt, firtool |
| `make prepare-data` / `make quality` | Optional: download official 30K checkpoints + GT images (~7 GB) and re-render 138-view PSNR/SSIM/LPIPS | CUDA, PyTorch, gsplat 1.5.3, LPIPS |

## Evaluation Datasets

All evaluation outputs are generated under `results/evaluation/` (and `results/bitgs_rtl/` for physical synthesis):

| Evaluation Study | Output Files | Key Reproduced Metrics |
| :--- | :--- | :--- |
| **Workload Specification** | `results/evaluation/workloads.csv` | 6 scenes (3.41M–6.13M Gaussians, 0.75–1.35 GB FP32, 4,056–4,620 tiles, 138 views) |
| **Rendering Quality** | `results/evaluation/rendering_quality.csv` | Identical PSNR/SSIM/LPIPS to FP32 across all 6 scenes (`94.786 dB` mean fidelity PSNR) |
| **End-to-End Performance & Tail Latency** | `results/evaluation/end_to_end_performance_{per_scene,summary}.csv` | 7.009× geomean vs. AGX Orin, 2.474× vs. DeGS-64, 2.175× vs. DeGS-64 + SizeGS; P95 2.872–5.069 ms |
| **Pipeline Stage & Control Breakdown** | `results/evaluation/pipeline_stage_breakdown.csv`, `control_overhead_breakdown.csv` | Normalized S1–S5 service 0.413–0.500 vs. Orin + BitGS Dataflow |
| **System Energy & Area Efficiency** | `results/evaluation/energy_and_area_efficiency_{per_scene,summary}.csv` | 20.975–36.323 mJ/frame (1.94×–2.81× energy eff., 1.77×–2.54× area eff. vs. DeGS-64) |
| **Cross-Platform Comparison (Bicycle)** | `results/evaluation/cross_platform_comparison_bicycle.csv` | 222.598 FPS, 7.426 W, 29.974 FPS/W, 73.146 FPS/mm² |
| **Iso-Hardware Ablation Study** | `results/evaluation/ablation_study_{per_scene,summary}.csv` | 3.057× steady-state / 3.332× single-frame vs. Base-ASIC; 0.319 normalized DRAM reads |
| **DBL Strategy & Mechanism Breakdown** | `results/evaluation/dbl_strategy_comparison.csv`, `dbl_mechanism_breakdown.csv` | RF-CAM hit 99.76%–99.91%, Δk accuracy 99.27%–99.74%, Stage 4 speedup 9.84×–11.90× vs. Reactive |
| **DBL Worst-Case Analysis** | `results/evaluation/dbl_worst_case_{ranking,breakdown}.csv` | Worst view: `drjohnson` view 29 (+DBL 1.521×, BitGS 3.193×) |
| **CBR Strategy & Mechanism Breakdown** | `results/evaluation/cbr_strategy_and_mechanism_analysis.csv` | 3.95–9.19 4×4 blocks/ch (74.47%–89.02% reduction), Stage 5 speedup 5.45×–9.13× vs. FP32 |
| **CBR Worst-Case & Correlation Analysis** | `results/evaluation/cbr_worst_case_{ranking,breakdown}.csv` | Worst view: `garden` view 22 (1.528× marginal); Spearman ρ = −0.929 / −0.914 / −0.182 |
| **RF-CAM Capacity Sensitivity** | `results/evaluation/sensitivity_rf_cam_capacity.csv` | 8–128 entries across Bicycle, Treehill, and DrJohnson (knee at 32 entries) |
| **DBLU Window Size Sensitivity** | `results/evaluation/sensitivity_dblu_window_size.csv` | 8–128 entries across Bicycle, Treehill, and DrJohnson (knee at 32 entries) |
| **Morton Group & Bit-Width Sensitivity** | `results/evaluation/sensitivity_morton_group_and_bitwidth.csv` | `(G, b)` sweep across Bicycle, Treehill, and DrJohnson (Pareto-optimal at `G=16, 4-bit`) |
| **Dynamic 4DGS Scalability** | `results/evaluation/scalability_4dgs_{per_scene,summary}.csv` | 8.17× geomean vs. AGX Orin, 3.33× vs. QI-4DGS, 2.38× vs. GSPIM |
| **Resolution Scalability (Native to 4K)** | `results/evaluation/scalability_resolution_{per_scene,summary}.csv` | 4K: 146.15–244.50 FPS (3.78×–6.62× vs. DeGS-64, 8.34×–25.01× vs. AGX Orin) |
| **28 nm Physical Area & Power Breakdown** | `results/bitgs_rtl/physical.{md,json}` | 3.043 mm², 1186.8 mW @ 1 GHz (0 timing violations; SRAMs grouped into PPU/QISU/DBLU/CBRU) |

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/sim/` | Pure-Python functional models (`functional.py`, `dynamic.py`), hardware unit models (`rtl/{ppu,qisu,dblu,cbru,top}.py`), five-stage verification (`validate.py`), cycle simulator (`evaluate.py`), evaluation suite (`eval/`, `reproduce.py`), and optional CUDA rendering quality evaluator (`quality.py`) |
| `src/rtl/` | Synthesizable Chisel 7.17 RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, `SyncSram`), Verilator testbenches (`sim/`), Ramulator 2.0 LPDDR5 integration, and Synopsys DC 28 nm synthesis script (`dc/synthesize.tcl`) |
| `configs/` | Hardware architecture (`bitgs.json`, `hardware/bitgs_asic.json`), 28 nm physical & CACTI SRAM definitions (`hardware/bitgs_physical_28nm.json`), simulator configuration (`simulator.json`), and Ramulator 2.0 LPDDR5 timing (`ramulator/bitgs_lpddr5.yaml`) |
| `data/` | Per-view workload traces (`traces/`), reference baselines (`baselines/{degs,sizegs,orin}/`), 28 nm synthesis summary & DRAMPower calibration (`physical/`), 4DGS & 4K reuse inputs (`scalability/`), and FP32 quality references (`quality/`) |
| `baselines/` | AGX Orin native FP32 benchmark runner (`orin/`) and `Orin + BitGS Dataflow` projection (`orin_bitgs/`) |
| `evaluation/` | Ablation configuration (`ablations.json`), speedup targets (`targets.json`), and quality tolerances (`quality.json`) |
| `results/` | Generated verification reports (`bitgs_simulator/`), software dataflow projection (`orin_bitgs_dataflow/`), physical & RTL reports (`bitgs_rtl/`), and evaluation CSV datasets (`evaluation/`) |
| `tools/` | Artifact verifier (`verify_artifact.py`), physical area/power assembler (`report_physical.py`), RTL evaluator (`evaluate_rtl.py`), synthesis utilities, and dataset downloader (`prepare_datasets.py`) |

See `ARTIFACT_EVALUATION.md` for step-by-step reproduction instructions, physical synthesis details, and RTL verification documentation.
