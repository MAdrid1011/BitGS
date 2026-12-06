# BitGS

**BitGS** is a dynamic progressive bit-level dataflow accelerator for 3D Gaussian Splatting (3DGS) that preserves IEEE-754 FP32 rendering fidelity while eliminating off-chip attribute bandwidth and arithmetic redundancy through **Dynamic Bit-Level Loading (DBL)** and **Cross-Channel Bit Rendering (CBR)**.

This repository contains the parameterized Chisel RTL (`src/rtl/`), Verilator + Ramulator 2.0 LPDDR5-6400 co-simulation harnesses, Synopsys Design Compiler 28 nm synthesis flow and CACTI SRAM definitions, DRAMPower LPDDR5 energy calibration, bit-exact five-stage functional reference model, and the 6-scene / 138-view evaluation suite.

## Architecture Overview

BitGS organizes 3DGS inference into a five-stage closed-loop pipeline mapped onto four hardware units (**PPU**, **QISU**, **DBLU**, and **CBRU**) clocked at **1 GHz** over a **256-bit LPDDR5-6400** external memory interface (204.8 GB/s peak bandwidth, 16 channels) under a matched 64-way multiplier budget (36 4×4 partial products equated to one 24-bit mantissa multiply) with explicit synchronous 1R1W SRAM macro boundaries (`SyncSram.scala`, 43.25 KB total on-chip SRAM):

| Pipeline Stage | Hardware Unit | Key Dataflow & Microarchitecture Mechanisms | Chisel RTL | Functional Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Hierarchical Attribute Transform** | **PPU / GTU** (16-lane) | 3D Morton Z-order 16-Gaussian grouping; domain-specific residual encoding (linear position & 16-basis degree-3 SH, log-scale, logit opacity, group-mean quaternion tangent space); shared exponent with delta-width selection; 8-bit base plane + four 4-bit unsigned refinement planes in planar DRAM layout `(stream, layer, morton_group)` | `src/rtl/src/main/scala/bitgs/rtl/ppu/GroupTransformUnit.scala` | `GroupTransformUnit`, `LayeredGaussianCodec`, `LayeredPlanarMemory` in `src/sim/functional.py` |
| **Stage 2: Progressive Projection** | **PPU / CoPU + PRU** (16-lane each) | Tile-boundary interval screening; CoPU coarse microprogram (28 cycles) & PRU incremental position/shape/combined updates (8/11/14 cycles); 3×32-entry reserve-16 Ready Queues; workload-based elastic CoPU↔PRU scheduling; bank-conflict-free Batch Packing Unit (16-bank 16 KB Projection State Buffer); Visibility Compaction Unit; unified PRU feedback for Stage 3/4 refinements | `src/rtl/src/main/scala/bitgs/rtl/ppu/` | `ProgressiveProjectionUnit`, `ElasticPpuScheduler`, `BatchPackingUnit`, `VisibilityCompactionUnit` in `src/sim/rtl/ppu.py` |
| **Stage 3: Quantized Interval Sorting** | **QISU** | Monotonic depth-interval min-heap keyed by lower bound with linear bottom-up build, live PRU refinement callbacks on overlap, interval intersection, and downward sifting; 256-entry dual-bank 3 KB Tile Heap Buffer (top 8 levels) + DRAM spill; 3×96-bit Root Register File; Interval Decision Unit; 32-entry 256 B Ordered Gaussian FIFO | `src/rtl/src/main/scala/bitgs/rtl/qisu/` | `QuantizedIntervalSortingUnit`, `TileHeapBuffer`, `RootRegisterFile`, `IntervalDecisionUnit`, `OrderedGaussianFIFO` in `src/sim/rtl/qisu.py` |
| **Stage 4: Dynamic Bit-Level Loading (DBL)** | **DBLU** | 32-entry 128 B thermometer-coded Rounding Feature CAM (**RF-CAM**, XOR+popcount Hamming nearest match, CLOCK replacement, $\Delta k_{\text{used}}$ feedback); 32-entry Refinement Request Merger (**RRM**); 32-entry Refinement Burst Generator (**RBG**, 64 B aligned bursts); 2 KB Refinement Layer Buffer (**RLB**) routing geometry→PRU and appearance→GCU | `src/rtl/src/main/scala/bitgs/rtl/dblu/` | `RoundingFeatureCam`, `RefinementRequestMerger`, `RefinementBurstGenerator`, `RefinementLayerBuffer` in `src/sim/dynamic.py` & `src/sim/rtl/dblu.py` |
| **Stage 5: Cross-Channel Bit Rendering (CBR)** | **CBRU** | 8 KB ping-pong `TilePixelStateBuffer` for dual 16×16 tiles with 512-bit busy bitmap; 6-lane SIMD-4 **GCU** (32-entry degree-3 SH color/basis register + 18-DPPA dynamic slice reconfiguration); 46 resident **DPPA**s (18 4×4 multipliers, 48-bit Carry-Save + sticky bit with incremental continuation, 11-entry remaining-diagonal bound LUT, $[L,U]$ early stop + backward DBLU cancellation); 32-context **CPC** compaction network; 2 KB **Partial-Product Reuse Table** with automatic fallback | `src/rtl/src/main/scala/bitgs/rtl/cbru/` | `DiagonalPartialProductArray`, `CrossChannelProductCompactor`, `PartialProductReuseTable` in `src/sim/functional.py`; `CrossChannelBitRenderingUnit` in `src/sim/rtl/cbru.py`; closed-loop `BitGSTop` in `src/sim/rtl/top.py` |

## Evaluation Methodology Alignment

The reproduction workflow follows the evaluation methodology end-to-end:

1. **Chisel RTL & Verilator + Ramulator 2.0 Co-Simulation (`make rtl-cosim`)**:
   - Compiles the parameterized Chisel RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `SyncSram`) and validates exact hardware parameter alignment (`tools/check_rtl_contract.py`) against `configs/hardware/bitgs_asic.json`.
   - Couples Verilated `BitGSTop` directly with **Ramulator 2.0** (`third_party/ramulator2`, `configs/ramulator/bitgs_lpddr5.yaml`) at 1 GHz, modeling 16-channel 256-bit LPDDR5-6400 queues, FRFCFS bank scheduling, open-row buffer hits/misses/conflicts, and AllBank refresh across all four ablation modes (`asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, `asic_bitgs`), while verifying bitwise RTL-to-functional FP32 RGB equivalence.
   - Runs `VCrossChannelBitRenderingUnit`, `VPartialProductReuseControl`, and the 16-channel LPDDR5-6400 stream co-simulator (`bitgs_lpddr5_cosim`) to characterize sustained LPDDR5-6400 timing, row-buffer behavior, and refresh activity.
2. **Five-Stage Functional Equivalence & 138-View Evaluation (`make evaluate`)**:
   - Verifies end-to-end closed-loop five-stage execution (`BitGSTop.execute_frame`) against a monolithic FP32 3DGS renderer (zero FP32 bit mismatches, exact QISU DRAM-spill ordering, ablation monotonicity).
   - Evaluates all 6 official scenes (Bicycle, Garden, Stump, Treehill, Flowers, DrJohnson; 3.41M–6.13M Gaussians; 138 official test views; 30,000-iteration checkpoints; degree-3 SH; $1/255$ alpha and $10^{-4}$ transmittance thresholds) using the Ramulator 2.0 LPDDR5-6400 timing profile and DRAMPower LPDDR5 energy calibration (`data/physical/drampower/`), generating all evaluation tables under `results/evaluation/`.
3. **28 nm Physical Synthesis & CACTI SRAM Modeling (`make rtl-emit-synthesis`, `tools/run_dc_synthesis.sh`, `make report-physical`)**:
   - Emits production SystemVerilog blocks for Synopsys Design Compiler (`src/rtl/dc/synthesize.tcl`) targeting TSMC 28 nm TT 0.8 V 25 °C at 1 GHz (0 timing violations, 0.9258 ns DPPA worst path; clock and local interconnect overhead inside parent units).
   - Combines logic synthesis metrics (`data/physical/dc_28nm_summary.json` or fresh `--dc-root`) with 28 nm CACTI 1R1W SRAM macros (`configs/hardware/bitgs_physical_28nm.json`) into the unit-grouped area and power breakdown (`results/bitgs_rtl/physical.{json,md}`).
4. **GPU Baselines & Full-Scene Rendering Quality (`make prepare-data`, `make quality`, `tools/run_orin_baseline.sh`)**:
   - Optional CUDA workflow on NVIDIA Jetson AGX Orin (MAXN mode, locked 1.30 GHz GPU/memory clocks, gsplat 1.5.3, PyTorch 2.14.0, CUDA 13.2, <5% CV) or desktop CUDA GPU to download official 30K checkpoints + ground-truth views and re-render 138-view FP32 and BitGS PSNR/SSIM/LPIPS metrics.

## Quick Start

```bash
# Install Chisel/Verilator prerequisites if not already present (see environment/README.md)
make rtl-setup

# Run complete reproduction workflow:
# Verilator + Ramulator 2.0 co-simulation, 28 nm physical report, 138-view evaluation, and verification
make reproduce
```

Generated outputs are written to `results/` (gitignored):
- `results/bitgs_rtl/evaluation.json` and `results/bitgs_rtl/lpddr5_cosim.json` — Verilator + Ramulator 2.0 co-simulation results and 16-channel LPDDR5-6400 timing/row-buffer/refresh profile
- `results/bitgs_rtl/physical.{json,md}` — 28 nm / 1 GHz unit-grouped area, power, and timing closure report
- `results/bitgs_simulator/validation.json` and `results/bitgs_simulator/evaluation.json` — five-stage closed-loop functional verification and 138-view hardware evaluation
- `results/evaluation/*.csv` and `results/evaluation/evaluation_summary.md` — all per-scene, ablation, DBL/CBR mechanism, worst-case, sensitivity, and scalability tables

## Main Commands

| Command | Description | Requirements |
| :--- | :--- | :--- |
| `make reproduce` | Run Chisel RTL + Verilator + Ramulator 2.0 co-simulation, 28 nm physical report, 138-view evaluation suite, and artifact verification | Java 17, sbt 1.12.4, firtool 1.162.0, Verilator 5.x, CMake, Python 3.10+ |
| `make rtl-cosim` | Compile Chisel RTL, check parameter contract, run 4-mode `BitGSTop` + Ramulator 2.0 LPDDR5-6400 co-simulation, `CBRU`, `PartialProductReuseControl`, and `bitgs_lpddr5_cosim` | Java 17, sbt 1.12.4, firtool 1.162.0, Verilator 5.x, CMake |
| `make rtl-emit-synthesis` | Emit production SystemVerilog blocks for 28 nm Synopsys Design Compiler synthesis | Java 17, sbt 1.12.4, firtool 1.162.0 |
| `make report-physical` | Assemble the 28 nm / 1 GHz unit-grouped area, power, and timing report (DC + CACTI 1R1W SRAM) | Python 3.10+ (stdlib only) |
| `make validate` | Execute standalone five-stage closed-loop functional equivalence verification (`BitGSTop.execute_frame`) | Python 3.10+ (stdlib only) |
| `make evaluate` | Run five-stage validation, 138-view evaluation (consuming Ramulator 2.0 LPDDR5-6400 profile), DRAMPower energy accounting, and all evaluation CSVs | Python 3.10+ (stdlib only) |
| `make verify` | Verify inputs, repository portability, RTL/functional invariants, timing closure, and generated evaluation schemas | Python 3.10+ (stdlib only) |
| `make prepare-data` / `make quality` | Optional: download official 30K checkpoints + GT images and re-render 138-view PSNR/SSIM/LPIPS | CUDA, PyTorch, gsplat 1.5.3, LPIPS |

## Generated Evaluation Datasets

Running `make reproduce` generates the following datasets under `results/evaluation/` (and `results/bitgs_rtl/` for RTL co-simulation and physical synthesis):

| Evaluation Study | Output Files | Description |
| :--- | :--- | :--- |
| **Workload Specification** | `results/evaluation/workloads.csv` | 6 official 3DGS scenes (3.41M–6.13M Gaussians, 0.75–1.35 GB FP32, 4,056–4,620 tiles, 138 test views) |
| **Rendering Quality** | `results/evaluation/rendering_quality.csv` | Per-scene PSNR, SSIM, and LPIPS across FP32 reference, SizeGS, and BitGS |
| **End-to-End Performance & Tail Latency** | `results/evaluation/end_to_end_performance_{per_scene,summary}.csv` | Steady-state frame interval, FPS, P95 latency, and baseline comparisons across all 6 scenes |
| **Pipeline Stage & Control Breakdown** | `results/evaluation/pipeline_stage_breakdown.csv`, `control_overhead_breakdown.csv` | Normalized S1–S5 service decomposition and per-unit control overhead |
| **System Energy & Area Efficiency** | `results/evaluation/energy_and_area_efficiency_{per_scene,summary}.csv` | 28 nm core (DC + CACTI) and LPDDR5-6400 (DRAMPower) per-frame energy and area efficiency |
| **Cross-Platform Comparison (Bicycle)** | `results/evaluation/cross_platform_comparison_bicycle.csv` | Native system comparison across AGX Orin, RTX 5090, GSPIM, GCC, DeGS-64, and BitGS |
| **Iso-Hardware Ablation Study** | `results/evaluation/ablation_study_{per_scene,summary}.csv` | Four-mode iso-hardware ablation (`Base-ASIC`, `+DBL`, `+CBR`, `BitGS`) and DRAM read reduction |
| **DBL Strategy & Mechanism Breakdown** | `results/evaluation/dbl_strategy_comparison.csv`, `dbl_mechanism_breakdown.csv` | Attribute-loading strategy comparison and Stage 4 unit breakdown (`RRM`, `RBG`, `RF-CAM`) |
| **DBL Worst-Case Analysis** | `results/evaluation/dbl_worst_case_{ranking,breakdown}.csv` | All-138-view `+DBL` scan and worst-view module breakdown |
| **CBR Strategy & Mechanism Breakdown** | `results/evaluation/cbr_strategy_and_mechanism_analysis.csv` | Bit-rendering strategy comparison and Stage 5 unit breakdown (`DPPA`, `CPC`, `GCU-Reconf`) |
| **CBR Worst-Case & Correlation Analysis** | `results/evaluation/cbr_worst_case_{ranking,breakdown}.csv` | All-138-view CBR marginal scan, worst-view breakdown, and Spearman correlation inputs |
| **Sensitivity Studies** | `results/evaluation/sensitivity_{rf_cam_capacity,dblu_window_size,morton_group_and_bitwidth}.csv` | Three-scene sweeps (Bicycle, Treehill, DrJohnson) for RF-CAM size, DBLU window, and `(G, b)` |
| **Scalability Studies** | `results/evaluation/scalability_{4dgs,resolution}_{per_scene,summary}.csv` | Dynamic 4DGS (6 scenes) and resolution scaling (Native, 1080p, 2K, 4K) |
| **Verilator + Ramulator 2.0 Co-Sim & Physical** | `results/bitgs_rtl/{evaluation,lpddr5_cosim,physical}.json`, `physical.md` | 4-mode RTL bitwise equivalence, 16-ch LPDDR5-6400 Ramulator 2.0 stats, and 28 nm DC + CACTI breakdown |

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/rtl/` | Parameterized Chisel 7.17 RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, `SyncSram`), Verilator + Ramulator 2.0 co-simulation harnesses (`sim/`), and Synopsys DC 28 nm synthesis script (`dc/synthesize.tcl`) |
| `third_party/ramulator2/` | Pinned Ramulator 2.0 submodule modeling 256-bit LPDDR5-6400 memory queues, FRFCFS scheduling, row-buffer conflicts, and AllBank refresh |
| `src/sim/` | Bit-exact five-stage functional reference (`functional.py`, `dynamic.py`, `rtl/{ppu,qisu,dblu,cbru,top}.py`), closed-loop equivalence verifier (`validate.py`), Ramulator-backed 138-view evaluation suite (`evaluate.py`, `eval/`, `reproduce.py`), and CUDA quality evaluator (`quality.py`) |
| `configs/` | Architecture specification (`bitgs.json`, `hardware/bitgs_asic.json`), 28 nm DC + CACTI SRAM definitions (`hardware/bitgs_physical_28nm.json`), DeGS-64 platform config (`platforms/degs_lpddr5_204p8.json`), and Ramulator 2.0 LPDDR5-6400 config (`ramulator/bitgs_lpddr5.yaml`) |
| `data/` | Per-view workload traces (`traces/`), reference baselines (`baselines/{orin,degs,sizegs}/`), 28 nm DC synthesis summary & DRAMPower LPDDR5-6400 calibration (`physical/`), 4DGS & 4K workload profiles (`scalability/`), and FP32 quality references (`quality/`) |
| `baselines/` | NVIDIA Jetson AGX Orin native FP32 benchmark runner (`orin/`) and `Orin + BitGS Dataflow` runner (`orin_bitgs/`) |
| `evaluation/` | Ablation definitions (`ablations.json`), baseline table references (`targets.json`), and quality verification tolerances (`quality.json`) |
| `tools/` | Verilator + Ramulator 2.0 co-sim collector (`evaluate_rtl.py`), RTL contract checker (`check_rtl_contract.py`), 28 nm DC/CACTI physical report generator (`report_physical.py`), DC synthesis runner (`run_dc_synthesis.sh`, `parse_dc_reports.py`), dataset downloader (`prepare_datasets.py`), and artifact verifier (`verify_artifact.py`) |

See [`ARTIFACT_EVALUATION.md`](ARTIFACT_EVALUATION.md) for detailed step-by-step reproduction instructions covering Chisel RTL, Verilator + Ramulator 2.0 co-simulation, 28 nm physical synthesis, DRAMPower calibration, and optional CUDA quality re-evaluation.
