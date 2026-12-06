# BitGS Artifact Evaluation Guide

## 1. Overview

This guide describes how to reproduce the **BitGS** hardware implementation, Verilator + Ramulator 2.0 co-simulation, five-stage functional equivalence verification, 28 nm physical synthesis breakdown, DRAMPower LPDDR5 energy accounting, and 138-view evaluation suite following the paper's Methodology section:

1. **Parameterized Chisel RTL & Contract Verification (`make rtl-cosim`)**: Compiles the synthesizable Chisel 7.17 RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, and `SyncSram` 1R1W SRAM replacement boundaries) and verifies 1:1 parameter alignment (`tools/check_rtl_contract.py`) against `configs/hardware/bitgs_asic.json`.
2. **Verilator + Ramulator 2.0 Co-Simulation (`make rtl-cosim`)**: Links Verilated `BitGSTop` directly against **Ramulator 2.0** (`third_party/ramulator2`, `configs/ramulator/bitgs_lpddr5.yaml`) at 1 GHz to model 256-bit LPDDR5-6400 request queues, FRFCFS bank scheduling, open-row buffer hits/misses/conflicts, and AllBank refresh across all four ablation modes (`asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, `asic_bitgs`), verifying bitwise RTL-to-functional FP32 RGB equivalence. Also runs `VCrossChannelBitRenderingUnit`, `VPartialProductReuseControl`, and `bitgs_lpddr5_cosim` to characterize 16-channel LPDDR5-6400 steady-state timing and refresh behavior.
3. **Five-Stage Closed-Loop Functional Equivalence (`make validate`)**: Executes `BitGSTop.execute_frame` across all five stages (Stage 1 GTU → Stage 2 PPU CoPU/PRU → Stage 3 QISU monotonic min-heap with DRAM spill → Stage 4 DBLU RF-CAM/RRM/RBG/RLB ↔ Stage 5 CBRU GCU/DPPA/CPC/Reuse Table) and checks zero FP32 bit mismatches against a monolithic full-FP32 3DGS reference renderer.
4. **28 nm Physical Synthesis & CACTI SRAM Reporting (`make rtl-emit-synthesis`, `tools/run_dc_synthesis.sh`, `make report-physical`)**: Combines Synopsys Design Compiler TSMC 28 nm (TT 0.8 V 25 °C, 1 GHz) logic synthesis results (`data/physical/dc_28nm_summary.json` or fresh `--dc-root`) with 28 nm CACTI synchronous 1R1W SRAM macros (`configs/hardware/bitgs_physical_28nm.json`), folding each SRAM buffer into its parent unit (`PPU`, `QISU`, `DBLU`, `CBRU`).
5. **138-View Evaluation & DRAMPower Accounting (`make evaluate`)**: Evaluates all 6 official scenes (Bicycle, Garden, Stump, Treehill, Flowers, DrJohnson; 3.41M–6.13M Gaussians; 138 official test views) using the Ramulator 2.0 LPDDR5-6400 profile and DRAMPower LPDDR5-6400 calibration (`data/physical/drampower/calibrate.cpp`, `calibration.json`), producing all evaluation CSVs under `results/evaluation/`.
6. **Optional CUDA Rendering Quality & AGX Orin Baseline Re-Execution (`make prepare-data`, `make quality`, `tools/run_orin_baseline.sh`)**: Downloads official 30,000-iteration checkpoints and 138 ground-truth views to re-render paired FP32 and BitGS PSNR/SSIM/LPIPS metrics on CUDA and re-measure AGX Orin latency and onboard power rails.

## 2. Prerequisites

See [`environment/README.md`](environment/README.md) for package installation instructions.

- **RTL & Co-Simulation Toolchain**: Java 17, sbt 1.12.4, firtool 1.162.0, Verilator 5.x, CMake 3.20+, C++20 compiler (`g++`), Python 3.10+. Run `make rtl-setup` to install the pinned `sbt` and `firtool` binaries.
- **Physical Synthesis (Optional for fresh synthesis)**: Synopsys Design Compiler (`dc_shell`) and a TSMC 28 nm TT 0.8 V 25 °C `.db` standard-cell library.
- **CUDA Quality & GPU Baseline (Optional)**: CUDA 13.2, PyTorch 2.14.0, gsplat 1.5.3, LPIPS 0.1.4 (and NVIDIA Jetson AGX Orin 64 GB in MAXN mode with locked 1.30 GHz clocks for GPU baseline re-measurement).

## 3. End-to-End Reproduction Workflow

Run the complete methodology workflow from the repository root:

```bash
make reproduce
```

This executes four stages in sequence:
1. `make rtl-cosim`: Chisel RTL compilation, parameter contract check, Ramulator 2.0 CMake build (`bitgs_lpddr5_cosim`, unit tests), 4-mode Verilator `BitGSTop` + Ramulator 2.0 LPDDR5-6400 co-simulation, 4-mode `CBRU` verification, `PartialProductReuseControl` verification, and 16-channel LPDDR5-6400 steady-state characterization (`results/bitgs_rtl/evaluation.json`, `results/bitgs_rtl/lpddr5_cosim.json`).
2. `make report-physical`: 28 nm / 1 GHz area, power, and timing breakdown (`results/bitgs_rtl/physical.{json,md}`).
3. `make evaluate`: Five-stage closed-loop functional verification (`results/bitgs_simulator/validation.json`), full 138-view evaluation (`results/bitgs_simulator/evaluation.json`), `Orin + BitGS Dataflow` evaluation (`results/orin_bitgs_dataflow/`), and all evaluation CSV datasets (`results/evaluation/*.csv`, `results/evaluation/evaluation_summary.md`).
4. `make verify`: Verifies inputs, portability, RTL bitwise equivalence, Ramulator 2.0 16-channel profile, functional validation, ablation monotonicity, 28 nm timing closure, and generated dataset schemas.

All generated outputs are written into the gitignored `results/` directory so the repository stays clean.

## 4. Physical Synthesis, CACTI SRAM, and DRAMPower

### 4.1 28 nm Logic Synthesis & CACTI SRAM Breakdown

```bash
make report-physical
```

Generates `results/bitgs_rtl/physical.{json,md}` combining the 28 nm Design Compiler gate-level synthesis metrics (10 blocks closing 1.0 GHz timing with zero violations; tightest critical path 0.9258 ns in DPPA; clock and local interconnect overhead inside parent units) with 28 nm CACTI synchronous 1R1W SRAM macros (43.25 KB total folded into owning units):

- **PPU** (`0.728 mm²`, `176.3 mW`): GTU (16-lane), CoPU (16-lane), PRU (16-lane), Ready Queues (3×32), Projection State Access Logic, Batch Packing Unit, Visibility Compaction Unit, GTU Group Buffers (4 KB), GTU Layer Buffers (8 KB), Projection State Buffer (16 KB)
- **QISU** (`0.023 mm²`, `4.2 mW`): Root Register File (3×96-bit), Interval Decision Unit, Monotonic Heap Controller, Tile Heap Buffer (3 KB), Ordered Gaussian FIFO (256 B)
- **DBLU** (`0.086 mm²`, `37.2 mW`): RF-CAM (32-entry, 128 B), RRM (32-entry), RBG (32-entry), Refinement Layer Buffer (2 KB)
- **CBRU** (`2.206 mm²`, `969.1 mW`): GCU (6-lane), DPPA Array (×46), CPC Compaction Network, Tile Pixel State Buffer (8 KB), Partial-Product Reuse Table (2 KB)
- **Total**: `3.043 mm²`, `1186.8 mW` at 28 nm, 1 GHz, 0 timing violations.

To re-run Synopsys Design Compiler synthesis from freshly emitted SystemVerilog:

```bash
make rtl-emit-synthesis
BITGS_DC_LIBRARY=/path/to/tsmc28_tt_0p8v_25c.db \
  ./tools/run_dc_synthesis.sh <block-name> <sv-dir> <TopModule>
python3 tools/report_physical.py --dc-root .ae-build/dc
```

### 4.2 DRAMPower LPDDR5-6400 Energy Calibration

Off-chip LPDDR5-6400 energy (background, read/activation, and refresh) is modeled via DRAMPower (`data/physical/drampower/calibrate.cpp`, `lpddr5_6400.json`, `calibration.json`) driven by Ramulator 2.0 burst counts and frame timing intervals under identical 16-channel 256-bit LPDDR5-6400 memory interfaces across BitGS, DeGS-64, and DeGS-64 + SizeGS.

## 5. Optional GPU Baseline & Rendering Quality Re-Evaluation

To download the official 30,000-iteration 3DGS checkpoints and 138 official test views (~7 GB) and re-render paired FP32 and BitGS quality metrics on CUDA:

```bash
./tools/setup_env.sh
source .venv/bin/activate
make prepare-data
make verify-data
make quality
```

Outputs are written to `results/quality/quality.json` and automatically picked up by subsequent `make evaluate` runs. To re-measure the native FP32 NVIDIA Jetson AGX Orin baseline (MAXN mode, locked 1.30 GHz GPU and memory clocks, CUDA Event timing under 5% CV):

```bash
./tools/run_orin_baseline.sh
```

## 6. Timing Scope & Baseline Alignment

- **Workloads**: Bicycle, Garden, Stump, Treehill, Flowers, and DrJohnson (3.41M–6.13M Gaussians, 138 official test views, native resolutions, degree-3 SH, $1/255$ alpha threshold, $10^{-4}$ transmittance threshold, forward blending).
- **End-to-End Frame Boundary**: Attribute loading, online expansion, projection, sorting, dynamic refinement, and pixel writeback; one-time scene-load GTU conversion is excluded from steady-state static frame latency and explicitly charged per frame for deformed groups in dynamic 4DGS scalability evaluation. Per-scene performance reports the median frame interval across official test views.
- **Baselines**: Reference measurements for `AGX Orin` (gsplat 1.5.3, PyTorch 2.14.0, CUDA 13.2, onboard power rails), `SizeGS`, and `DeGS-64` (matched 28 nm, 1 GHz, 256-bit LPDDR5-6400, 64-way compute, 2.720 mm²) are stored under `data/baselines/`.
