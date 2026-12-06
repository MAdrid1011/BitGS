# BitGS Artifact Evaluation Guide

## 1. Overview

This repository provides a self-contained implementation and evaluation suite for **BitGS**, covering:

1. **Unified Five-Stage Closed-Loop Verification (`make validate`)**: Pure-Python execution of `BitGSTop.execute_frame` tying all five stages into a single closed loop with bit-exact FP32 verification against a monolithic full-FP32 3DGS reference renderer — Stage 1 `GTU` (Morton 3D grouping, linear/log-scale/logit/quaternion-tangent transforms, 16-basis degree-3 SH, planar DRAM layout), Stage 2 `PPU` (CoPU 28-cycle / PRU 8, 11, 14-cycle incremental $\boldsymbol\mu_c$ & $\boldsymbol\Sigma_2$ updates, 3×32-entry reserve-16 Ready Queues, elastic CoPU↔PRU scheduling, bank-conflict-free Batch Packing Unit, Visibility Compaction Unit), Stage 3 `QISU` (monotonic depth-interval min-heap over $[z \pm \|\mathbf r\|_1 R]$ with live `PPU.PRU` callbacks, 256-entry dual-bank Tile Heap Buffer + DRAM spill, 3×96-bit Root Register File, Interval Decision Unit, 32-entry Ordered Gaussian FIFO), Stage 4 `DBLU` (32-entry 128 B thermometer-coded RF-CAM with XOR+popcount matching and CLOCK replacement, 32-entry RRM, 32-entry RBG, 2 KB RLB routing geometry→PRU and appearance→GCU), and Stage 5 `CBRU` (ping-pong `TilePixelStateBuffer` + `busy_bitmap`, 6-lane SIMD-4 GCU with 18-DPPA reconfiguration, 46 resident DPPAs with 48-bit Carry-Save incremental continuation and 11-entry remaining-diagonal bound LUT, 32-context CPC compaction network, and 2 KB Partial-Product Reuse Table with automatic fallback).
2. **Full 138-View Architecture Simulator & Evaluation Suite (`make reproduce`)**: Reproduces all six-scene static 3DGS, ablation, DBL/CBR mechanism breakdown, worst-case view analysis, three-scene sensitivity sweeps (Bicycle, Treehill, DrJohnson), dynamic 4DGS scalability, 4K resolution scaling, system energy/area efficiency, and 28 nm physical area/power results using only Python 3.10+ standard library.
3. **28 nm Physical Area and Power Breakdown (`make report-physical`)**: Combines the 28 nm Synopsys Design Compiler gate-level synthesis summary (`data/physical/dc_28nm_summary.json`, 10 blocks all closing 1.0 GHz timing with zero violations) and CACTI 28 nm synchronous 1R1W SRAM macros (`configs/hardware/bitgs_physical_28nm.json`), folding each SRAM buffer into its owning hardware unit.
4. **Synthesizable Chisel RTL, Verilator & Ramulator 2.0 Verification (`make rtl-check`)**: Compiles the parameterized Chisel RTL, checks parameter alignment against `configs/hardware/bitgs_asic.json`, executes 4-mode `BitGSTop` bit-exact RGB image verification, 4-mode `CBRU` steady-state throughput verification, `PartialProductReuseControl` verification, and Ramulator 2.0 LPDDR5-6400 CTests.
5. **Optional CUDA Full-Scene Rendering Quality Re-Evaluation (`make prepare-data && make quality`)**: Downloads official 30K 3DGS checkpoints and 138 ground-truth views (~7 GB) to re-render paired FP32 and BitGS PSNR/SSIM/LPIPS metrics.

## 2. Default Evaluation Workflow (Pure Python 3.10+)

### Prerequisites

- Python 3.10 or newer (standard library only; no GPU, CUDA, PyTorch, or network access required).

### Execution

```bash
make reproduce
```

Typical runtime is ~60–90 seconds on a multi-core CPU. A consolidated summary is written to `results/evaluation/evaluation_summary.md`, and all CSV tables are written under `results/evaluation/`.

For a fast (<2 s) functional and single-view sanity check:

```bash
make smoke
```

### Summary of Reproduced Results

- **Five-Stage Functional Verification (`results/bitgs_simulator/validation.json`)**: Zero tile-bound mismatches in Stage 2 PPU, exact front-to-back depth order match with DRAM spill in Stage 3 QISU, merged feature-reused refinement bursts in Stage 4 DBLU, and zero IEEE-754 FP32 bit mismatches across Stage 5 CBRU tile blending with both reuse-table hits and automatic fallback exercised.
- **End-to-End Performance & Tail Latency (`end_to_end_performance_*.csv`)**: BitGS achieves **7.009×** geomean speedup over AGX Orin (5.204×–7.701×), **2.474×** over DeGS-64 (1.985×–2.841×), and **2.175×** over DeGS-64 + SizeGS (1.747×–2.526×). `Orin + BitGS Dataflow` achieves **1.300×** over AGX Orin. Steady-state P95 frame intervals range from **2.872 ms to 5.069 ms**.
- **Pipeline Stage & Control Breakdown (`pipeline_stage_breakdown.csv`, `control_overhead_breakdown.csv`)**: BitGS reduces total normalized S1–S5 service to **0.413–0.500** relative to `Orin + BitGS Dataflow`.
- **System Energy & Area Efficiency (`energy_and_area_efficiency_*.csv`, `cross_platform_comparison_bicycle.csv`)**: Total system energy (28 nm core + DRAMPower LPDDR5-6400) is **20.975–36.323 mJ/frame**, providing **1.94×–2.81×** energy efficiency and **1.77×–2.54×** area efficiency over DeGS-64. On Bicycle (1237×822), BitGS reaches **222.598 FPS** at **7.426 W** (**29.974 FPS/W**, **73.146 FPS/mm²**).
- **Iso-Hardware Ablation (`ablation_study_*.csv`)**: Full BitGS delivers **3.057×** steady-state (**3.332×** single-frame) speedup over Base-ASIC and reduces normalized DRAM reads from `0.350` (`+DBL`) to `0.319` (`BitGS`) via coordinated early-stop read cancellation.
- **DBL & CBR Mechanism Analysis (`dbl_*.csv`, `cbr_*.csv`)**:
  - **DBL**: RF-CAM hit rate **99.76%–99.91%**, Δk prediction accuracy **99.27%–99.74%**, RRM pixel-request merge rate **92.61%–97.50%**, RBG burst utilization **98.77%–99.37%**, Stage 4 speedup **9.84×–11.90×** vs. Reactive; worst view `drjohnson` view 29 (`1.521×` +DBL, `3.193×` BitGS).
  - **CBR**: Reduces effective 4×4 partial-product blocks to **3.95–9.19/channel** (**74.47%–89.02%** reduction) with **5.45×–9.13×** Stage 5 speedup vs. FP32; worst marginal view `garden` view 22 (`1.528×`), with Spearman rank correlations ρ = **−0.929** (post-reuse blocks), **−0.914** (reuse retention), and **−0.182** (RGB diagonal spread).
- **Three-Scene Sensitivity Studies (`sensitivity_*.csv`)**: Sweeps across **Bicycle, Treehill, and DrJohnson** confirm the structural knee at **32-entry RF-CAM**, **32-entry DBLU window**, and **Morton group size G=16 with 4-bit refinement layers**.
- **Scalability (`scalability_4dgs_*.csv`, `scalability_resolution_*.csv`)**:
  - **Dynamic 4DGS**: **8.17×** geomean over AGX Orin (6.78×–11.47×), **3.33×** over QI-4DGS, and **2.38×** over GSPIM.
  - **4K Resolution Scaling**: Sustains **146.15–244.50 FPS** at 4K (**3.78×–6.62×** vs. DeGS-64, **8.34×–25.01×** vs. AGX Orin).

## 3. Physical Area and Power (28 nm / 1 GHz)

```bash
make report-physical
```

Generates `results/bitgs_rtl/physical.{json,md}` with on-chip 1R1W SRAM buffers (43.25 KB total: 15.5% area, 2.0% power) folded into their owning hardware units:

- **PPU**: `0.728 mm² (23.9%)`, `176.3 mW (14.9%)` — GTU, CoPU, PRU, Ready Queues (3×32), Projection State Access Logic, Batch Packing Unit, Visibility Compaction Unit, GTU Group Buffers (4 KB), GTU Layer Buffers (8 KB), Projection State Buffer (16 KB)
- **QISU**: `0.023 mm² (0.8%)`, `4.2 mW (0.4%)` — Root Register File (3×96-bit), Interval Decision Unit, Monotonic Heap Controller, Tile Heap Buffer (3 KB), Ordered Gaussian FIFO (256 B)
- **DBLU**: `0.086 mm² (2.8%)`, `37.2 mW (3.1%)` — RF-CAM (32-entry, 128 B), RRM (32-entry), RBG (32-entry), Refinement Layer Buffer (2 KB)
- **CBRU**: `2.206 mm² (72.5%)`, `969.1 mW (81.7%)` — GCU (6-lane), DPPA Array (×46), CPC Compaction Network, Tile Pixel State Buffer (8 KB), Partial-Product Reuse Table (2 KB)
- **Total**: **`3.043 mm² (100.0%)`**, **`1186.8 mW (100.0%)`**, 0 timing violations across all 10 synthesized blocks (tightest critical path: 0.9258 ns in DPPA).

Users with Synopsys Design Compiler and a 28 nm standard-cell library can emit production SystemVerilog (`make rtl-emit-synthesis`), run `tools/run_dc_synthesis.sh`, and pass `--dc-root <dir>` to `tools/report_physical.py`.

## 4. Chisel RTL, Verilator & Ramulator 2.0 Verification

Requires Java 17, sbt 1.12.4, firtool 1.162.0, Verilator 5.x, and CMake (see `environment/README.md` or run `make rtl-setup`).

```bash
make rtl-check
```

This executes:
1. Chisel compilation and hardware parameter check against `configs/hardware/bitgs_asic.json`;
2. 4-mode `BitGSTop` system-level Verilator simulation verifying bit-exact identical RGB PPM images across `asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, and `asic_bitgs`;
3. 4-mode `CBRU` steady-state throughput simulation verifying RTL cycle speedup (**2.928×**, 811 → 277 cycles) and partial-product block reduction (**97.2%**, 13,824 → 384 blocks);
4. `PartialProductReuseControl` Verilator unit verification;
5. Ramulator 2.0 LPDDR5-6400 CTest verification.

Results are written to `results/bitgs_rtl/evaluation.json`.

## 5. Optional Rendering Quality Re-Evaluation (CUDA)

Pre-evaluated paired FP32 vs. BitGS quality metrics across all 138 official test views are stored in `results/bitgs_simulator/quality.json` (mean fidelity PSNR `94.786 dB`, worst view `77.133 dB`). To re-render all 138 views from raw 30K checkpoints on a CUDA GPU:

```bash
./tools/setup_env.sh
source .venv/bin/activate
make prepare-data
make verify-data
make quality
```

## 6. Timing Scope and Methodology Notes

- **Stage 1 Attribute Transform**: Executed once at scene load for static 3DGS (amortized in the pipeline stage breakdown and excluded from steady-state static frame intervals), and executed per frame for deformed Gaussian groups in dynamic 4DGS scalability evaluation.
- **Cycle Simulator vs. Verilator RTL**: Whole-scene 138-view evaluations run on the production-parameter architecture simulator (`PPU`, `QISU`, `DBLU`, `CBRU`) whose parameters match the Chisel RTL configuration; Verilator validates end-to-end bit-exact functional equivalence on `BitGSTop`, steady-state bit-rendering speedup on `CBRU`, and `PartialProductReuseControl` timing behavior.
- **Reference Baselines**: `AGX Orin`, `DeGS-64`, and `SizeGS` per-view and per-scene baseline measurements are stored under `data/baselines/`.
