# BitGS Artifact Evaluation Guide

## 1. Overview & Methodology Mapping

This guide describes how to reproduce **BitGS** in strict alignment with the paper's Methodology (Section 5.1):

- **Primary Hardware & Physical Flow**:
  1. **Parameterized Chisel RTL & Contract Check (`make rtl-cosim`)**: Compiles the synthesizable Chisel 7.17 RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, and synchronous 1R1W `SyncSram` macro boundaries) and checks 1:1 parameter alignment (`tools/check_rtl_contract.py`) against `configs/hardware/bitgs_asic.json`.
  2. **Verilator + Ramulator 2.0 LPDDR5-6400 Co-Simulation (`make rtl-cosim`)**: Links Verilated `BitGSTop` directly against **Ramulator 2.0** (`third_party/ramulator2`, `configs/ramulator/bitgs_lpddr5.yaml`) at 1 GHz, modeling 256-bit (16-channel) LPDDR5-6400 queues, FRFCFS bank scheduling, open-row buffer conflicts, and AllBank refresh across all four ablation modes (`asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, `asic_bitgs`), while verifying bitwise RTL-to-functional FP32 RGB equivalence. Also runs `VCrossChannelBitRenderingUnit`, `VPartialProductReuseControl`, Ramulator 2.0 CTests, and `bitgs_lpddr5_cosim`.
  3. **28 nm Synopsys DC Synthesis, CACTI 1R1W SRAM & DRAMPower (`make rtl-emit-synthesis`, `tools/run_dc_synthesis.sh`, `make report-physical`)**: Synthesizes all blocks in TSMC 28 nm (TT 0.8 V 25 °C) at 1 GHz with zero timing violations (0.9258 ns DPPA worst path; clock + local interconnect overhead inside parent units), combines CACTI 28 nm synchronous 1R1W SRAM macros (`configs/hardware/bitgs_physical_28nm.json`, 43.25 KB total folded into owning units), and computes off-chip LPDDR5-6400 energy with DRAMPower (`data/physical/drampower/`).
  4. **Official Workloads & GPU/Quality Re-Execution (`make prepare-data`, `make quality`, `tools/run_orin_baseline.sh`)**: Evaluates Bicycle, Garden, Stump, Treehill, Flowers, and DrJohnson (3.41M–6.13M Gaussians, 138 official test views, 30,000-iteration models, degree-3 SH, native resolutions, $1/255$ alpha and $10^{-4}$ transmittance thresholds).
- **Auxiliary Companion Layer (`src/sim/`)**:
  - **Five-Stage Functional Reference (`make validate`)**: Pure-Python executable reference (`BitGSTop.execute_frame`) verifying Stage 1 IEEE-754 B1-Compact 0-ULP bijection across normals/subnormals/`±0.0`/1-ULP neighbors, QISU DRAM-spill ordering, fixed-frontend Stage 4/5 dynamic early-stopping equivalence (21,001 updates including signed degree-3 SH, 1,000 `alpha ≈ 1/255` boundary cases, and `w = Tα` exponent crossings with 0 accept/RGB/transmittance mismatches and 0 ULP error), Chisel-matched 2-bit confidence hysteresis RF-CAM verified on both 20,000 synthetic pre-fetch Eq. (2) updates (`80.5%` exact, `87.4%` one-shot) and **193,588 real front-to-back execution-order requests** from 12 tiles of DBLU-bound `Bicycle` view 0 (`data/traces/bicycle_v0_real_tile_requests.csv.gz`: `89.30%` exact Δk, `93.39%` one-shot, `+3.64%` two-pass physical 64 B bursts, `+4.31%` non-blocking 64-outstanding LPDDR5-6400 cycles, retaining `>97%` of the `2.40×` steady-state speedup over DeGS-64), RF-CAM vs. iso-budget direct-indexed LUT comparison, tile-level CBRU GCU/reuse/SRAM cycle accounting, and 138-view ablation monotonicity.
  - **Fast 138-View Evaluation & Sweep Suite (`make evaluate`)**: Companion pure-Python evaluator aligned to the matched 256-bit LPDDR5-6400 (204.8 GB/s, 120-cycle latency verified by Ramulator 2.0 co-simulation) interface shared with `DeGS-64`, combining Stage 1 B1-Compact per-scene bit budgets (`12.1–12.3b` initial, `+4.0b/layer`), 32-context rotating-priority CPC slot packing (`94.9%–99.0%` utilization), 28 nm physical summary, DRAMPower calibration, and per-view workload/baseline traces to reproduce the paper's headline results (`6.80×` vs. AGX Orin, `2.40×` vs. DeGS-64, `2.11×` vs. DeGS-64 + SizeGS, `221.2 FPS` on Bicycle) under `results/evaluation/`. Set `BITGS_DRAM_TIMING=ramulator_eff` to optionally run a single-stream Ramulator effective-bandwidth sensitivity check.

---

## 2. Prerequisites

See [`environment/README.md`](environment/README.md) for package installation commands.

- **Primary RTL & Co-Simulation Toolchain**: Java 17, sbt 1.12.4, firtool 1.162.0, Verilator 5.x, CMake 3.20+, C++20 compiler (`g++`), Python 3.10+. Run `make rtl-setup` to install the pinned `sbt` and `firtool` binaries.
- **28 nm Logic Synthesis (Optional for fresh re-synthesis)**: Synopsys Design Compiler (`dc_shell`) and a TSMC 28 nm TT 0.8 V 25 °C `.db` standard-cell library.
- **CUDA Quality & AGX Orin Baseline (Optional)**: CUDA 13.2, PyTorch 2.14.0, gsplat 1.5.3, LPIPS 0.1.4 (NVIDIA Jetson AGX Orin 64 GB in MAXN mode with locked 1.30 GHz GPU and memory clocks for GPU baseline re-measurement).

---

## 3. Primary Reproduction Workflow

### 3.1 Chisel RTL & Verilator + Ramulator 2.0 Co-Simulation

```bash
make rtl-cosim
```

This executes:
1. Chisel compilation and 40-field hardware parameter contract check (`tools/check_rtl_contract.py`);
2. CMake build of `libbitgs_dram_backend.a`, `libramulator.so`, `bitgs_lpddr5_cosim`, and Ramulator 2.0 CTests;
3. 4-mode Verilator `VBitGSTop` coupled to **Ramulator 2.0 LPDDR5-6400** (`configs/ramulator/bitgs_lpddr5.yaml`, 1 GHz) verifying bitwise-identical FP32 RGB image outputs across `asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, and `asic_bitgs`;
4. 4-mode Verilator `VCrossChannelBitRenderingUnit` and `VPartialProductReuseControl` verification;
5. 16-channel LPDDR5-6400 steady-state characterization (`bitgs_lpddr5_cosim`) exporting effective sustained bandwidth, row-buffer hit/miss/conflict counts, and AllBank refresh counts to `results/bitgs_rtl/lpddr5_cosim.json` and `results/bitgs_rtl/ramulator_stats/`.

### 3.2 28 nm Physical Area, Power & Timing Closure (Synopsys DC + CACTI)

```bash
make report-physical
```

Generates `results/bitgs_rtl/physical.{json,md}` combining the TSMC 28 nm (TT 0.8 V 25 °C, 1 GHz) Design Compiler post-synthesis summary (`data/physical/dc_28nm_summary.json`, 10 blocks closing timing with 0 violations, tightest path 0.9258 ns in DPPA) with CACTI 28 nm synchronous 1R1W SRAM macros (`configs/hardware/bitgs_physical_28nm.json`, 43.25 KB total, 15.5% area, 2.0% power) folded into their parent units:

- **PPU** (`0.728 mm²`, `176.3 mW`): GTU (16-lane), CoPU (16-lane), PRU (16-lane), Ready Queues (3×32), Projection State Access Logic, Batch Packing Unit, Visibility Compaction Unit, GTU Group Buffers (4 KB), GTU Layer Buffers (8 KB), Projection State Buffer (16 KB)
- **QISU** (`0.023 mm²`, `4.2 mW`): Root Register File (3×96-bit), Interval Decision Unit, Monotonic Heap Controller, Tile Heap Buffer (3 KB), Ordered Gaussian FIFO (256 B)
- **DBLU** (`0.086 mm²`, `37.2 mW`): RF-CAM (32-entry, 128 B), RRM (32-entry), RBG (32-entry), Refinement Layer Buffer (2 KB)
- **CBRU** (`2.206 mm²`, `969.1 mW`): GCU (6-lane), DPPA Array (×46), CPC Compaction Network, Tile Pixel State Buffer (8 KB), Partial-Product Reuse Table (2 KB)
- **Total**: `3.043 mm²`, `1186.8 mW` at 28 nm, 1 GHz, 0 timing violations.

To re-synthesize from freshly emitted SystemVerilog with Synopsys Design Compiler:

```bash
make rtl-emit-synthesis
BITGS_DC_LIBRARY=/path/to/tsmc28_tt_0p8v_25c.db \
  ./tools/run_dc_synthesis.sh <block-name> <sv-dir> <TopModule>
python3 tools/report_physical.py --dc-root .ae-build/dc
```

### 3.3 DRAMPower LPDDR5-6400 Energy Model

Off-chip LPDDR5-6400 background, read/activation, and refresh energy is modeled with DRAMPower (`data/physical/drampower/calibrate.cpp`, `lpddr5_6400.json`, `calibration.json`) driven by Ramulator 2.0 burst traffic and frame timing intervals under identical 256-bit LPDDR5-6400 interfaces across BitGS, DeGS-64, and DeGS-64 + SizeGS.

### 3.4 Optional GPU Baseline & Full-Scene CUDA Quality Re-Evaluation

To download official 30,000-iteration checkpoints and 138 ground-truth views (~7 GB) and re-render paired FP32 and BitGS PSNR/SSIM/LPIPS metrics on CUDA:

```bash
./tools/setup_env.sh
source .venv/bin/activate
make prepare-data
make verify-data
make quality
```

This applies vectorized GPU Stage 1 B1-Compact encoding across all 59 native `.ply` FP32 parameters (0-ULP bijection) together with Stage 2 incremental FP32 projection (`mu_c <- mu_c + R_c * delta_mu`) across all 138 official views (`Ref PSNR 80.49–93.70 dB`, `8b Diff 0.017%–0.066%`, `|ΔPSNR| <= 0.0005 dB`), writing per-view and per-scene metrics to `results/quality/quality.json`. To re-measure the NVIDIA Jetson AGX Orin native FP32 baseline (MAXN mode, locked 1.30 GHz clocks, CUDA Event timing under 5% CV):

```bash
./tools/run_orin_baseline.sh
```

---

## 4. Companion Functional Reference & Fast Evaluation Suite (Auxiliary)

To run the complete end-to-end flow (primary RTL + Ramulator 2.0 co-simulation, 28 nm physical report, auxiliary five-stage functional reference + 138-view evaluation suite, and artifact verification):

```bash
make reproduce
```

Or run the auxiliary pure-Python steps standalone (Python 3.10+ stdlib only):

```bash
make validate   # Five-stage closed-loop functional reference verification (BitGSTop.execute_frame)
make evaluate   # 138-view evaluation & sweep CSV generation (uses results/bitgs_rtl/lpddr5_cosim.json)
make verify     # Input, portability, RTL/functional invariant, timing closure & schema verification
```

All generated outputs are placed in the gitignored `results/` directory (`results/bitgs_rtl/`, `results/bitgs_simulator/`, `results/orin_bitgs_dataflow/`, and `results/evaluation/`).

---

## 5. Timing Scope & Baseline Alignment

- **Workloads**: Bicycle, Garden, Stump, Treehill, Flowers, and DrJohnson (3.41M–6.13M Gaussians, 138 official test views, official 30,000-iteration checkpoints, degree-3 SH, native resolutions, $1/255$ alpha and $10^{-4}$ transmittance thresholds, forward blending).
- **End-to-End Latency Boundary**: Covers attribute loading, online expansion, projection, sorting, dynamic refinement, and pixel writeback; one-time scene-load GTU conversion is excluded from steady-state static frame latency and explicitly charged per frame for deformed groups in dynamic 4DGS scalability evaluation. Per-scene metrics report median latency across official test views.
- **Baselines**: Reference measurements and calibrated parameters for `AGX Orin` (gsplat 1.5.3, PyTorch 2.14.0, CUDA 13.2, onboard power rails), `SizeGS`, and `DeGS-64` (matched 28 nm, 1 GHz, 256-bit LPDDR5-6400, 0.5 TOPS 64-way compute, 2.720 mm²) live under `data/baselines/` and `configs/platforms/`.
