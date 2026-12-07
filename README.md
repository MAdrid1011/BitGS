# BitGS

**BitGS** is a dynamic progressive bit-level dataflow accelerator for 3D Gaussian Splatting (3DGS). Centered on a bounded 4-bit progressive bit-plane execution contract, BitGS eliminates off-chip attribute memory bandwidth redundancy and partial-product arithmetic waste through **Dynamic Bit-Level Loading (DBL)** and **Cross-Channel Bit-Level Rendering (CBR)** while preserving FP32-level rendering fidelity.

This repository provides the **parameterized Chisel RTL** (`src/rtl/`), **Verilator + Ramulator 2.0 LPDDR5-6400 co-simulation infrastructure**, **Synopsys Design Compiler 28 nm synthesis scripts**, **CACTI 28 nm 1R1W SRAM definitions**, **DRAMPower LPDDR5-6400 energy calibration**, and **GPU/ASIC baseline runners**, together with a **companion pure-Python functional reference and fast evaluation suite** (`src/sim/`) as an auxiliary verification and analysis layer.

---

## Architecture & Five-Stage Progressive Dataflow

BitGS executes 3DGS inference across a five-stage closed-loop progressive bit-level dataflow mapped onto four hardware units (**PPU**, **QISU**, **DBLU**, and **CBRU**) clocked at **1 GHz** over a **256-bit LPDDR5-6400** external memory interface (204.8 GB/s peak bandwidth, 16 channels) under a matched **0.5 TOPS / 64-way compute scale** (equating 36 $4\times4$ partial products to one 24-bit mantissa multiply). All on-chip SRAM buffers (43.25 KB total) use explicit synchronous 1R1W SRAM macro replacement boundaries (`SyncSram.scala`):

| Pipeline Stage | Hardware Unit | Dataflow & Microarchitecture Mechanisms | Chisel RTL |
| :--- | :--- | :--- | :--- |
| **Stage 1: Contribution-First Gaussian Expansion & Conversion** | **PPU / GTU** (16-lane) | 3D Morton Z-order 16-Gaussian grouping across all 59 native FP32 parameters (linear positions, log-scales, raw quaternions, logit opacities, degree-3 SH) without nonlinear round-trips; integer exponent extrema tree ($E_g = \max E_i$, $\Delta E_i = E_g - E_i$, 2-bit mode selecting $b_{\mathrm{exp}} \in \{0, 2, 4, 8\}$ without FP arithmetic); 8-bit base plane (sign + top 7 fraction bits) + four 4-bit unsigned mantissa planes in planar DRAM layout `(stream, layer, morton_group)` yielding exact zero-arithmetic IEEE-754 intervals $[a_{i,L}^{(k)}, a_{i,U}^{(k)}]$; ping-pong 4 KB Group Buffers & 8 KB Layer Buffers with geometry-first bypass to CoPU | `src/rtl/src/main/scala/bitgs/rtl/ppu/GroupTransformUnit.scala` |
| **Stage 2: Tile-Aware Progressive Projection** | **PPU / CoPU + PRU** (16-lane each) | Tile-boundary interval screening; fixed-latency CoPU coarse microprograms and PRU incremental updates ($\boldsymbol\mu_c \leftarrow \boldsymbol\mu_c + \mathbf R_c\Delta\boldsymbol\mu$, $\boldsymbol\Sigma_2 \leftarrow \boldsymbol\Sigma_2 + \mathbf J\mathbf R_c\Delta\boldsymbol\Sigma_3\mathbf R_c^\mathsf{T}\mathbf J^\mathsf{T}$) using bit-insertion units; three 32-entry Ready Queues (16 active + 16 reserved) for Position, Shape, and Combined tasks; workload-based elastic CoPU↔PRU scheduling; bank-conflict-free Batch Packing Unit over 16-bank 16 KB Projection State Buffer; Visibility Compaction Unit (16-bit group completion mask; skips unused geometric layers in DRAM; issues initial $\alpha$/SH base reads) | `src/rtl/src/main/scala/bitgs/rtl/ppu/` |
| **Stage 3: Quantized Depth-Interval Sorting** | **QISU** | Monotonic depth-interval min-heap keyed by $z_L$ over $[z \pm \|\mathbf r\|_1 R]$ with linear bottom-up build, local root-vs-child overlap checks ($u_1 < l_2$ streaming emit), live PRU position-refinement callbacks, interval intersection, and $O(\log N)$ downward sifting (breaking ties by input index); 256-entry dual-bank 3 KB Tile Heap Buffer (255 nodes covering top 8 levels + 1 replacement slot, DRAM spill for deeper nodes); 3×96-bit Root Register File; single-cycle Interval Decision Unit; 32-entry 256 B Ordered Gaussian FIFO | `src/rtl/src/main/scala/bitgs/rtl/qisu/` |
| **Stage 4: Rounding-Feature Dynamic Loading (DBL)** | **DBLU** | 32-entry 128 B thermometer-coded Rounding-Feature CAM (**RF-CAM**, clipped $J \in [0, 4(4-k)]$ encoded as 16-bit thermometer code, parallel XOR + popcount Hamming nearest-neighbor lookup, CLOCK replacement, $\Delta k_{\mathrm{used}}$ feedback); hierarchical coalescing via 32-entry **RRM** (aligned to the 32-entry Ordered Gaussian FIFO window, merging per-pixel requests per Gaussian) and 32-entry **RBG** (64 B aligned LPDDR5-6400 bursts over planar layout); 2 KB Refinement Layer Buffer (**RLB**) routing geometry→PRU and appearance→GCU | `src/rtl/src/main/scala/bitgs/rtl/dblu/` |
| **Stage 5: Cross-Channel Bit-Level Rendering (CBR)** | **CBRU** | 8 KB dual 8-bank ping-pong `TilePixelStateBuffer` (512 pixel states across two concurrent 16×16 tiles, 512-bit busy bitmap); 6-lane SIMD-4 **GCU** (16-term degree-3 SH evaluation once per tile entry, exponent insertion units, visibility $w=T\alpha$, $T_{\mathrm{new}}=T(1-\alpha)$, rounding feature $I$); 46 resident **DPPA**s (32 in-flight contexts, 6×3 = 18 4×4 multipliers, 48-bit Carry-Save accumulators + sticky bit, 11-entry remaining-diagonal bound LUT, $[L,U]$ interval rounding, independent RGB early stop, backward DBLU read cancellation, incremental continuation across refinement returns); **CPC** compaction network (3/2/1-channel ready bitmaps, rotating-priority tree, prefix-sum compaction, dynamic folding of idle GCU slices into 18 equivalent DPPAs within the 64-way budget); 2 KB **Partial-Product Reuse Table** | `src/rtl/src/main/scala/bitgs/rtl/cbru/` |

---

## Primary Implementation & Evaluation Methodology

### 1. Chisel RTL & Verilator + Ramulator 2.0 Co-Simulation (`make rtl-cosim`)
- **Chisel RTL**: Parameterized Chisel 7.17 RTL (`src/rtl/src/main/scala/bitgs/rtl/`) covering `BitGSTop`, `PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, and `SyncSram`, with automated 1:1 parameter contract checking (`tools/check_rtl_contract.py`) against `configs/hardware/bitgs_asic.json`.
- **Verilator + Ramulator 2.0 Co-Simulation**: Links Verilated `BitGSTop` directly against **Ramulator 2.0** (`third_party/ramulator2`, `configs/ramulator/bitgs_lpddr5.yaml`) at **1 GHz**, explicitly modeling 256-bit (16-channel) LPDDR5-6400 request queues, FRFCFS bank scheduling, open-row buffer hits/misses/conflicts, and AllBank refresh across all four ablation modes (`asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, `asic_bitgs`), while verifying bitwise RTL-to-functional FP32 RGB equivalence.
- Also runs 4-mode Verilator `CrossChannelBitRenderingUnit`, `PartialProductReuseControl`, Ramulator 2.0 CTests, and the 16-channel LPDDR5-6400 stream co-simulator (`bitgs_lpddr5_cosim`).

### 2. 28 nm Physical Synthesis, CACTI SRAM & DRAMPower (`make rtl-emit-synthesis`, `make report-physical`)
- **Logic Synthesis (Synopsys Design Compiler)**: Emits production SystemVerilog blocks (`make rtl-emit-synthesis`) and synthesizes all blocks with `src/rtl/dc/synthesize.tcl` (`tools/run_dc_synthesis.sh`) using a TSMC 28 nm standard-cell library at TT 0.8 V 25 °C targeting 1 GHz (0 timing violations, 0.9258 ns DPPA worst path; clock and local interconnect overhead inside parent units).
- **On-Chip SRAM (CACTI)**: 28 nm synchronous 1R1W SRAM area, dynamic energy, and leakage (`configs/hardware/bitgs_physical_28nm.json`, 43.25 KB total folded into owning units `PPU`, `QISU`, `DBLU`, `CBRU`).
- **Off-Chip Memory Energy (DRAMPower)**: LPDDR5-6400 background, read/activation, and refresh energy calibrated via DRAMPower (`data/physical/drampower/calibrate.cpp`, `lpddr5_6400.json`, `calibration.json`) driven by Ramulator 2.0 burst counts and frame intervals under identical memory interfaces across BitGS, DeGS-64, and DeGS-64 + SizeGS.

### 3. Workloads & Baselines (`make prepare-data`, `make quality`, `tools/run_orin_baseline.sh`)
- **Workloads**: Bicycle, Garden, Stump, Treehill, Flowers, and DrJohnson (3.41M–6.13M Gaussians, 138 official test views, official 30,000-iteration checkpoints, degree-3 SH, native resolutions, $1/255$ alpha and $10^{-4}$ transmittance thresholds, forward blending). End-to-end latency covers attribute loading, online expansion, projection, sorting, dynamic refinement, and pixel writeback (excluding one-time scene-load GTU conversion; per-scene median latency).
- **Baselines**: NVIDIA Jetson AGX Orin (64 GB LPDDR5, 16 Ampere SMs, 4 MB L2, 204.8 GB/s, MAXN mode, locked 1.30 GHz GPU & memory clocks, gsplat 1.5.3, PyTorch 2.14.0, CUDA 13.2, <5% CV, onboard power rails), `Orin + BitGS Dataflow`, `SizeGS`, and `DeGS-64` / `DeGS-64 + SizeGS` (matched 28 nm, 1 GHz, 256-bit LPDDR5-6400, 0.5 TOPS 64-way compute, 2.720 mm²).

---

## Companion Functional Reference & Fast Evaluation Suite (Auxiliary)

In addition to the Chisel RTL, Verilator + Ramulator 2.0 co-simulation, and 28 nm synthesis flow, `src/sim/` is included as a **lightweight pure-Python (stdlib-only) auxiliary companion layer**:

- **Five-Stage Closed-Loop Functional Reference (`make validate`)**: Executes `BitGSTop.execute_frame` (`src/sim/rtl/top.py`) end-to-end across Stages 1–5 against a monolithic FP32 reference renderer to verify zero FP32 bit mismatches, QISU DRAM-spill ordering, and ablation monotonicity.
- **Fast 138-View Evaluation & Sweep Driver (`make evaluate`)**: Evaluates all 138 official views under the matched 256-bit LPDDR5-6400 (204.8 GB/s, Ramulator 2.0 verified) interface shared with `DeGS-64`, combining Stage 1 B1-Compact bit budgets (`12.1–12.3b` initial, `+4.0b/layer`), 32-context CPC slot packing (`94.9%–99.0%` utilization), 28 nm DC + CACTI physical summary (`results/bitgs_rtl/physical.json`), DRAMPower calibration, and per-view workload/baseline data (`data/`) to regenerate all evaluation CSV datasets (`6.80×` vs. AGX Orin, `2.40×` vs. DeGS-64, `2.11×` vs. DeGS-64 + SizeGS) in ~1–2 minutes on CPU.

---

## Quick Start & Main Commands

```bash
# 1. Install pinned Chisel/firtool prerequisites if needed (see environment/README.md)
make rtl-setup

# 2. Run complete end-to-end reproduction:
#    Chisel RTL + Verilator/Ramulator 2.0 co-sim -> 28 nm physical report -> companion 138-view evaluation -> verification
make reproduce
```

| Command | Scope | Description |
| :--- | :--- | :--- |
| `make rtl-cosim` | **Primary (RTL + Co-Sim)** | Compile Chisel RTL, check parameter contract, run 4-mode `VBitGSTop` + Ramulator 2.0 LPDDR5-6400 co-simulation, `CBRU`, `PartialProductReuseControl`, Ramulator CTests, and 16-channel `bitgs_lpddr5_cosim` |
| `make rtl-emit-synthesis` | **Primary (Synthesis)** | Emit production SystemVerilog blocks for Synopsys Design Compiler 28 nm synthesis |
| `make report-physical` | **Primary (Physical)** | Assemble the 28 nm / 1 GHz unit-grouped area, power, and timing closure report (DC + CACTI 1R1W SRAM) |
| `make prepare-data` / `make quality` | **Primary (CUDA Quality)** | Optional: download official 30K checkpoints + 138 GT views and re-render paired FP32/BitGS PSNR, SSIM, and LPIPS |
| `make validate` | **Auxiliary (Functional Ref.)** | Run standalone pure-Python five-stage closed-loop verification (`BitGSTop.execute_frame`), Stage 1 B1-Compact 0-ULP bijection, fixed-frontend Stage 4/5 dynamic early-stop audit (21,001 updates, 0 mismatches), and RF-CAM vs. direct-LUT check |
| `make evaluate` | **Auxiliary (Fast Eval)** | Run functional validation and regenerate all 138-view evaluation CSVs under `results/evaluation/` using the Ramulator 2.0 LPDDR5-6400 profile and DRAMPower calibration |
| `make reproduce` | **End-to-End** | Run `rtl-cosim`, `report-physical`, `evaluate`, and `verify` in sequence |
| `make verify` | **Verification** | Check inputs, repository portability, RTL bitwise equivalence, Ramulator 2.0 16-ch profile, 28 nm timing closure, and output schemas |

All generated artifacts are written to `results/` (gitignored):
- `results/bitgs_rtl/{evaluation,lpddr5_cosim,physical}.json`, `physical.md`, and `ramulator_stats/*.yaml`
- `results/bitgs_simulator/{validation,evaluation}.json` (auxiliary companion outputs)
- `results/evaluation/*.csv` and `results/evaluation/evaluation_summary.md`

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/rtl/` | **Primary**: Parameterized Chisel 7.17 RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, `SyncSram`), coupled Verilator + Ramulator 2.0 co-simulation harnesses (`sim/`), and Synopsys DC 28 nm synthesis script (`dc/synthesize.tcl`) |
| `third_party/ramulator2/` | **Primary**: Pinned Ramulator 2.0 submodule modeling 256-bit LPDDR5-6400 queues, FRFCFS scheduling, open-row buffer conflicts, and AllBank refresh |
| `configs/` | Architecture specification (`bitgs.json`, `hardware/bitgs_asic.json`), 28 nm DC + CACTI SRAM definitions (`hardware/bitgs_physical_28nm.json`), DeGS-64 matched platform config (`platforms/degs_lpddr5_204p8.json`), rendering contract (`rendering.json`), and Ramulator 2.0 LPDDR5-6400 config (`ramulator/bitgs_lpddr5.yaml`) |
| `data/` | 28 nm DC synthesis summary & DRAMPower LPDDR5-6400 calibration (`physical/`), reference baselines (`baselines/{orin,degs,sizegs}/`), FP32 quality references (`quality/`), per-view workload traces (`traces/`), and 4DGS / 4K workload inputs (`scalability/`) |
| `baselines/` | NVIDIA Jetson AGX Orin native FP32 benchmark runner (`orin/`) and `Orin + BitGS Dataflow` runner (`orin_bitgs/`) |
| `tools/` | Verilator + Ramulator 2.0 co-sim collector (`evaluate_rtl.py`), RTL contract checker (`check_rtl_contract.py`), DC synthesis runner (`run_dc_synthesis.sh`, `parse_dc_reports.py`), physical area/power assembler (`report_physical.py`), dataset downloader (`prepare_datasets.py`), and artifact verifier (`verify_artifact.py`) |
| `src/sim/` | **Auxiliary**: Pure-Python five-stage functional reference (`functional.py`, `dynamic.py`, `rtl/`), equivalence checker (`validate.py`), companion 138-view evaluation suite (`evaluate.py`, `eval/`, `reproduce.py`), and CUDA quality evaluator (`quality.py`) |
| `evaluation/` | Ablation definitions (`ablations.json`), baseline table references (`targets.json`), and quality verification tolerances (`quality.json`) |

See [`ARTIFACT_EVALUATION.md`](ARTIFACT_EVALUATION.md) for detailed step-by-step reproduction instructions.
