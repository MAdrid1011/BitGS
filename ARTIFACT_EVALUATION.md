# BitGS Artifact Evaluation Guide

## 1. Scope and Design

This artifact is self-contained and resolves all inputs relative to the repository root without external checkouts or machine-specific paths. It provides:

1. **Zero-dependency Architecture Simulator & Paper Evaluation Suite (`make reproduce`)**: Reproduces all six-scene 3DGS, 4DGS, resolution-scaling, sensitivity, energy/area-efficiency, and ablation results (**Tables I–IV, Figs. 7–19**) in pure Python 3.10+.
2. **Synthesizable Chisel RTL, Verilator & Ramulator 2.0 Verification (`make rtl-check`)**: Compiles the parameterized Chisel RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`), verifies the hardware parameter contract, runs bit-exact 4-mode `BitGSTop` system simulation, verifies CBRU steady-state bit-rendering throughput speedup (~2.93×) and partial-product reuse control in Verilator, and validates the Ramulator 2.0 LPDDR5-6400 backend.
3. **28 nm Physical Area & Power Report (`make report-physical`)**: Combines the 28 nm Synopsys Design Compiler logic synthesis summary (`data/physical/dc_28nm_summary.json`, 10 blocks all closing 1.0 GHz timing with 0 violations) and CACTI SRAM macros (`configs/hardware/bitgs_physical_28nm.json`) to reproduce Table IV (`3.043 mm²`, `1186.8 mW`). Live DC synthesis scripts are preserved in `src/rtl/dc/synthesize.tcl` and `tools/run_dc_synthesis.sh`.
4. **Optional Full-Scene Quality Re-Rendering (`make prepare-data && make quality`)**: Downloads the six official 30K 3DGS checkpoints and 138 ground-truth images (~7 GB) and re-renders paired FP32 vs. full-layer BitGS PSNR/SSIM/LPIPS on CUDA.

## 2. Simulator Workflow (Default AE Path)

### Requirements
- Python 3.10 or newer (standard library only; no GPU, CUDA, PyTorch, or network required).

### Execution

```bash
make reproduce
```

Expected runtime: ~30–45 seconds on a multi-core CPU. All reproduced tables are written under `results/paper/`, with a consolidated human-readable summary in `results/paper/summary.md`.

### Expected Key Numbers
- **Fig. 7**: `BitGS` achieves **2.474×** geomean speedup over `DeGS-64` (1.985×–2.841×, every scene > 1.8×), **7.009×** over `AGX Orin` (5.204×–7.701×), **2.175×** over `DeGS-64 + SizeGS`, and `Orin + BitGS Dataflow` achieves **1.300×** over `AGX Orin`. P95 steady-state frame interval is **2.872–5.069 ms**.
- **Fig. 9 & Table III**: System energy **20.975–36.323 mJ/frame** (**1.94×–2.81×** energy efficiency and **1.77×–2.54×** area efficiency vs. `DeGS-64`). On Bicycle: **222.598 FPS**, **7.426 W**, **29.975 FPS/W**, **73.146 FPS/mm²**.
- **Table IV**: 28 nm / 1 GHz core die **3.043 mm²** and **1186.8 mW** (PPU 0.428 mm², QISU 0.007 mm², DBLU 0.052 mm², CBRU 2.087 mm², 43.25 KB CACTI SRAM 0.470 mm²).
- **Fig. 10**: Iso-hardware ASIC ablation achieves **3.057×** steady-state (**3.332×** single-frame) speedup and reduces normalized DRAM reads from `0.350` (`+DBL`) to `0.319` (`BitGS`) via coordinated early-stop cancellation.
- **Figs. 11–14**: RF-CAM hit rate **99.76%–99.91%**, Stage-4 speedup **9.84×–11.90×** vs. Reactive; worst DBL view `drjohnson` v29 (`1.521×` +DBL, `3.193×` BitGS). CBR reduces 4×4 partial-product blocks to **3.953–9.192/ch** (**74.5%–89.0%** reduction) with **5.45×–9.13×** Stage-5 speedup; worst CBR view `garden` v22 (`1.528×` marginal), Spearman ρ = **−0.929** (blocks), **−0.914** (reuse), **−0.182** (RGB spread).
- **Figs. 15–17**: Sensitivity sweeps for RF-CAM (8–128 entries), DBLU window (8–128 entries), and Morton `(G, b)` configurations on Bicycle and DrJohnson confirm `(32 entries, G=16, 4b)` as the knee point.
- **Fig. 18 (4DGS)**: **8.17×** geomean vs. Orin (6.78×–11.47×), **3.33×** vs. QI-4DGS, **2.38×** vs. GSPIM.
- **Fig. 19 (4K)**: **146.15–244.50 FPS** (**3.78×–6.62×** vs. DeGS-64, **8.34×–25.01×** vs. Orin).

## 3. RTL & Physical Verification Workflow

### Offline Physical Report (Table IV)

```bash
make report-physical
```

Rebuilds `results/bitgs_rtl/physical.{json,md}` directly from `data/physical/dc_28nm_summary.json` and `configs/hardware/bitgs_physical_28nm.json`. Users with Synopsys DC and a 28 nm PDK can emit production SystemVerilog (`make rtl-emit-synthesis`), run `tools/run_dc_synthesis.sh`, and pass `--dc-root <dir>` to `tools/report_physical.py`.

### Verilator & Ramulator 2.0 Verification

Requires Java 17, sbt 1.12.4, firtool 1.162.0, Verilator 5.x, and CMake (see `environment/README.md` or run `make rtl-setup`).

```bash
make rtl-check
```

This verifies:
- Chisel compilation and architecture parameter contract match (`configs/hardware/bitgs_asic.json`);
- 4-mode `BitGSTop` system-level Verilator simulation (`asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, `asic_bitgs`) producing bit-exact identical RGB PPM images;
- 4-mode `CrossChannelBitRenderingUnit` steady-state throughput simulation demonstrating **2.928×** RTL cycle speedup (811 → 277 cycles) and **97.2%** partial-product block reduction (13,824 → 384 blocks);
- `PartialProductReuseControl` Verilator unit verification;
- Ramulator 2.0 LPDDR5-6400 CTest suite.

Results are recorded in `results/bitgs_rtl/evaluation.json`.

## 4. Optional Rendering Quality & Hardware Baselines

The committed `results/bitgs_simulator/quality.json` records paired FP32 vs. full-layer BitGS rendering quality across all 138 official views (`94.786 dB` equal-scene fidelity PSNR, worst view `77.133 dB`). To re-render from scratch on a CUDA GPU:

```bash
./tools/setup_env.sh
source .venv/bin/activate
make prepare-data
make verify-data
make quality
```

## 5. Timing & Evidence Boundaries

- **Stage 1 transform**: One-time Morton grouping and hierarchical conversion at scene load or dynamic frame deformation (excluded from static 3DGS steady-state frame intervals; explicitly included as an active per-frame GTU stage in Fig. 18 4DGS and amortized in Fig. 8 S1).
- **Verilator vs. whole-scene cycle model**: Whole-scene 138-view metrics use the production-parameter cycle model (`PPU`, `QISU`, `DBLU`, `CBRU`) whose parameter contract is checked against Chisel; Verilator exercises verification-capacity `BitGSTop` end-to-end and scaled `CBRU` steady-state throughput.
- **Baselines**: `DeGS-64`, `SizeGS`, and `AGX Orin` per-view/per-scene tables under `data/baselines/` and `results/orin_authoritative/` are frozen read-only references.
