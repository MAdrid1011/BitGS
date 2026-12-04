# BitGS Artifact

Self-contained artifact for **BitGS** — a dynamic progressive bit-level execution architecture for 3D Gaussian Splatting (3DGS).

The default reproduction workflow requires only **Python 3.10+** (standard library only; no GPU, CUDA, PyTorch, network access, or raw PLY datasets required) and reproduces all paper tables (**Tables I–IV**) and figure datasets (**Figs. 7–19**) from the committed per-view traces and baselines. Synthesizable Chisel RTL, Verilator functional/throughput verification, Ramulator 2.0 LPDDR5 integration, and Synopsys DC 28 nm synthesis scripts are provided under `src/rtl/`.

## Quick Start

```bash
make reproduce
```

This runs the 138-view cycle-level ASIC simulator (`PPU`, `QISU`, `DBLU`, `CBRU`), the AGX Orin software-dataflow projection (`Orin+DF`), the 28 nm / 1 GHz physical area & power report (Table IV), and all paper evaluation tables and figures (**Tables I–IV, Figs. 7–19**), then runs `make verify`.

Outputs are written to `results/paper/` (with an overview in `results/paper/summary.md`), `results/bitgs_simulator/evaluation.json`, `results/orin_bitgs_dataflow/`, and `results/bitgs_rtl/physical.{json,md}`.

## Main Commands

| Command | Purpose | Requirements |
| --- | --- | --- |
| `make reproduce` | Reproduce Tables I–IV and Figs. 7–19 + verify | Python 3.10+ (stdlib only) |
| `make verify` | Check frozen inputs, portability, and headline results | Python 3.10+ |
| `make smoke` | Fast single-view ASIC smoke check | Python 3.10+ |
| `make report-physical` | Regenerate 28 nm / 1 GHz area & power report (Table IV) | Python 3.10+ |
| `make rtl-check` | Compile Chisel, verify architecture contract, run Verilator 4-mode system & CBRU throughput simulations + CPC reuse control + Ramulator 2.0 LPDDR5 | Java 17, sbt 1.12.4, firtool 1.162.0, Verilator, CMake |
| `make rtl-emit-synthesis` | Emit production SystemVerilog blocks for Synopsys DC 28 nm synthesis | sbt, firtool |
| `make prepare-data` / `make quality` | Optional: download 30K checkpoints + GT images (~7 GB) and re-render 138-view PSNR/SSIM/LPIPS | PyTorch, CUDA, gsplat 1.5.3, LPIPS |

## Repository Structure

| Path | Purpose |
| --- | --- |
| `src/sim/` | Pure-Python cycle-level BitGS simulator (`PPU`, `QISU`, `DBLU`, `CBRU`, `BitGSTop`), functional numerical codec (`functional.py`, `dynamic.py`), rendering quality (`quality.py`), and paper evaluation suite (`paper/`, `paper_eval.py`) |
| `src/rtl/` | Synthesizable Chisel 7.17 RTL (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, FP32 pipelines, `SyncSram`), Verilator harnesses (`sim/`), and Synopsys DC script (`dc/synthesize.tcl`) |
| `configs/` | Architecture (`bitgs.json`), cycle-model hardware (`hardware/bitgs_asic.json`), 28 nm physical/CACTI SRAM (`hardware/bitgs_physical_28nm.json`), simulator (`simulator.json`), and Ramulator2 LPDDR5 (`ramulator/bitgs_lpddr5.yaml`) |
| `data/` | Frozen 138-view traces (`traces/`), read-only baselines (`baselines/{degs,sizegs,orin}/`), 28 nm DC summary & DRAMPower calibration (`physical/`), 4DGS & 4K reuse inputs (`scalability/`), and FP32 quality references (`quality/`) |
| `baselines/` | AGX Orin native FP32 runner (`orin/`) and counter-aligned `Orin + BitGS Dataflow` projection (`orin_bitgs/`) |
| `evaluation/` | Ablation matrix (`ablations.json`), speedup targets (`targets.json`), and quality tolerances (`quality.json`) |
| `results/` | Reproduced simulator (`bitgs_simulator/`), Orin (`orin_authoritative/`, `orin_bitgs_dataflow/`), RTL & physical (`bitgs_rtl/`), and full paper tables/figures (`paper/`) |
| `tools/` | Artifact verification (`verify_artifact.py`), physical report (`report_physical.py`), RTL evaluation (`evaluate_rtl.py`), DC synthesis helpers, and dataset downloader (`prepare_datasets.py`) |

## Paper-to-Artifact Mapping

| Paper Item | Reproduced Output | Headline Result |
| --- | --- | --- |
| Table I (Workloads) | `results/paper/table1_workloads.csv` | 6 scenes, 138 official test views |
| Table II (Quality) | `results/paper/table2_quality.csv` | 94.786 dB fidelity PSNR (worst 77.133 dB), bit-exact to FP32 |
| Table III (Cross-Platform) | `results/paper/table3_cross_platform_bicycle.csv` | Bicycle: 222.60 FPS, 7.426 W, 29.97 FPS/W, 73.15 FPS/mm² |
| Table IV (Area & Power) | `results/bitgs_rtl/physical.{md,json}` | 28 nm @ 1 GHz: 3.043 mm², 1186.8 mW (0 timing violations) |
| Fig. 7 (Performance & P95) | `results/paper/fig7_performance_*.csv` | 7.009× vs Orin, 2.474× vs DeGS-64, 2.175× vs DeGS+SizeGS; P95 2.87–5.07 ms |
| Fig. 8 (Stage Breakdown) | `results/paper/fig8_*.csv` | S1–S5 normalized service 0.413–0.500 vs Orin+DF |
| Fig. 9 (Energy & Area Eff.) | `results/paper/fig9_efficiency_*.csv` | 1.94×–2.81× energy eff., 1.77×–2.54× area eff. vs DeGS-64 |
| Fig. 10 (Ablation) | `results/paper/fig10_ablation_*.csv` | 3.057× steady-state / 3.332× single-frame vs Base-ASIC; 0.319 norm DRAM reads |
| Fig. 11 (DBL Deep-Dive) | `results/paper/fig11{a,b}_*.csv` | RF-CAM hit 99.76%–99.91%, Stage-4 9.84×–11.90× vs Reactive |
| Fig. 12 (DBL Worst Case) | `results/paper/fig12_dbl_*.csv` | Worst view: `drjohnson` v29 (+DBL 1.521×, BitGS 3.193×) |
| Fig. 13 (CBR Deep-Dive) | `results/paper/fig13_cbr_analysis_per_scene.csv` | 3.95–9.19 blocks/ch (74.5%–89.0% reduction), Stage-5 5.45×–9.13× |
| Fig. 14 (CBR Worst Case) | `results/paper/fig14_cbr_*.csv` | Worst view: `garden` v22 (1.528×); Spearman ρ = −0.929 / −0.914 / −0.182 |
| Figs. 15–17 (Sensitivity) | `results/paper/fig15/16/17_sensitivity_*.csv` | RF-CAM (8–128), DBLU window (8–128), Morton (G, b) sweeps |
| Fig. 18 (4DGS Scalability) | `results/paper/fig18_4dgs_*.csv` | 8.17× vs Orin, 3.33× vs QI-4DGS, 2.38× vs GSPIM |
| Fig. 19 (4K Scalability) | `results/paper/fig19_resolution_*.csv` | 4K: 146.15–244.50 FPS (3.78×–6.62× vs DeGS-64, 8.34×–25.01× vs Orin) |

See `ARTIFACT_EVALUATION.md` for detailed AE execution instructions, hardware boundaries, and optional GPU/RTL steps.
