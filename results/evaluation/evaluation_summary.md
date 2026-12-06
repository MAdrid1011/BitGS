# BitGS Evaluation Summary

Generated in 64.9 s across 6 scenes (138 official test views).

## Unified Closed-Loop Five-Stage Architecture Verification

- **Closed-Loop `BitGSTop.execute_frame`**: Single end-to-end 16×16 tile run (`27` tile Gaussians, 16-basis degree-3 SH) with **`0` RGB FP32 bit mismatches** and **`0` transmittance bit mismatches** vs. monolithic FP32 reference.
- **Stage 1 (GTU)**: Morton 3D grouping + domain transforms (linear, log-scale, logit, quaternion tangent space) into planar DRAM layout (`10.5` bit initial, `+4.5` bit/layer; `35` initial / `116` refinement group-plane reads).
- **Stage 2 (PPU)**: CoPU (28 cyc) / PRU (8, 11, 14 cyc) incremental $\mu_c$ & $\Sigma_2$ projection + elastic scheduler (`1` CoPU assists, `0` tile-bound mismatches, `4` QISU & `179` DBLU PRU feedback updates).
- **Stage 3 (QISU)**: Monotonic depth-interval min-heap ($[z \pm \|\mathbf r\|_1 R]$) with live PRU callbacks (`4` refinements, exact order match) plus 256-entry dual-bank Tile Heap Buffer DRAM-spill check (`82` spill writes).
- **Stage 4 (DBLU)**: 32-entry 128 B thermometer-coded RF-CAM (`101` hits), 32-entry RRM, 32-entry RBG (`16` bursts), and 2 KB RLB (`279` geometry→PRU / `100` appearance→GCU dispatches, `9515` backward-cancelled layers).
- **Stage 5 (CBRU)**: Ping-pong `TilePixelStateBuffer` + 6-lane SIMD-4 GCU + 46 resident DPPAs (+18 reconfigurable = `64` total, `270` CSA incremental continuations) + CPC (`94.7%` utilization) + 2 KB Partial-Product Reuse Table (`320366` hits).

## Workload Specification and Rendering Quality

| Scene | #Gaussians | FP32 Size (GB) | Resolution | 16×16 Tiles | Views | FP32 / SizeGS / BitGS PSNR (dB) | BitGS Fidelity PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicycle | 6.13M | 1.35 | 1237x822 | 4,056 | 25 | 25.196 / 24.065 / 25.196 | 92.267 |
| Garden | 5.83M | 1.28 | 1297x840 | 4,346 | 24 | 27.315 / 25.925 / 27.315 | 94.274 |
| Stump | 4.96M | 1.09 | 1245x825 | 4,056 | 16 | 26.605 / 25.597 / 26.605 | 92.756 |
| Treehill | 3.78M | 0.83 | 1267x832 | 4,160 | 18 | 22.312 / 21.949 / 22.312 | 91.516 |
| Flowers | 3.64M | 0.80 | 1256x828 | 4,108 | 22 | 21.490 / 21.035 / 21.490 | 94.196 |
| DrJohnson | 3.41M | 0.75 | 1332x876 | 4,620 | 33 | 28.945 / 27.065 / 28.945 | 103.708 |

## End-to-End Performance, Pipeline Breakdown, and Efficiency

- **End-to-End Speedup**: BitGS achieves **7.009×** geomean over AGX Orin (5.204×–7.701×), **2.474×** over DeGS-64 (1.985×–2.841×), and **2.175×** over DeGS-64 + SizeGS; Orin + BitGS Dataflow achieves **1.300×** over AGX Orin.
- **Tail Latency**: BitGS P95 steady-state frame interval is **2.872–5.069 ms**.
- **Pipeline Service Breakdown**: BitGS normalized S1–S5 service vs. Orin + BitGS Dataflow is **0.413–0.500**.
- **System Energy and Area Efficiency**: BitGS consumes **20.975–36.323 mJ/frame** (**2.47×** geomean energy efficiency and **2.21×** geomean area efficiency vs. DeGS-64).
- **Cross-Platform System Comparison (Bicycle, 1237×822)**: BitGS achieves **222.598 FPS** at **7.426 W** (**29.975 FPS/W**, **73.146 FPS/mm²**).

## Ablation Study, DBL Analysis, and CBR Analysis

- **Iso-Hardware Ablation**: `+DBL` **1.898×** single-frame (DRAM **0.350**), `+CBR` **1.236×** single-frame (DRAM **1.000**), `BitGS` **3.332×** single-frame / **3.057×** steady-state (DRAM **0.319**).
- **DBL Analysis**: RF-CAM hit rate **99.76%–99.91%**, Δk prediction accuracy **99.27%–99.74%**, RRM merge rate **92.61%–97.50%**, RBG burst utilization **98.77%–99.37%**, Stage 4 speedup vs. Reactive **9.84×–11.90×**.
- **DBL Worst View**: `drjohnson` view `29` (+DBL single-frame **1.521×**, BitGS **3.193×**).
- **CBR Analysis**: **3.95–9.19** 4×4 blocks/ch (**74.47%–89.02%** reduction), Stage 5 speedup vs. FP32 **5.45×–9.13×**.
- **CBR Worst View**: `garden` view `22` (CBR marginal **1.528×**); Spearman ρ = **-0.929** (post-reuse blocks) / **-0.914** (reuse retention) / **-0.182** (RGB diagonal spread).

## Sensitivity, Scalability, and 28 nm Physical Area & Power

- **RF-CAM Capacity Sweep (Bicycle, Treehill, DrJohnson)**: 32 entries reaches **99.27%–99.74%** Δk prediction accuracy at **1.000** normalized throughput (`sensitivity_rf_cam_capacity.csv`).
- **DBLU Window Sweep (Bicycle, Treehill, DrJohnson)**: 32 entries reaches **98.82%–99.20%** RBG burst fill rate at **1.000** normalized throughput (`sensitivity_dblu_window_size.csv`).
- **Morton Group & Refinement Bit-Width Sweep (Bicycle, Treehill, DrJohnson)**: `(G=16, 4-bit)` achieves Pareto-optimal throughput (`1.000`) and lowest DRAM traffic across all three scenes (`sensitivity_morton_group_and_bitwidth.csv`).
- **Dynamic 4DGS Scalability**: BitGS achieves **8.17×** geomean over AGX Orin (6.78×–11.47×), **3.33×** over QI-4DGS, and **2.38×** over GSPIM.
- **4K Resolution Scalability**: BitGS sustains **146.15–244.50 FPS** at 4K (**3.78×–6.62×** vs. DeGS-64, **8.34×–25.01×** vs. AGX Orin).
- **28 nm / 1 GHz Physical Implementation**: **3.043 mm²** total die area, **1186.8 mW** core power, 0 timing violations (PPU **0.728 mm² / 176.3 mW**, QISU **0.023 mm² / 4.2 mW**, DBLU **0.086 mm² / 37.2 mW**, CBRU **2.206 mm² / 969.1 mW**; 43.25 KB on-chip SRAM accounts for 15.5% area and 2.0% power).
