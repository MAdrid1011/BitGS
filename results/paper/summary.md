# BitGS Paper Evaluation Summary (Reproduced)

All tables (Tables I–IV) and figures (Figs. 7–19) reproduced directly by the BitGS simulator.

## Tables I & II: Workloads and Rendering Quality
- Static 3DGS workload: 6 scenes, 138 official test views.
- BitGS vs FP32 equal-scene fidelity: **94.786 dB PSNR** (worst view **77.133 dB**).

| Scene | Gaussians | Resolution | Views | FP32 PSNR | SizeGS PSNR | BitGS PSNR | Fidelity PSNR |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Bicycle | 6.13M | 1237x822 | 25 | 25.196 | 24.065 | 25.196 | 92.267 |
| Garden | 5.83M | 1297x840 | 24 | 27.315 | 25.925 | 27.315 | 94.274 |
| Stump | 4.96M | 1245x825 | 16 | 26.605 | 25.597 | 26.605 | 92.756 |
| Treehill | 3.78M | 1267x832 | 18 | 22.312 | 21.949 | 22.312 | 91.516 |
| Flowers | 3.64M | 1256x828 | 22 | 21.490 | 21.035 | 21.490 | 94.196 |
| DrJohnson | 3.41M | 1332x876 | 33 | 28.945 | 27.065 | 28.945 | 103.708 |

## Fig. 7: End-to-End Speedup and P95 Latency
- **BitGS vs AGX Orin**: **7.009×** geomean (5.204×–7.701×)
- **BitGS vs DeGS-64**: **2.474×** geomean (1.985×–2.841×)
- **BitGS vs DeGS-64 + SizeGS**: **2.175×** geomean (1.747×–2.526×)
- **Orin + BitGS Dataflow vs Orin**: **1.300×** geomean
- **BitGS P95 steady-state interval**: **2.872–5.069 ms**

## Fig. 8: Five-Stage Breakdown & Control Overhead
- Normalized cumulative service time vs Orin+DF: **0.413–0.500**
- Total 4-module control overhead share: **1.98%–4.68%**

## Fig. 9: System Energy & Area Efficiency
- BitGS total energy: **20.975–36.323 mJ/frame**
- Energy efficiency vs DeGS-64: **1.94×–2.81×** (geomean 2.473×)
- Area efficiency vs DeGS-64: **1.77×–2.54×** (geomean 2.211×)

## Table III: Cross-Platform Comparison (Bicycle, 1237×822)
| Platform | Process | Area (mm²) | Power (W) | FPS | FPS/W | FPS/mm² |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| AGX Orin | 8nm | 455.000 | 39.416 | 28.906 | 0.733 | 0.064 |
| RTX 5090 | 4nm | 750.000 | 543.620 | 350.342 | 0.644 | 0.467 |
| GSPIM | 8nm+1z | 473.717 | 43.252 | 85.563 | 1.978 | 0.181 |
| GCC | 28nm | 2.711 | 3.149 | 21.693 | 6.889 | 8.002 |
| DeGS-64 | 28nm | 2.720 | 7.809 | 94.173 | 12.059 | 34.622 |
| BitGS | 28nm | 3.043 | 7.426 | 222.598 | 29.975 | 73.146 |

## Table IV: 28 nm / 1 GHz Core Area & Power
- Total BitGS core die: **3.043 mm²**, **1186.8 mW** (1.119× area, 1.175× power vs DeGS-64).
- See `results/bitgs_rtl/physical.md` for the full hierarchical breakdown.

## Fig. 10: Iso-Hardware Ablation
- `+DBL`: **1.898×** single-frame, **0.350** norm DRAM reads
- `+CBR`: **1.236×** single-frame, **1.000** norm DRAM reads
- `BitGS`: **3.332×** single-frame (**3.057×** steady-state), **0.319** norm DRAM reads

## Figs. 11–14: DBL & CBR Deep-Dive and Worst-Case Views
- **Fig. 11 (DBL)**: RF-CAM hit **99.76%–99.91%**, Stage-4 speedup vs Reactive **9.84×–11.90×**.
- **Fig. 12 (DBL worst view)**: `drjohnson` view `29` (+DBL single-frame **1.521×**, full BitGS **3.193×**).
- **Fig. 13 (CBR)**: **3.953–9.192** 4×4 blocks/ch (**74.47%–89.02%** reduction), Stage-5 speedup **5.45×–9.13×**.
- **Fig. 14 (CBR worst view)**: `garden` view `22` (CBR marginal **1.528×**); Spearman ρ: post-reuse blocks **-0.929**, reuse retention **-0.914**, RGB spread **-0.182**.

## Figs. 15–19: Sensitivity & Scalability (4DGS, 4K)
- **Figs. 15–17**: Sweeps completed for RF-CAM (8–128), DBLU window (8–128), and Morton (G, b) configs on Bicycle & DrJohnson (`fig15/16/17_*.csv`).
- **Fig. 18 (4DGS)**: BitGS **8.17×** vs Orin (6.78×–11.47×), **3.33×** vs QI-4DGS, **2.38×** vs GSPIM.
- **Fig. 19 (4K resolution)**: BitGS maintains **146.15–244.50 FPS** (**3.78×–6.62×** vs DeGS-64, **8.34×–25.01×** vs Orin).
