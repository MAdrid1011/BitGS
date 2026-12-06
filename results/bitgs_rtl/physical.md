# BitGS 28 nm / 1 GHz Physical Area and Power Breakdown

On-chip 1R1W SRAM buffers (43.25 KB total, 15.5% area, 2.0% power) are grouped into their owning hardware units.

| Component | Area (mm²) | Power (mW) |
| :--- | :---: | :---: |
| ***PPU*** | *0.728 (23.9%)* | *176.3 (14.9%)* |
| &emsp;GTU (16-lane) | 0.072 | 31.1 |
| &emsp;CoPU (16-lane) | 0.089 | 48.5 |
| &emsp;PRU (16-lane) | 0.089 | 49.3 |
| &emsp;Ready Queues (3×32-entry) | 0.069 | 10.8 |
| &emsp;Projection State Access Logic | 0.098 | 19.2 |
| &emsp;Batch Packing Unit | 0.007 | 3.5 |
| &emsp;Visibility Compaction Unit | 0.003 | 0.2 |
| &emsp;GTU Group Buffers (4 KB) | 0.018 | 2.0 |
| &emsp;GTU Layer Buffers (8 KB) | 0.037 | 4.0 |
| &emsp;Projection State Buffer (16 KB) | 0.246 | 7.7 |
| ***QISU*** | *0.023 (0.8%)* | *4.2 (0.4%)* |
| &emsp;Root Register File (3×96-bit) | 0.001 | 0.7 |
| &emsp;Interval Decision Unit | 0.004 | 1.4 |
| &emsp;Monotonic Heap Controller | 0.002 | 1.1 |
| &emsp;Tile Heap Buffer (3 KB) | 0.016 | 0.8 |
| &emsp;Ordered Gaussian FIFO (256 B) | 0.001 | 0.2 |
| ***DBLU*** | *0.086 (2.8%)* | *37.2 (3.1%)* |
| &emsp;RF-CAM (32-entry, 128 B) | 0.006 | 3.6 |
| &emsp;RRM (32-entry) | 0.030 | 19.9 |
| &emsp;RBG (32-entry) | 0.016 | 10.5 |
| &emsp;Refinement Layer Buffer (2 KB) | 0.034 | 3.2 |
| ***CBRU*** | *2.206 (72.5%)* | *969.1 (81.7%)* |
| &emsp;GCU (6-lane) | 0.202 | 140.1 |
| &emsp;DPPA Array (×46) | 1.690 | 765.9 |
| &emsp;CPC Compaction Network | 0.195 | 57.0 |
| &emsp;Tile Pixel State Buffer (8 KB) | 0.086 | 2.9 |
| &emsp;Partial-Product Reuse Table (2 KB) | 0.034 | 3.2 |
| **Total** | **3.043 (100.0%)** | **1186.8 (100.0%)** |
