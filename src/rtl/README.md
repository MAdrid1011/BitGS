# BitGS Chisel RTL & Co-Simulation

This directory contains the synthesizable Chisel RTL for BitGS (`PPU`, `QISU`, `DBLU`, `CBRU`, `PartialProductReuseControl`, and synchronous 1R1W `SyncSram` macro boundaries), coupled Verilator + Ramulator 2.0 LPDDR5-6400 co-simulation harnesses, and the Synopsys Design Compiler 28 nm synthesis script.

## Toolchain

Pinned to sbt 1.12.4, Scala 2.13.18, Chisel 7.17.0, firtool 1.162.0, Verilator 5.x, CMake 3.20+, and Ramulator 2.0 (`../../third_party/ramulator2`).

## Co-Simulation & Verification

Run the complete RTL compilation, parameter contract check, and Verilator + Ramulator 2.0 co-simulation suite from the repository root:

```bash
make rtl-cosim
```

This executes:

1. **Chisel compilation & parameter contract verification** (`EmitArchitectureContract`, `tools/check_rtl_contract.py`): ensures exact 1:1 alignment between Chisel RTL parameters and `configs/hardware/bitgs_asic.json`.
2. **4-mode `BitGSTop` + Ramulator 2.0 LPDDR5-6400 co-simulation** (`sim/bitgs_top_system_test.cpp`): links Verilated `BitGSTop` directly with Ramulator 2.0 (`configs/ramulator/bitgs_lpddr5.yaml`, 1 GHz) across `asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, and `asic_bitgs`, exercising `PPU` → `QISU` → `DBLU` ↔ LPDDR5-6400 → `CBRU` and verifying bitwise-identical FP32 RGB and transmittance outputs across all four modes.
3. **4-mode `CBRU` steady-state verification** (`sim/cbru_throughput_test.cpp`): verifies bit-exact pixel accumulation and diagonal early-stop partial-product reduction across all four ablation modes.
4. **`PartialProductReuseControl` verification** (`sim/partial_product_reuse_control_test.cpp`): verifies the 2 KB synchronous 1R1W partial-product reuse table controller and work-conserving GCU/DPPA slice arbitration.
5. **Ramulator 2.0 LPDDR5-6400 CTests & 16-channel stream characterization** (`sim/ramulator_backend_test.cpp`, `sim/bitgs_lpddr5_cosim.cpp`): validates 256-bit LPDDR5-6400 request queuing, FRFCFS bank scheduling, open-row buffer behavior, and AllBank refresh timing at 1 GHz.

## 28 nm Physical Synthesis

To emit all production SystemVerilog blocks for Synopsys Design Compiler 28 nm synthesis:

```bash
make rtl-emit-synthesis
```

The synthesis script lives in `dc/synthesize.tcl` (`tools/run_dc_synthesis.sh` and `tools/parse_dc_reports.py`). To regenerate the unit-grouped 28 nm / 1 GHz physical area and power breakdown from the synthesis summary and CACTI SRAM definitions, run `make report-physical` from the repository root.
