# BitGS Chisel RTL

This directory contains the synthesizable Chisel RTL for BitGS (PPU, QISU, DBLU, CBRU, and CPC Partial-Product Reuse Control), its Verilator simulation harnesses, Ramulator 2.0 LPDDR5 backend, and Synopsys Design Compiler 28 nm synthesis flow.

## Toolchain

Pinned to sbt 1.12.4, Scala 2.13.18, Chisel 7.17.0, firtool 1.162.0, and Verilator 5.x.

## Verification

Run the end-to-end RTL verification from the repository root:

```bash
make rtl-check
```

This compiles the Chisel sources, checks the emitted architecture contract against `configs/hardware/bitgs_asic.json`, and runs:

1. **4-mode `BitGSTop` system simulation** (`sim/bitgs_top_system_test.cpp`): exercises PPU → QISU → DBLU → CBRU across `asic_base`, `asic_dynamic_loading`, `asic_bit_rendering`, and `asic_bitgs`, verifying bit-exact FP32 equivalence and identical RGB image output across all four modes.
2. **4-mode `CBRU` steady-state throughput simulation** (`sim/cbru_throughput_test.cpp`): measures RTL early-stop throughput speedup (~2.93×) and partial-product block reduction (>97%).
3. **`PartialProductReuseControl` simulation** (`sim/partial_product_reuse_control_test.cpp`): verifies the 2 KB synchronous 1R1W partial-product reuse table controller and work-conserving GCU/DPPA slice arbitration.
4. **Ramulator 2.0 LPDDR5-6400 backend** (`sim/ramulator_backend_test.cpp`): verifies cycle-accurate LPDDR5 memory timing integration.

## 28 nm Physical Area and Power (Table IV)

To emit all production SystemVerilog blocks for Synopsys DC synthesis:

```bash
make rtl-emit-synthesis
```

The synthesis script lives in `dc/synthesize.tcl` (`tools/run_dc_synthesis.sh` and `tools/parse_dc_reports.py`). To regenerate the paper Table IV area/power report offline from the checked-in 28 nm DC summary and CACTI SRAM macros, run `make report-physical` from the repository root.
