# BitGS RTL

This directory contains the Chisel RTL implementation and its verification environment. The toolchain is pinned to sbt 1.12.4, Scala 2.13.18, and Chisel 7.17.0. SystemVerilog generation uses native Linux AArch64 firtool 1.162.0, and simulations use Verilator.

Run the complete toolchain check from the repository root:

```bash
make rtl-check
```

The check locates `firtool` through `PATH`, compiles the Chisel sources, emits SystemVerilog under `.ae-build/rtl/`, lints the production modules with Verilator, runs all four end-to-end ablations, and verifies the functional and Ramulator2 DRAM backends. Tool-generated files are excluded from Git.

Production modules belong in `src/main/scala/bitgs/rtl`; Verilator and DRAM verification harnesses belong in `sim/`.

The four ASIC ablations reuse the same parameterized sources and external
interfaces. Chisel elaboration removes only the disabled mechanisms:

- `asic_base`: complete refinement loading and conventional rendering
- `asic_dynamic_loading`: dynamic loading only
- `asic_bit_rendering`: complete refinement loading and bit rendering only
- `asic_bitgs`: both mechanisms enabled

The CPC partial-product reuse controller is emitted with
`make -C src/rtl emit-cpc-reuse-control`. Its multiplier request/response
interface reuses the fixed GCU-DPPA arithmetic fabric; the 2 KB synchronous
1R1W product table remains a separate SRAM replacement boundary.

`make rtl-emit-ablations` elaborates `BitGSTop` for all four modes. Each output
contains the same fixed external interface and exactly one PPU, QISU, DBLU,
and CBRU instance; no per-ablation RTL source trees are maintained.

The PPU uses compact 32-task refinement queues and a sixteen-bank synchronous
Projection State Buffer. Ready queues carry only Gaussian identifiers, state
addresses, and layer counters; screen-space state and pending corrections stay
in the replaceable SRAM boundary. `make rtl-emit-ppu` emits this hierarchy.
