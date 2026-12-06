# Third-Party Dependencies

- **`third_party/ramulator2/`**: Pinned Ramulator 2.0 submodule (`CMU-SAFARI/ramulator2`) coupled with Verilator RTL simulations via `src/rtl/sim/ramulator_backend.cpp` and `configs/ramulator/bitgs_lpddr5.yaml` to model 256-bit LPDDR5-6400 queues, FRFCFS bank scheduling, row-buffer conflicts, and AllBank refresh at 1 GHz.
- **External Baselines**: Reference baseline measurements and calibrated configurations for AGX Orin, SizeGS, and DeGS-64 are stored under `data/baselines/` and `configs/platforms/`.
