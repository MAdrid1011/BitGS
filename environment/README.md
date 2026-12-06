# Environment Setup

## Primary Flow: Chisel RTL, Verilator & Ramulator 2.0 Co-Simulation

The Chisel workspace under `src/rtl/` pins sbt 1.12.4, Scala 2.13.18, Chisel 7.17.0, and firtool 1.162.0, and couples Verilator 5.x with Ramulator 2.0 (`third_party/ramulator2`). On Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y \
  openjdk-17-jdk-headless \
  verilator \
  llvm-18 llvm-18-dev \
  clang-18 lld-18 libclang-18-dev \
  build-essential cmake ninja-build git wget ca-certificates python3
```

Do not install Ubuntu's `scala` package (Scala 2.11); `sbt` resolves the pinned Scala 2.13 compiler automatically. Install the pinned `sbt` and `firtool` binaries and run the full pipeline:

```bash
make rtl-setup
make reproduce
```

## Optional CUDA Rendering Quality & AGX Orin Baseline Re-Evaluation

To re-render the 138 official test views from raw 30,000-iteration 3DGS checkpoints (`make prepare-data && make quality`) or re-measure the NVIDIA Jetson AGX Orin baseline (`./tools/run_orin_baseline.sh`), create a local virtual environment with CUDA-enabled PyTorch and `gsplat`:

```bash
./tools/setup_env.sh
source .venv/bin/activate
```

The GPU baseline and quality evaluation environment uses Python 3.12, PyTorch 2.14.0+cu132, CUDA 13.2, gsplat 1.5.3, torchvision 0.29.0, LPIPS 0.1.4, NumPy, and Pillow.

## Auxiliary Companion Evaluation Suite (Zero Python Dependencies)

The companion functional reference and evaluation scripts (`make validate`, `make report-physical`, `make evaluate`, `make verify`) use Python 3.10+ standard library only.
