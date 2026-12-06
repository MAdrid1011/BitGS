# Environment Setup

## Simulator, Mechanism Verification, and Physical Breakdown (Zero Dependencies)

`make reproduce`, `make validate`, `make smoke`, `make verify`, and `make report-physical` require only **Python 3.10+** (standard library only). No virtual environment, PyTorch, CUDA, or third-party packages are needed.

## Optional CUDA Rendering Quality Re-Evaluation

To re-render the 138 official test views from raw 3DGS checkpoints (`make prepare-data && make quality`), create a local virtual environment with CUDA-enabled PyTorch and `gsplat`:

```bash
./tools/setup_env.sh
source .venv/bin/activate
```

The reference quality metrics in `results/bitgs_simulator/quality.json` were measured with Python 3.12, PyTorch 2.14.0+cu132, CUDA 13.2, gsplat 1.5.3, torchvision 0.29.0, LPIPS 0.1.4, NumPy 2.5.5, and Pillow 13.0.0.

## Chisel RTL, Verilator, and Ramulator 2.0

The Chisel workspace under `src/rtl/` pins sbt 1.12.4, Scala 2.13.18, Chisel 7.17.0, and firtool 1.162.0. On Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y \
  openjdk-17-jdk-headless \
  verilator \
  llvm-18 llvm-18-dev \
  clang-18 lld-18 libclang-18-dev \
  build-essential cmake ninja-build git wget ca-certificates
```

Do not install Ubuntu's `scala` package (Scala 2.11); sbt resolves the pinned Scala 2.13 compiler automatically. Run `make rtl-setup` to install sbt 1.12.4 and firtool 1.162.0, then run `make rtl-check` to execute the Verilator and Ramulator 2.0 verification suite.
