# Environment

The canonical setup entry point is `tools/setup_env.sh`. It creates a repository-local `.venv`, installs the package and quality extras from `pyproject.toml`, and verifies the frozen artifact inputs.

The formal reports were generated with Python 3.12, PyTorch 2.14.0+cu132, CUDA 13.2, gsplat 1.5.3, torchvision 0.29.0+cu130, LPIPS 0.1.4, NumPy 2.5.5, and Pillow 13.0.0. PyTorch and torchvision wheel tags vary by platform, so the project metadata constrains compatible versions while the formal JSON reports record the exact runtime used for each measurement. Debian and Ubuntu hosts must install the matching `python3.12-venv` package before invoking the setup script.

## RTL development

The Chisel workspace is isolated under `src/rtl/`. It pins sbt 1.12.4, Scala 2.13.18, and Chisel 7.17.0. On Ubuntu 24.04, install the native ARM64 toolchain with:

```bash
sudo apt-get update
sudo apt-get install -y \
  openjdk-17-jdk-headless \
  verilator \
  llvm-18 llvm-18-dev \
  clang-18 lld-18 libclang-18-dev \
  gtkwave yosys iverilog libsystemc-dev \
  build-essential cmake ninja-build git wget ca-certificates
```

Do not install Ubuntu's `scala` package because it is Scala 2.11. The project resolves its pinned Scala compiler through sbt. After installing the system packages, run `make rtl-setup`. The setup script installs the pinned sbt launcher and, on Linux AArch64, builds firtool 1.162.0 from its pinned CIRCT source commit because the upstream release does not provide an AArch64 binary. It then verifies elaboration, SystemVerilog emission, Verilator lint, and simulation.
