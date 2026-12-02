# Environment

The canonical setup entry point is `tools/setup_env.sh`. It creates a repository-local `.venv`, installs the package and quality extras from `pyproject.toml`, and verifies the frozen artifact inputs.

The formal reports were generated with Python 3.12, PyTorch 2.14.0+cu132, CUDA 13.2, gsplat 1.5.3, torchvision 0.29.0+cu130, LPIPS 0.1.4, NumPy 2.5.5, and Pillow 13.0.0. PyTorch and torchvision wheel tags vary by platform, so the project metadata constrains compatible versions while the formal JSON reports record the exact runtime used for each measurement. Debian and Ubuntu hosts must install the matching `python3.12-venv` package before invoking the setup script.
