# BitGS Artifact Evaluation

This repository is a self-contained artifact for the BitGS simulator and its frozen evaluation inputs. All paths are resolved from the repository root. The main evaluation does not require a DeGS checkout, the parent QuantGS workspace, or any machine-specific directory.

## Claims and evaluation modes

The artifact exposes the eight GPU and ASIC ablations in `evaluation/ablations.json`. The full six-scene run covers 138 official test views. Frozen trace inputs, FP32 quality references, Orin measurements, and DeGS scene summaries are checksum-pinned. The committed formal results report:

- `3.057×` cross-scene median-FPS throughput over the plain ASIC configuration.
- `1.843×` full BitGS throughput over technique 1 alone.
- `2.474×` full BitGS throughput over DeGS and `7.009×` over AGX Orin.
- `1.300×` counter-aligned Orin throughput for the BitGS software dataflow over native FP32.
- `94.786 dB` equal-scene mean fidelity PSNR, `0.999999847` SSIM, and `4.78e-7` LPIPS-VGG over 138 views.

`results/bitgs_simulator/` contains the formal evaluation, numerical validation, and quality reports. `make evaluate-asic` and `make evaluate-full` write fresh runs under ignored `results/runs/` so that the frozen reports are not overwritten accidentally.

## Environment

The tested environment uses Python 3.12, PyTorch 2.14.0 with CUDA 13.2, gsplat 1.5.3, torchvision 0.29.0, LPIPS 0.1.4, NumPy 2.5.5, and Pillow 13.0.0. A CUDA-capable system is required for GPU replay and rendering quality. The ASIC cycle model and CPU smoke test do not require CUDA. Debian and Ubuntu hosts must provide the `python3.12-venv` system package for the setup script.

Create a local environment from the repository root:

```bash
./tools/setup_env.sh
source .venv/bin/activate
```

PyTorch wheel availability is platform-specific. Set `BITGS_TORCH_INDEX_URL` before running the setup script when the platform requires a dedicated PyTorch wheel index. The script creates only `.venv/` and `.ae-build/`, both ignored by Git.

## Frozen-input verification and smoke test

Run the portability, checksum, view-coverage, and configured-path checks:

```bash
make verify
```

Run a CPU numerical validation and one-view ASIC evaluation:

```bash
make smoke
```

The smoke outputs are written to `.ae-build/smoke/`. A successful run prints no monotonicity or bitwise-equivalence errors.

## Performance evaluation

The complete ASIC evaluation is deterministic and uses the committed per-view traces:

```bash
make evaluate-asic
```

The complete GPU and ASIC evaluation compiles the CUDA replay extension in the standard PyTorch extension cache and then measures the local GPU:

```bash
make evaluate-full
```

ASIC results reproduce the configured cycle model. GPU replay values are machine-dependent because the CUDA service rates are calibrated on the evaluation GPU. P95 steady-state frame interval is computed across official camera views within each scene; it is a workload-tail metric rather than repeated-run timing jitter.

The CPC path uses the checksum-pinned per-digit Gaussian–tile reuse profiles in `data/traces/partial_product_reuse_profiles.csv`. The evaluator combines each scene profile with every official view's measured operand-width histogram, then selects the lower-work CPC reuse or diagonal early-stop path per view.

Reproduce the counter-aligned AGX Orin software-dataflow projection from the frozen 138-view traces and authoritative Orin measurements:

```bash
make evaluate-orin-bitgs
```

This run writes `results/orin_bitgs_dataflow/` and records input and implementation fingerprints. It preserves FP32 FMA for contributions that remain active on the GPU and applies the measured contribution skip fraction, while the ASIC-only diagonal partial-product schedule remains in the ASIC evaluation.

Stage 1 converts the source Gaussian model into the layered representation once when a scene is loaded or updated. Frame timing starts with layered-attribute loading and online expansion and ends after pixel writeback, so the one-time transform is not amortized into steady-state FPS or model-resident single-frame latency. The same boundary is recorded in the simulator and RTL evaluation JSON files under `timing_scope` and `methodology`.

## Dataset preparation and quality evaluation

Raw checkpoints and ground-truth images are intentionally excluded from Git. Their sources, ZIP-member offsets, expected sizes, CRC32 values, and SHA-256 hashes are committed under `datasets/manifests/`. Prepare all required files with:

```bash
make prepare-data
make verify-data
```

The downloader requests only the selected ZIP members with HTTP Range, streams decompression into `datasets/cache/`, verifies every output, and never retains the multi-gigabyte source archives. It skips files that already match their pins. Subsets can be prepared without changing configuration:

```bash
python3.12 tools/prepare_datasets.py --scenes drjohnson --components models ground-truth
```

The full dataset cache requires approximately 7 GB for checkpoints plus the 138 ground-truth images. Run the formal rendering-quality path with:

```bash
make quality
```

The first LPIPS invocation may populate PyTorch's standard user cache with VGG16 weights. The quality evaluator verifies the downloaded VGG16 and packaged LPIPS weight hashes against `data/quality/fp32_quality_manifest.json` before reporting metrics.

## Baselines

The main comparison reads the checksum-pinned, paper-reported DeGS results in `data/baselines/degs/`. DeGS is a read-only reference: this artifact contains no DeGS RTL, source entry point, calibration run, or synthesis step.

The AGX Orin reproduction is platform-specific. After preparing the dataset on an AGX Orin in MAXN mode, run `tools/run_orin_baseline.sh`. The runner records frequencies, temperatures, per-view samples, source fingerprints, and input pins.
