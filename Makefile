PYTHON ?= python3.12
BUILD_DIR ?= .ae-build
RESULT_DIR ?= results/runs
CLEAN_DIRS := $(BUILD_DIR) $(RESULT_DIR) src/bitgs_sim.egg-info src/rtl/target src/rtl/project/target

.PHONY: verify setup prepare-data verify-data smoke evaluate-asic evaluate-full evaluate-orin-bitgs quality rtl-setup rtl-check rtl-contract rtl-test rtl-test-system rtl-test-cbru-throughput rtl-test-cpc-reuse-control rtl-test-dram rtl-test-ramulator rtl-emit rtl-emit-ablations rtl-emit-ppu rtl-emit-qisu rtl-emit-cbru rtl-lint report-physical clean clean-build

verify:
	$(PYTHON) tools/verify_artifact.py

setup:
	./tools/setup_env.sh

prepare-data:
	$(PYTHON) tools/prepare_datasets.py

verify-data:
	$(PYTHON) tools/prepare_datasets.py --verify-only

smoke: verify
	mkdir -p $(BUILD_DIR)/smoke
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.validate import validate_core; p=Path("$(BUILD_DIR)/smoke/validation.json"); p.write_text(json.dumps(validate_core(device="cpu"), indent=2, sort_keys=True)+"\n")'
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.evaluate import evaluate; p=Path("$(BUILD_DIR)/smoke/evaluation.json"); p.write_text(json.dumps(evaluate(scene="drjohnson", view_index=0, include_gpu=False), indent=2, sort_keys=True)+"\n")'

evaluate-asic:
	mkdir -p $(RESULT_DIR)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.evaluate import evaluate; p=Path("$(RESULT_DIR)/asic.json"); p.write_text(json.dumps(evaluate(include_gpu=False), indent=2, sort_keys=True)+"\n")'

evaluate-full:
	mkdir -p $(RESULT_DIR)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.evaluate import evaluate; p=Path("$(RESULT_DIR)/full.json"); p.write_text(json.dumps(evaluate(include_gpu=True), indent=2, sort_keys=True)+"\n")'

evaluate-orin-bitgs:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) baselines/orin_bitgs/runner.py

quality:
	mkdir -p $(RESULT_DIR)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.quality import evaluate_quality; p=Path("$(RESULT_DIR)/quality.json"); p.write_text(json.dumps(evaluate_quality(), indent=2, sort_keys=True)+"\n")'

rtl-setup:
	./tools/setup_rtl_env.sh

rtl-check:
	$(MAKE) -C src/rtl check

rtl-contract:
	$(MAKE) -C src/rtl check-architecture-contract

rtl-test:
	$(MAKE) -C src/rtl test

rtl-test-system:
	$(MAKE) -C src/rtl test-top-system

rtl-test-cbru-throughput:
	$(MAKE) -C src/rtl test-cbru-throughput

rtl-test-cpc-reuse-control:
	$(MAKE) -C src/rtl test-cpc-reuse-control

rtl-test-dram:
	$(MAKE) -C src/rtl test-functional-dram

rtl-test-ramulator:
	$(MAKE) -C src/rtl test-ramulator-dram

rtl-emit:
	$(MAKE) -C src/rtl emit-top-verification-ablations

rtl-emit-ablations:
	$(MAKE) -C src/rtl emit-top-ablations

rtl-emit-ppu:
	$(MAKE) -C src/rtl emit-ppu

rtl-emit-qisu:
	$(MAKE) -C src/rtl emit-qisu

rtl-emit-cbru:
	$(MAKE) -C src/rtl emit-cbru

rtl-lint:
	$(MAKE) -C src/rtl lint

report-physical:
	$(PYTHON) tools/report_physical.py

clean: clean-build

clean-build:
	$(PYTHON) -c 'import shutil; from pathlib import Path; paths=(Path(p) for p in "$(CLEAN_DIRS)".split()); [shutil.rmtree(p) for p in paths if p.exists()]'
