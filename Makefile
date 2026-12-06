PYTHON ?= python3
BUILD_DIR ?= .ae-build
RESULT_DIR ?= results/runs
CLEAN_DIRS := $(BUILD_DIR) $(RESULT_DIR) src/bitgs_sim.egg-info src/rtl/target src/rtl/project/target

.PHONY: reproduce verify validate smoke evaluate-asic evaluate-orin-bitgs report-physical \
	rtl-check rtl-test rtl-emit-synthesis rtl-setup \
	setup prepare-data verify-data quality clean

reproduce:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'from sim.reproduce import reproduce_all; reproduce_all()'
	$(PYTHON) tools/verify_artifact.py

verify:
	$(PYTHON) tools/verify_artifact.py

validate:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from sim.validate import validate_core; print(json.dumps(validate_core(), indent=2))'

smoke:
	mkdir -p $(BUILD_DIR)/smoke
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.validate import validate_core; from sim.evaluate import evaluate; Path("$(BUILD_DIR)/smoke/validation.json").write_text(json.dumps(validate_core(), indent=2, sort_keys=True)+"\n"); Path("$(BUILD_DIR)/smoke/evaluation.json").write_text(json.dumps(evaluate(scene="drjohnson", view_index=0), indent=2, sort_keys=True)+"\n")'
	$(PYTHON) tools/verify_artifact.py

evaluate-asic:
	mkdir -p $(RESULT_DIR)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.evaluate import evaluate; p=Path("$(RESULT_DIR)/asic.json"); p.write_text(json.dumps(evaluate(), indent=2, sort_keys=True)+"\n")'

evaluate-orin-bitgs:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) baselines/orin_bitgs/runner.py

report-physical:
	$(PYTHON) tools/report_physical.py

rtl-check:
	$(MAKE) -C src/rtl check

rtl-test:
	$(MAKE) -C src/rtl test

rtl-emit-synthesis:
	$(MAKE) -C src/rtl emit-synthesis

rtl-setup:
	./tools/setup_rtl_env.sh

setup:
	./tools/setup_env.sh

prepare-data:
	$(PYTHON) tools/prepare_datasets.py

verify-data:
	$(PYTHON) tools/prepare_datasets.py --verify-only

quality:
	mkdir -p $(RESULT_DIR)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.quality import evaluate_quality; p=Path("$(RESULT_DIR)/quality.json"); p.write_text(json.dumps(evaluate_quality(), indent=2, sort_keys=True)+"\n")'

clean:
	$(PYTHON) -c 'import shutil; from pathlib import Path; paths=(Path(p) for p in "$(CLEAN_DIRS)".split()); [shutil.rmtree(p) for p in paths if p.exists()]'
