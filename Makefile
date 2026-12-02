PYTHON ?= python3.12
BUILD_DIR ?= .ae-build
RESULT_DIR ?= results/runs

.PHONY: verify setup prepare-data verify-data smoke evaluate-asic evaluate-full quality clean-build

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

quality:
	mkdir -p $(RESULT_DIR)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $(PYTHON) -c 'import json; from pathlib import Path; from sim.quality import evaluate_quality; p=Path("$(RESULT_DIR)/quality.json"); p.write_text(json.dumps(evaluate_quality(), indent=2, sort_keys=True)+"\n")'

clean-build:
	$(PYTHON) -c 'import shutil; from pathlib import Path; p=Path("$(BUILD_DIR)"); shutil.rmtree(p) if p.exists() else None'
