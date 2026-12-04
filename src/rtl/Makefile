SBT ?= sbt
VERILATOR ?= verilator
FIRTOOL ?= firtool
FIRTOOL_DIR := $(patsubst %/,%,$(dir $(shell command -v $(FIRTOOL))))
GENERATED_DIR ?= ../../.ae-build/rtl/generated
GENERATED_RTL := $(GENERATED_DIR)/ToolchainProbe.sv
DBLU_ABLATION_DIR ?= ../../.ae-build/rtl/dblu
PPU_DIR ?= ../../.ae-build/rtl/ppu/top
QISU_DIR ?= ../../.ae-build/rtl/qisu
CBRU_DIR ?= ../../.ae-build/rtl/cbru
CPC_REUSE_CONTROL_DIR ?= ../../.ae-build/rtl/cpc-reuse-control
CBRU_THROUGHPUT_DIR ?= ../../.ae-build/rtl/cbru-throughput
TOP_ABLATION_DIR ?= ../../.ae-build/rtl/top
TOP_VERIFICATION_DIR ?= ../../.ae-build/rtl/top-verification
PRODUCTION_MODULE_DIR ?= ../../.ae-build/rtl/production-modules
PRODUCTION_DPPA_BANK_DIR ?= ../../.ae-build/rtl/production-dppa-banks
PRODUCTION_ARITHMETIC_DIR ?= ../../.ae-build/rtl/production-arithmetic
RTL_REPORT_DIR ?= ../../.ae-build/rtl/report
TOP_VERILATOR_DIR ?= ../../.ae-build/rtl/verilator
CBRU_THROUGHPUT_VERILATOR_DIR ?= ../../.ae-build/rtl/verilator/cbru-throughput
CPC_REUSE_CONTROL_VERILATOR_DIR ?= ../../.ae-build/rtl/verilator/cpc-reuse-control
FUNCTIONAL_DRAM_BUILD_DIR ?= ../../.ae-build/rtl/sim-functional
RAMULATOR_DRAM_BUILD_DIR ?= ../../.ae-build/rtl/sim-ramulator
RAMULATOR_ROOT ?= ../../third_party/ramulator2
TOP_PIXEL_TEST := $(abspath sim/bitgs_top_pixel_test.cpp)
TOP_SYSTEM_TEST := $(abspath sim/bitgs_top_system_test.cpp)
CBRU_THROUGHPUT_TEST := $(abspath sim/cbru_throughput_test.cpp)
CPC_REUSE_CONTROL_TEST := $(abspath sim/partial_product_reuse_control_test.cpp)
CBRU_THROUGHPUT_INPUT_LANES ?= 1
CBRU_THROUGHPUT_CHECKER_LANES ?= 2
DRAM_BACKEND_SOURCE := $(abspath sim/dram_backend.cpp)
FP32_ADD_DIR ?= ../../.ae-build/rtl/arithmetic/fp32-add
FP32_MULTIPLY_DIR ?= ../../.ae-build/rtl/arithmetic/fp32-multiply
ABLATION_MODES := asic_base asic_dynamic_loading asic_bit_rendering asic_bitgs
CHISEL_SOURCES := $(shell find src/main/scala -type f -name '*.scala') build.sbt project/build.properties
TOP_ABLATION_STAMP := $(TOP_ABLATION_DIR)/.elaborated
TOP_VERIFICATION_STAMP := $(TOP_VERIFICATION_DIR)/.elaborated
CBRU_THROUGHPUT_STAMP := $(CBRU_THROUGHPUT_DIR)/.elaborated
CBRU_STAMP := $(CBRU_DIR)/.elaborated
PRODUCTION_MODULE_STAMP := $(PRODUCTION_MODULE_DIR)/.elaborated
PRODUCTION_DPPA_BANK_STAMP := $(PRODUCTION_DPPA_BANK_DIR)/.elaborated
PRODUCTION_ARITHMETIC_STAMP := $(PRODUCTION_ARITHMETIC_DIR)/.elaborated

.PHONY: check versions compile test emit emit-architecture-contract check-architecture-contract emit-top-ablations emit-top-verification-ablations emit-production-conditional-modules emit-production-dppa-banks emit-production-arithmetic emit-dblu-ablations emit-ppu emit-qisu emit-cbru emit-cpc-reuse-control emit-cbru-throughput-ablations emit-arithmetic check-top-ablation-structure report-rtl report-rtl-timing verilate-top-pixel test-top-pixel verilate-top-system test-top-system verilate-cbru-throughput test-cbru-throughput verilate-cpc-reuse-control test-cpc-reuse-control configure-functional-dram test-functional-dram configure-ramulator-dram test-ramulator-dram lint lint-production-conditional-modules lint-production-dppa-banks lint-production-arithmetic lint-top-ablations-exhaustive lint-qisu lint-cbru lint-cpc-reuse-control clean

check: versions compile check-architecture-contract emit-top-ablations emit-production-conditional-modules emit-production-dppa-banks emit-production-arithmetic emit-qisu emit-cbru check-top-ablation-structure report-rtl report-rtl-timing lint-production-conditional-modules lint-production-dppa-banks lint-production-arithmetic lint-qisu lint-cbru test

versions:
	@java -version
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) sbtVersion
	@$(FIRTOOL) --version
	@$(VERILATOR) --version
	@clang-18 --version | head -n 1
	@llvm-config-18 --version

compile:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) compile

test: test-top-system test-cbru-throughput test-cpc-reuse-control test-functional-dram test-ramulator-dram

emit: emit-top-verification-ablations

emit-architecture-contract:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitArchitectureContract"

check-architecture-contract: emit-architecture-contract
	@python3 ../../tools/check_rtl_contract.py

$(TOP_ABLATION_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitBitGSAblations"
	@touch "$@"

emit-top-ablations: $(TOP_ABLATION_STAMP)

$(TOP_VERIFICATION_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitBitGSVerificationAblations"
	@touch "$@"

emit-top-verification-ablations: $(TOP_VERIFICATION_STAMP)

$(PRODUCTION_MODULE_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitProductionConditionalModules"
	@touch "$@"

emit-production-conditional-modules: $(PRODUCTION_MODULE_STAMP)

$(PRODUCTION_DPPA_BANK_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitProductionDppaBanks"
	@touch "$@"

emit-production-dppa-banks: $(PRODUCTION_DPPA_BANK_STAMP)

$(PRODUCTION_ARITHMETIC_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitProductionArithmetic"
	@touch "$@"

emit-production-arithmetic: $(PRODUCTION_ARITHMETIC_STAMP)

emit-dblu-ablations:
	@$(MAKE) emit-production-conditional-modules

emit-ppu:
	@$(MAKE) emit-production-conditional-modules

emit-qisu:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.qisu.EmitQisu"

$(CBRU_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.cbru.EmitCbru"
	@touch "$@"

emit-cbru: $(CBRU_STAMP)

emit-cpc-reuse-control:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.cbru.EmitPartialProductReuseControl"

$(CBRU_THROUGHPUT_STAMP): $(CHISEL_SOURCES)
	@BITGS_CBRU_THROUGHPUT_INPUT_LANES="$(CBRU_THROUGHPUT_INPUT_LANES)" \
		BITGS_CBRU_THROUGHPUT_CHECKER_LANES="$(CBRU_THROUGHPUT_CHECKER_LANES)" \
		CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" \
		$(SBT) "runMain bitgs.rtl.cbru.EmitCbruThroughputAblations"
	@touch "$@"

emit-cbru-throughput-ablations: $(CBRU_THROUGHPUT_STAMP)

emit-arithmetic:
	@$(MAKE) emit-production-arithmetic

check-top-ablation-structure: emit-top-ablations
	@for mode in $(ABLATION_MODES); do \
		test "$$(grep -c '^module ProgressiveProjectionUnit(' "$(TOP_ABLATION_DIR)/$$mode/ProgressiveProjectionUnit.sv")" -eq 1 || exit 1; \
		test "$$(grep -c '^module QuantizedIntervalSortingUnit(' "$(TOP_ABLATION_DIR)/$$mode/QuantizedIntervalSortingUnit.sv")" -eq 1 || exit 1; \
		test "$$(grep -c '^module DynamicBitLevelLoadingUnit(' "$(TOP_ABLATION_DIR)/$$mode/DynamicBitLevelLoadingUnit.sv")" -eq 1 || exit 1; \
		test "$$(grep -c '^module CrossChannelBitRenderingUnit(' "$(TOP_ABLATION_DIR)/$$mode/CrossChannelBitRenderingUnit.sv")" -eq 1 || exit 1; \
	done

report-rtl: check-top-ablation-structure
	@mkdir -p "$(RTL_REPORT_DIR)"
	@python3 ../../tools/report_rtl.py \
		--rtl-root "$(TOP_ABLATION_DIR)" \
		--output "$(RTL_REPORT_DIR)/production-rtl.json" \
		--csv "$(RTL_REPORT_DIR)/production-rtl.csv"

report-rtl-timing: emit-production-conditional-modules emit-production-arithmetic emit-cbru
	@mkdir -p "$(RTL_REPORT_DIR)"
	@python3 ../../tools/analyze_rtl_timing.py \
		--production-modules "$(PRODUCTION_MODULE_DIR)" \
		--arithmetic-root "$(PRODUCTION_ARITHMETIC_DIR)" \
		--dblu-root "$(PRODUCTION_MODULE_DIR)/dblu" \
		--cbru-root "$(CBRU_DIR)" \
		--pipeline-stubs "$(abspath timing/PipelineStubs.sv)" \
		--output "$(RTL_REPORT_DIR)/rtl-timing.json" \
		--csv "$(RTL_REPORT_DIR)/rtl-timing.csv"

lint: lint-production-conditional-modules lint-production-dppa-banks lint-production-arithmetic lint-qisu lint-cbru lint-cpc-reuse-control

lint-production-conditional-modules: emit-production-conditional-modules
	@for target in \
		"ppu/dynamic_off:ProgressiveProjectionUnit" \
		"ppu/dynamic_on:ProgressiveProjectionUnit" \
		"qisu/dynamic_off:QuantizedIntervalSortingUnit" \
		"qisu/dynamic_on:QuantizedIntervalSortingUnit" \
		"dblu/dynamic_off:DynamicBitLevelLoadingUnit" \
		"dblu/dynamic_on:DynamicBitLevelLoadingUnit" \
		"dppa/bit_rendering_off:DiagonalPartialProductArray" \
		"dppa/bit_rendering_on:DiagonalPartialProductArray"; do \
		directory=$${target%%:*}; module=$${target##*:}; \
		(cd "$(PRODUCTION_MODULE_DIR)/$$directory" && \
		$(VERILATOR) --lint-only --Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
			-Wno-PINCONNECTEMPTY --top-module "$$module" -f filelist.f) || exit 1; \
	done

lint-production-dppa-banks: emit-production-dppa-banks
	@for directory in dedicated gcu-shared compact; do \
		(cd "$(PRODUCTION_DPPA_BANK_DIR)/$$directory" && \
		$(VERILATOR) --lint-only --Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
			-Wno-PINCONNECTEMPTY --top-module PhysicalDppaBank \
			-f filelist.f) || exit 1; \
	done

lint-production-arithmetic: emit-production-arithmetic
	@for target in \
		"fp32-add:Fp32AddPipeline" \
		"fp32-multiply:Fp32MultiplyPipeline" \
		"fp32-fma:Fp32FmaPipeline" \
		"fp32-scaled-uint48-add:Fp32ScaledUInt48AddPipeline" \
		"fp32-positive-interval:Fp32PositiveIntervalPipeline"; do \
		directory=$${target%%:*}; module=$${target##*:}; \
		(cd "$(PRODUCTION_ARITHMETIC_DIR)/$$directory" && \
		$(VERILATOR) --lint-only --Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
			--top-module "$$module" -f filelist.f) || exit 1; \
	done

# Optional exhaustive audit. Verilator expands every production DPPA instance
# during lint and can require several gigabytes per mode, so this is deliberately
# outside the reproducible default gate. Module-level production lint plus the
# four verification-capacity system builds cover the normal AE path.
lint-top-ablations-exhaustive: emit-top-ablations
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		(cd "$(TOP_ABLATION_DIR)/$$mode" && \
		$(VERILATOR) --lint-only --Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
			-Wno-PINCONNECTEMPTY --top-module BitGSTop -f filelist.f) & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

verilate-top-pixel: emit-top-verification-ablations
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		(mkdir -p "$(TOP_VERILATOR_DIR)/$$mode"; \
		cd "$(TOP_VERIFICATION_DIR)/$$mode" && \
		$(VERILATOR) --cc --exe --build -j 2 --assert --top-module BitGSTop \
			-f filelist.f "$(TOP_PIXEL_TEST)" \
			--Mdir "$(abspath $(TOP_VERILATOR_DIR)/$$mode)" \
			-CFLAGS '-std=c++20 -O2 -Wall -Wextra -Werror -Wno-pedantic -Wno-format') & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

test-top-pixel: verilate-top-pixel
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		"$(TOP_VERILATOR_DIR)/$$mode/VBitGSTop" & pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

verilate-top-system: emit-top-verification-ablations
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		(mkdir -p "$(TOP_VERILATOR_DIR)/system-$$mode"; \
		cd "$(TOP_VERIFICATION_DIR)/$$mode" && \
		$(VERILATOR) --cc --exe --build -j 2 --assert --top-module BitGSTop \
			-f filelist.f "$(TOP_SYSTEM_TEST)" "$(DRAM_BACKEND_SOURCE)" \
			--Mdir "$(abspath $(TOP_VERILATOR_DIR)/system-$$mode)" \
			-CFLAGS '-std=c++20 -O2 -Wall -Wextra -Werror -Wno-pedantic -Wno-format -I$(abspath sim)') & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

test-top-system: verilate-top-system
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		"$(TOP_VERILATOR_DIR)/system-$$mode/VBitGSTop" \
			"$(TOP_VERILATOR_DIR)/system-$$mode/fixture.ppm" & pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

verilate-cbru-throughput: emit-cbru-throughput-ablations
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		(mkdir -p "$(CBRU_THROUGHPUT_VERILATOR_DIR)/$$mode"; \
		cd "$(CBRU_THROUGHPUT_DIR)/$$mode" && \
		$(VERILATOR) --cc --exe --build -j 2 --assert \
			--top-module CrossChannelBitRenderingUnit -f filelist.f \
			"$(CBRU_THROUGHPUT_TEST)" \
			--Mdir "$(abspath $(CBRU_THROUGHPUT_VERILATOR_DIR)/$$mode)" \
			-CFLAGS '-std=c++20 -O2 -Wall -Wextra -Werror -Wno-pedantic -Wno-format -DBITGS_CBRU_INPUT_LANES=$(CBRU_THROUGHPUT_INPUT_LANES)') & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

test-cbru-throughput: verilate-cbru-throughput
	@for mode in $(ABLATION_MODES); do \
		echo "$$mode"; \
		"$(CBRU_THROUGHPUT_VERILATOR_DIR)/$$mode/VCrossChannelBitRenderingUnit" "$$mode" || exit 1; \
	done

verilate-cpc-reuse-control: emit-cpc-reuse-control
	@mkdir -p "$(CPC_REUSE_CONTROL_VERILATOR_DIR)"
	@(cd "$(CPC_REUSE_CONTROL_DIR)" && \
	$(VERILATOR) --cc --exe --build -j 2 --assert \
		--top-module PartialProductReuseControl -f filelist.f \
		"$(CPC_REUSE_CONTROL_TEST)" \
		--Mdir "$(abspath $(CPC_REUSE_CONTROL_VERILATOR_DIR))" \
		-CFLAGS '-std=c++20 -O2 -Wall -Wextra -Werror -Wno-pedantic -Wno-format')

test-cpc-reuse-control: verilate-cpc-reuse-control
	@"$(CPC_REUSE_CONTROL_VERILATOR_DIR)/VPartialProductReuseControl"

configure-functional-dram:
	@cmake -S sim -B "$(FUNCTIONAL_DRAM_BUILD_DIR)" \
		-DBITGS_ENABLE_RAMULATOR=OFF -DCMAKE_BUILD_TYPE=Release

test-functional-dram: configure-functional-dram
	@cmake --build "$(FUNCTIONAL_DRAM_BUILD_DIR)" --parallel
	@ctest --test-dir "$(FUNCTIONAL_DRAM_BUILD_DIR)" --output-on-failure

configure-ramulator-dram:
	@cmake -S sim -B "$(RAMULATOR_DRAM_BUILD_DIR)" \
		-DBITGS_ENABLE_RAMULATOR=ON \
		-DRAMULATOR_ROOT="$(abspath $(RAMULATOR_ROOT))" \
		-DCMAKE_BUILD_TYPE=Release

test-ramulator-dram: configure-ramulator-dram
	@cmake --build "$(RAMULATOR_DRAM_BUILD_DIR)" --parallel
	@ctest --test-dir "$(RAMULATOR_DRAM_BUILD_DIR)" --output-on-failure

lint-qisu: emit-qisu
	@(cd "$(QISU_DIR)" && $(VERILATOR) --lint-only --Wall -Wno-DECLFILENAME \
		-Wno-UNUSEDSIGNAL --top-module QuantizedIntervalSortingUnit -f filelist.f)

lint-cbru: emit-cbru
	@(cd "$(CBRU_DIR)" && $(VERILATOR) --lint-only --Wall -Wno-DECLFILENAME \
		-Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY --top-module CrossChannelBitRenderingUnit \
		-f filelist.f)

lint-cpc-reuse-control: emit-cpc-reuse-control
	@(cd "$(CPC_REUSE_CONTROL_DIR)" && $(VERILATOR) --lint-only --Wall \
		-Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY \
		--top-module PartialProductReuseControl -f filelist.f)

clean:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) clean
