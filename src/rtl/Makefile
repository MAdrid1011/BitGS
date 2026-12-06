SBT ?= sbt
VERILATOR ?= verilator
FIRTOOL ?= firtool
FIRTOOL_DIR := $(patsubst %/,%,$(dir $(shell command -v $(FIRTOOL))))

BUILD_ROOT ?= ../../.ae-build/rtl
TOP_VERIFICATION_DIR := $(BUILD_ROOT)/top-verification
CBRU_THROUGHPUT_DIR := $(BUILD_ROOT)/cbru-throughput
CPC_REUSE_CONTROL_DIR := $(BUILD_ROOT)/cpc-reuse-control
PRODUCTION_MODULE_DIR := $(BUILD_ROOT)/production-modules
PRODUCTION_DPPA_BANK_DIR := $(BUILD_ROOT)/production-dppa-banks
PRODUCTION_ARITHMETIC_DIR := $(BUILD_ROOT)/production-arithmetic
QISU_DIR := $(BUILD_ROOT)/qisu
CBRU_DIR := $(BUILD_ROOT)/cbru

TOP_VERILATOR_DIR := $(BUILD_ROOT)/verilator
CBRU_THROUGHPUT_VERILATOR_DIR := $(BUILD_ROOT)/verilator/cbru-throughput
CPC_REUSE_CONTROL_VERILATOR_DIR := $(BUILD_ROOT)/verilator/cpc-reuse-control
RAMULATOR_DRAM_BUILD_DIR := $(BUILD_ROOT)/sim-ramulator
RAMULATOR_ROOT ?= ../../third_party/ramulator2
RAMULATOR_CONFIG ?= ../../configs/ramulator/bitgs_lpddr5.yaml
RAMULATOR_LIB_DIR := $(abspath $(RAMULATOR_ROOT))
DRAM_BACKEND_LIB := $(abspath $(RAMULATOR_DRAM_BUILD_DIR))/libbitgs_dram_backend.a

TOP_SYSTEM_TEST := $(abspath sim/bitgs_top_system_test.cpp)
CBRU_THROUGHPUT_TEST := $(abspath sim/cbru_throughput_test.cpp)
CPC_REUSE_CONTROL_TEST := $(abspath sim/partial_product_reuse_control_test.cpp)

CBRU_THROUGHPUT_INPUT_LANES ?= 1
CBRU_THROUGHPUT_CHECKER_LANES ?= 2
ABLATION_MODES := asic_base asic_dynamic_loading asic_bit_rendering asic_bitgs
CHISEL_SOURCES := $(shell find src/main/scala -type f -name '*.scala') build.sbt project/build.properties

TOP_VERIFICATION_STAMP := $(TOP_VERIFICATION_DIR)/.elaborated
CBRU_THROUGHPUT_STAMP := $(CBRU_THROUGHPUT_DIR)/.elaborated
CPC_REUSE_STAMP := $(CPC_REUSE_CONTROL_DIR)/.elaborated

.PHONY: check compile test check-architecture-contract \
	emit-architecture-contract emit-top-verification-ablations \
	emit-cbru-throughput-ablations emit-cpc-reuse-control emit-synthesis \
	build-ramulator-dram verilate-top-system test-top-system \
	verilate-cbru-throughput test-cbru-throughput \
	verilate-cpc-reuse-control test-cpc-reuse-control \
	test-ramulator-dram clean

check: compile check-architecture-contract test
	@python3 ../../tools/evaluate_rtl.py

compile:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) compile

test: test-top-system test-cbru-throughput test-cpc-reuse-control test-ramulator-dram

emit-architecture-contract:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitArchitectureContract"

check-architecture-contract: emit-architecture-contract
	@python3 ../../tools/check_rtl_contract.py

$(TOP_VERIFICATION_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.EmitBitGSVerificationAblations"
	@touch "$@"

emit-top-verification-ablations: $(TOP_VERIFICATION_STAMP)

$(CBRU_THROUGHPUT_STAMP): $(CHISEL_SOURCES)
	@BITGS_CBRU_THROUGHPUT_INPUT_LANES="$(CBRU_THROUGHPUT_INPUT_LANES)" \
		BITGS_CBRU_THROUGHPUT_CHECKER_LANES="$(CBRU_THROUGHPUT_CHECKER_LANES)" \
		CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" \
		$(SBT) "runMain bitgs.rtl.cbru.EmitCbruThroughputAblations"
	@touch "$@"

emit-cbru-throughput-ablations: $(CBRU_THROUGHPUT_STAMP)

$(CPC_REUSE_STAMP): $(CHISEL_SOURCES)
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) "runMain bitgs.rtl.cbru.EmitPartialProductReuseControl"
	@touch "$@"

emit-cpc-reuse-control: $(CPC_REUSE_STAMP)

# Emit production SystemVerilog blocks for Synopsys DC 28 nm synthesis.
emit-synthesis:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) \
		"runMain bitgs.rtl.EmitProductionConditionalModules" \
		"runMain bitgs.rtl.EmitProductionDppaBanks" \
		"runMain bitgs.rtl.EmitProductionArithmetic" \
		"runMain bitgs.rtl.qisu.EmitQisu" \
		"runMain bitgs.rtl.cbru.EmitCbru" \
		"runMain bitgs.rtl.cbru.EmitPartialProductReuseControl"

build-ramulator-dram:
	@cmake -S sim -B "$(RAMULATOR_DRAM_BUILD_DIR)" \
		-DBITGS_ENABLE_RAMULATOR=ON \
		-DRAMULATOR_ROOT="$(abspath $(RAMULATOR_ROOT))" \
		-DCMAKE_BUILD_TYPE=Release
	@cmake --build "$(RAMULATOR_DRAM_BUILD_DIR)" --parallel

verilate-top-system: emit-top-verification-ablations build-ramulator-dram
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		(mkdir -p "$(TOP_VERILATOR_DIR)/system-$$mode"; \
		cd "$(TOP_VERIFICATION_DIR)/$$mode" && \
		$(VERILATOR) --cc --exe --build -j 2 --assert --top-module BitGSTop \
			-f filelist.f "$(TOP_SYSTEM_TEST)" \
			--Mdir "$(abspath $(TOP_VERILATOR_DIR)/system-$$mode)" \
			-CFLAGS '-std=c++20 -O2 -Wall -Wextra -Werror -Wno-pedantic -Wno-format -DBITGS_HAS_RAMULATOR=1 -I$(abspath sim)' \
			-LDFLAGS '$(DRAM_BACKEND_LIB) -L$(RAMULATOR_LIB_DIR) -lramulator -Wl,-rpath,$(RAMULATOR_LIB_DIR)') & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do wait $$pid || status=1; done; exit $$status

test-top-system: verilate-top-system
	@pids=""; status=0; for mode in $(ABLATION_MODES); do \
		"$(TOP_VERILATOR_DIR)/system-$$mode/VBitGSTop" \
			--output-ppm "$(TOP_VERILATOR_DIR)/system-$$mode/fixture.ppm" \
			--ramulator-config "$(abspath $(RAMULATOR_CONFIG))" \
			--stats-out "$(TOP_VERILATOR_DIR)/system-$$mode/ramulator_stats.yaml" & pids="$$pids $$!"; \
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

test-ramulator-dram: build-ramulator-dram
	@ctest --test-dir "$(RAMULATOR_DRAM_BUILD_DIR)" --output-on-failure

clean:
	@CHISEL_FIRTOOL_PATH="$(FIRTOOL_DIR)" $(SBT) clean
