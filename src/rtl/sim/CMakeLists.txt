cmake_minimum_required(VERSION 3.20)
project(BitGSRtlSimulation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(bitgs_dram_backend STATIC dram_backend.cpp)
target_include_directories(bitgs_dram_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(bitgs_dram_backend PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(dram_backend_test dram_backend_test.cpp)
target_link_libraries(dram_backend_test PRIVATE bitgs_dram_backend)
target_compile_options(dram_backend_test PRIVATE -Wall -Wextra -Wpedantic -Werror)

option(BITGS_ENABLE_RAMULATOR "Build the Ramulator timing backend" OFF)
if(BITGS_ENABLE_RAMULATOR)
  if(NOT DEFINED RAMULATOR_ROOT)
    message(FATAL_ERROR "RAMULATOR_ROOT must name the pinned Ramulator 2 source tree")
  endif()
  set(RAMULATOR_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
  add_subdirectory(${RAMULATOR_ROOT} ${CMAKE_BINARY_DIR}/ramulator2 EXCLUDE_FROM_ALL)
  target_sources(bitgs_dram_backend PRIVATE ramulator_backend.cpp)
  target_include_directories(bitgs_dram_backend SYSTEM PRIVATE ${RAMULATOR_ROOT}/src)
  target_link_libraries(bitgs_dram_backend PUBLIC ramulator)

  add_executable(ramulator_backend_test ramulator_backend_test.cpp)
  target_link_libraries(ramulator_backend_test PRIVATE bitgs_dram_backend)
  target_compile_options(ramulator_backend_test PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(bitgs_lpddr5_cosim bitgs_lpddr5_cosim.cpp)
  target_link_libraries(bitgs_lpddr5_cosim PRIVATE bitgs_dram_backend)
  target_compile_options(bitgs_lpddr5_cosim PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

enable_testing()
add_test(NAME dram_backend_test COMMAND dram_backend_test)
if(BITGS_ENABLE_RAMULATOR)
  add_test(
    NAME ramulator_backend_test
    COMMAND ramulator_backend_test ${CMAKE_SOURCE_DIR}/../../../configs/ramulator/bitgs_lpddr5.yaml)
  add_test(
    NAME bitgs_lpddr5_cosim_smoke
    COMMAND bitgs_lpddr5_cosim
      --config ${CMAKE_SOURCE_DIR}/../../../configs/ramulator/bitgs_lpddr5.yaml
      --bursts 1024
      --outstanding 64)
endif()
