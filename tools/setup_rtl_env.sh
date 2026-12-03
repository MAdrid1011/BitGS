#!/usr/bin/env bash
set -euo pipefail

readonly SBT_VERSION="1.12.4"
readonly SBT_LAUNCHER_SHA256="45eb459f46b234ccdfe4a16c6863dc5a793ac5f71acc2412a2b2b5b176461104"
readonly FIRTOOL_VERSION="1.162.0"
readonly CIRCT_COMMIT="fa4f662cbe710906347fac795c581a06c6b99757"
readonly CIRCT_TAG="firtool-${FIRTOOL_VERSION}"
readonly REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly USER_DATA_DIRECTORY="${XDG_DATA_HOME:-${HOME}/.local/share}"
readonly USER_BINARY_DIRECTORY="${XDG_BIN_HOME:-${HOME}/.local/bin}"
readonly TOOLCHAIN_CACHE_DIRECTORY="${XDG_CACHE_HOME:-${HOME}/.cache}/bitgs-rtl"
readonly BUILD_JOBS="${BITGS_RTL_BUILD_JOBS:-$(nproc)}"

require_commands() {
  local missing=0
  local command_name
  for command_name in java javac clang-18 clang++-18 cmake ninja git wget verilator llvm-config-18; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
      printf 'missing required command: %s\n' "${command_name}" >&2
      missing=1
    fi
  done
  if ((missing != 0)); then
    printf 'install the Ubuntu packages listed in environment/README.md\n' >&2
    exit 1
  fi
}

install_sbt() {
  local launcher_path="${USER_DATA_DIRECTORY}/sbt-launch-${SBT_VERSION}.jar"
  local download_path="${launcher_path}.download"
  local wrapper_path="${USER_BINARY_DIRECTORY}/sbt"
  local wrapper_source="${TOOLCHAIN_CACHE_DIRECTORY}/sbt-wrapper"

  mkdir -p "${USER_DATA_DIRECTORY}" "${USER_BINARY_DIRECTORY}" "${TOOLCHAIN_CACHE_DIRECTORY}"
  if [[ ! -f "${launcher_path}" ]]; then
    wget -q -O "${download_path}" \
      "https://repo1.maven.org/maven2/org/scala-sbt/sbt-launch/${SBT_VERSION}/sbt-launch-${SBT_VERSION}.jar"
    printf '%s  %s\n' "${SBT_LAUNCHER_SHA256}" "${download_path}" | sha256sum --check --status
    mv "${download_path}" "${launcher_path}"
  else
    printf '%s  %s\n' "${SBT_LAUNCHER_SHA256}" "${launcher_path}" | sha256sum --check --status
  fi

  printf '%s\n' \
    '#!/bin/sh' \
    'set -eu' \
    "exec java \${JAVA_OPTS:-} -Dsbt.version=${SBT_VERSION} -jar \"${launcher_path}\" \"\$@\"" \
    >"${wrapper_source}"
  install -m 0755 "${wrapper_source}" "${wrapper_path}"
}

firtool_matches() {
  command -v firtool >/dev/null 2>&1 && \
    firtool --version 2>&1 | grep -q "CIRCT firtool-${FIRTOOL_VERSION}"
}

install_firtool() {
  if firtool_matches; then
    return
  fi

  local source_directory="${TOOLCHAIN_CACHE_DIRECTORY}/circt-${FIRTOOL_VERSION}"
  local build_directory="${TOOLCHAIN_CACHE_DIRECTORY}/circt-build-${FIRTOOL_VERSION}"
  local installed_firtool="${USER_BINARY_DIRECTORY}/firtool"

  mkdir -p "${TOOLCHAIN_CACHE_DIRECTORY}" "${USER_BINARY_DIRECTORY}"
  if [[ ! -d "${source_directory}/.git" ]]; then
    git clone --depth 1 --branch "${CIRCT_TAG}" \
      https://github.com/llvm/circt.git "${source_directory}"
  fi
  if [[ "$(git -C "${source_directory}" rev-parse HEAD)" != "${CIRCT_COMMIT}" ]]; then
    printf 'unexpected CIRCT commit in %s\n' "${source_directory}" >&2
    exit 1
  fi
  git -C "${source_directory}" submodule update --init --depth 1 llvm

  cmake -G Ninja "${source_directory}/llvm/llvm" -B "${build_directory}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang-18 \
    -DCMAKE_CXX_COMPILER=clang++-18 \
    -DLLVM_USE_LINKER=lld \
    -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DLLVM_TARGETS_TO_BUILD=host \
    -DLLVM_ENABLE_PROJECTS=mlir \
    -DLLVM_EXTERNAL_PROJECTS=circt \
    -DLLVM_EXTERNAL_CIRCT_SOURCE_DIR="${source_directory}" \
    -DLLVM_INCLUDE_TESTS=OFF \
    -DMLIR_INCLUDE_TESTS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_ENABLE_BINDINGS=OFF \
    -DLLVM_ENABLE_OCAMLDOC=OFF \
    -DLLVM_ENABLE_TERMINFO=OFF \
    -DCIRCT_RELEASE_TAG_ENABLED=ON \
    -DCIRCT_RELEASE_TAG=firtool
  ninja -C "${build_directory}" bin/firtool -j "${BUILD_JOBS}"
  install -m 0755 "${build_directory}/bin/firtool" "${installed_firtool}"

  if ! firtool_matches; then
    printf 'installed firtool does not report the expected version\n' >&2
    exit 1
  fi
}

main() {
  export PATH="${USER_BINARY_DIRECTORY}:${PATH}"
  require_commands
  install_sbt
  install_firtool
  make -C "${REPOSITORY_ROOT}" rtl-check
}

main "$@"
