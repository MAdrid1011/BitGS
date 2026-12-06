#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 <result-name> <input-dir> <top-module>" >&2
  echo "Required: BITGS_DC_LIBRARY; optional: BITGS_DC_HOST (for remote dc_shell), BITGS_DC_* constraints" >&2
}

if [[ $# -ne 3 ]]; then
  usage
  exit 2
fi

result_name=$1
input_dir=$2
top_module=$3

if [[ ! $result_name =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Invalid result name: $result_name" >&2
  exit 2
fi
if [[ ! $top_module =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
  echo "Invalid top module: $top_module" >&2
  exit 2
fi
if [[ ! -d $input_dir || ! -f $input_dir/filelist.f ]]; then
  echo "Input directory must contain filelist.f: $input_dir" >&2
  exit 2
fi
: "${BITGS_DC_LIBRARY:?Set BITGS_DC_LIBRARY to the TSMC 28 nm .db standard-cell library path}"

dc_host=${BITGS_DC_HOST:-}
dc_clock_ns=${BITGS_DC_CLOCK_NS:-1.0}
dc_clock_uncertainty_ns=${BITGS_DC_CLOCK_UNCERTAINTY_NS:-0.05}
dc_input_delay_ns=${BITGS_DC_INPUT_DELAY_NS:-0.05}
dc_output_delay_ns=${BITGS_DC_OUTPUT_DELAY_NS:-0.05}
dc_input_transition_ns=${BITGS_DC_INPUT_TRANSITION_NS:-0.02}
dc_output_load_pf=${BITGS_DC_OUTPUT_LOAD_PF:-0.01}
dc_toggle_rate=${BITGS_DC_TOGGLE_RATE:-0.10}
dc_static_probability=${BITGS_DC_STATIC_PROBABILITY:-0.50}
dc_max_cores=${BITGS_DC_MAX_CORES:-8}
dc_compile_effort=${BITGS_DC_COMPILE_EFFORT:-high}
dc_blackbox_globs=${BITGS_DC_BLACKBOX_GLOBS:-}

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
input_dir=$(cd "$input_dir" && pwd)
local_result_dir="$repo_root/.ae-build/dc/$result_name"
dc_script="$repo_root/src/rtl/dc/synthesize.tcl"

fingerprint=$(
  {
    find "$input_dir" -type f -print0 | sort -z | xargs -0 sha256sum
    sha256sum "$dc_script"
    printf '%s\n' \
      "$top_module" "$BITGS_DC_LIBRARY" "$dc_clock_ns" \
      "$dc_clock_uncertainty_ns" "$dc_input_delay_ns" \
      "$dc_output_delay_ns" "$dc_input_transition_ns" \
      "$dc_output_load_pf" "$dc_toggle_rate" \
      "$dc_static_probability" "$dc_compile_effort"
    printf '%s\n' "$dc_blackbox_globs"
  } | sha256sum | cut -d' ' -f1
)

mkdir -p "$local_result_dir"

if [[ -z $dc_host ]]; then
  command -v dc_shell >/dev/null 2>&1 || {
    echo "dc_shell not found in PATH; install Synopsys Design Compiler or set BITGS_DC_HOST." >&2
    exit 1
  }
  BITGS_DC_TOP="$top_module" \
    BITGS_DC_FILELIST="$input_dir/filelist.f" \
    BITGS_DC_LIBRARY="$BITGS_DC_LIBRARY" \
    BITGS_DC_REPORT_DIR="$local_result_dir" \
    BITGS_DC_CLOCK_NS="$dc_clock_ns" \
    BITGS_DC_CLOCK_UNCERTAINTY_NS="$dc_clock_uncertainty_ns" \
    BITGS_DC_INPUT_DELAY_NS="$dc_input_delay_ns" \
    BITGS_DC_OUTPUT_DELAY_NS="$dc_output_delay_ns" \
    BITGS_DC_INPUT_TRANSITION_NS="$dc_input_transition_ns" \
    BITGS_DC_OUTPUT_LOAD_PF="$dc_output_load_pf" \
    BITGS_DC_TOGGLE_RATE="$dc_toggle_rate" \
    BITGS_DC_STATIC_PROBABILITY="$dc_static_probability" \
    BITGS_DC_MAX_CORES="$dc_max_cores" \
    BITGS_DC_COMPILE_EFFORT="$dc_compile_effort" \
    BITGS_DC_BLACKBOX_GLOBS="$dc_blackbox_globs" \
    dc_shell -no_gui -f "$dc_script" > "$local_result_dir/dc.log" 2>&1
else
  remote_job_dir=".cache/bitgs-dc/$fingerprint"
  if ! ssh -o BatchMode=yes "$dc_host" "test -f '$remote_job_dir/completed.stamp'"; then
    ssh -o BatchMode=yes "$dc_host" "mkdir -p '$remote_job_dir/input' '$remote_job_dir/reports'"
    tar -C "$input_dir" -cf - . | \
      ssh -o BatchMode=yes "$dc_host" "tar -C '$remote_job_dir/input' -xf -"
    scp -q "$dc_script" "$dc_host:$remote_job_dir/synthesize.tcl"
    ssh -o BatchMode=yes "$dc_host" "bash -lc 'cd \"\$HOME/$remote_job_dir\" && \
      BITGS_DC_TOP=\"$top_module\" \
      BITGS_DC_FILELIST=\"\$HOME/$remote_job_dir/input/filelist.f\" \
      BITGS_DC_LIBRARY=\"$BITGS_DC_LIBRARY\" \
      BITGS_DC_REPORT_DIR=\"\$HOME/$remote_job_dir/reports\" \
      BITGS_DC_CLOCK_NS=\"$dc_clock_ns\" \
      BITGS_DC_CLOCK_UNCERTAINTY_NS=\"$dc_clock_uncertainty_ns\" \
      BITGS_DC_INPUT_DELAY_NS=\"$dc_input_delay_ns\" \
      BITGS_DC_OUTPUT_DELAY_NS=\"$dc_output_delay_ns\" \
      BITGS_DC_INPUT_TRANSITION_NS=\"$dc_input_transition_ns\" \
      BITGS_DC_OUTPUT_LOAD_PF=\"$dc_output_load_pf\" \
      BITGS_DC_TOGGLE_RATE=\"$dc_toggle_rate\" \
      BITGS_DC_STATIC_PROBABILITY=\"$dc_static_probability\" \
      BITGS_DC_MAX_CORES=\"$dc_max_cores\" \
      BITGS_DC_COMPILE_EFFORT=\"$dc_compile_effort\" \
      BITGS_DC_BLACKBOX_GLOBS=\"$dc_blackbox_globs\" \
      dc_shell -no_gui -f synthesize.tcl > dc.log 2>&1 && touch completed.stamp'"
  fi
  scp -q "$dc_host:$remote_job_dir/dc.log" "$local_result_dir/dc.log"
  scp -qr "$dc_host:$remote_job_dir/reports/." "$local_result_dir/"
fi

printf '%s\n' "$fingerprint" > "$local_result_dir/fingerprint.txt"
python3 "$repo_root/tools/parse_dc_reports.py" \
  --report-dir "$local_result_dir" \
  --output "$local_result_dir/metrics.json"
echo "DC reports: $local_result_dir"
