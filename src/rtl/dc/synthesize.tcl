proc required_env {name} {
  if {![info exists ::env($name)] || $::env($name) eq ""} {
    error "Required environment variable $name is not set"
  }
  return $::env($name)
}

proc optional_env {name default_value} {
  if {[info exists ::env($name)] && $::env($name) ne ""} {
    return $::env($name)
  }
  return $default_value
}

set top_name [required_env BITGS_DC_TOP]
set filelist_path [file normalize [required_env BITGS_DC_FILELIST]]
set target_library_path [file normalize [required_env BITGS_DC_LIBRARY]]
set report_directory [file normalize [required_env BITGS_DC_REPORT_DIR]]
set clock_period_ns [optional_env BITGS_DC_CLOCK_NS 1.0]
set clock_uncertainty_ns [optional_env BITGS_DC_CLOCK_UNCERTAINTY_NS 0.05]
set input_delay_ns [optional_env BITGS_DC_INPUT_DELAY_NS 0.05]
set output_delay_ns [optional_env BITGS_DC_OUTPUT_DELAY_NS 0.05]
set input_transition_ns [optional_env BITGS_DC_INPUT_TRANSITION_NS 0.02]
set output_load_pf [optional_env BITGS_DC_OUTPUT_LOAD_PF 0.01]
set toggle_rate [optional_env BITGS_DC_TOGGLE_RATE 0.10]
set static_probability [optional_env BITGS_DC_STATIC_PROBABILITY 0.50]
set maximum_cores [optional_env BITGS_DC_MAX_CORES 8]
set compile_effort [optional_env BITGS_DC_COMPILE_EFFORT high]
set additional_blackbox_globs [optional_env BITGS_DC_BLACKBOX_GLOBS ""]

file mkdir $report_directory
set_host_options -max_cores $maximum_cores
set_app_var target_library [list $target_library_path]
set_app_var link_library [list * $target_library_path]
set_app_var hdlin_infer_multibit default_all
set_app_var compile_seqmap_propagate_constants true

set source_directory [file dirname $filelist_path]
set file_handle [open $filelist_path r]
set source_files {}
while {[gets $file_handle source_line] >= 0} {
  set source_line [string trim $source_line]
  if {$source_line eq "" || [string index $source_line 0] eq "#"} {
    continue
  }
  if {[string match "verification/*" $source_line] ||
      [string match "*/verification/*" $source_line]} {
    continue
  }
  lappend source_files [file normalize [file join $source_directory $source_line]]
}
close $file_handle

if {[llength $source_files] == 0} {
  error "No SystemVerilog sources were listed in $filelist_path"
}

if {![analyze -format sverilog -define SYNTHESIS $source_files]} {
  error "SystemVerilog analysis failed"
}
elaborate $top_name
current_design $top_name
link

# SRAM arrays remain explicit replacement boundaries in the Chisel RTL. The
# standard-cell run measures logic only; SRAM area and power are added from the
# same CACTI methodology used by DeGS.
foreach_in_collection memory_design [get_designs -quiet {storage_* ram_*}] {
  set_attribute $memory_design dynamic_blackbox true
  set_dont_touch $memory_design
}
if {$additional_blackbox_globs ne ""} {
  foreach design_glob [split $additional_blackbox_globs ","] {
    set design_glob [string trim $design_glob]
    if {$design_glob eq ""} {
      continue
    }
    foreach_in_collection blackbox_design [get_designs -quiet $design_glob] {
      if {[get_object_name $blackbox_design] eq $top_name} {
        error "Top-level design cannot be black-boxed: $top_name"
      }
      set_attribute $blackbox_design dynamic_blackbox true
      set_dont_touch $blackbox_design
    }
  }
}
link

set clock_ports [get_ports -quiet clock]
if {[sizeof_collection $clock_ports] != 1} {
  error "Expected exactly one top-level clock port named clock"
}
create_clock -name core_clock -period $clock_period_ns $clock_ports
set_clock_uncertainty $clock_uncertainty_ns [get_clocks core_clock]
set_dont_touch_network [get_clocks core_clock]
set_input_transition $input_transition_ns [remove_from_collection [all_inputs] $clock_ports]
set_input_delay $input_delay_ns -clock core_clock [remove_from_collection [all_inputs] $clock_ports]
set_output_delay $output_delay_ns -clock core_clock [all_outputs]
set_load $output_load_pf [all_outputs]

set reset_ports [get_ports -quiet reset]
if {[sizeof_collection $reset_ports] == 1} {
  set_false_path -from $reset_ports
}

set_switching_activity \
  -static_probability $static_probability \
  -toggle_rate $toggle_rate \
  [remove_from_collection [all_inputs] $clock_ports]

set_fix_multiple_port_nets -all -buffer_constants
set_max_area 0
if {$compile_effort eq "fast"} {
  compile -map_effort medium -area_effort medium
} elseif {$compile_effort eq "medium"} {
  compile_ultra -no_autoungroup
} elseif {$compile_effort eq "high"} {
  compile_ultra -timing_high_effort_script -no_autoungroup
} elseif {$compile_effort eq "high_flatten"} {
  compile_ultra -timing_high_effort_script
} else {
  error "BITGS_DC_COMPILE_EFFORT must be fast, medium, high, or high_flatten"
}

redirect -file [file join $report_directory check_design.rpt] {
  check_design
}
redirect -file [file join $report_directory qor.rpt] {
  report_qor -significant_digits 4
}
redirect -file [file join $report_directory area.rpt] {
  report_area -hierarchy
}
redirect -file [file join $report_directory timing.rpt] {
  report_timing -delay_type max -max_paths 20 -nworst 2 -significant_digits 4
}
redirect -file [file join $report_directory power.rpt] {
  report_power -hierarchy -levels 3 -significant_digits 6
}
redirect -file [file join $report_directory references.rpt] {
  report_reference -hierarchy
}
redirect -file [file join $report_directory resources.rpt] {
  report_resources -hierarchy
}

write -format ddc -hierarchy -output [file join $report_directory ${top_name}.ddc]
write -format verilog -hierarchy -output [file join $report_directory ${top_name}.mapped.v]

set timing_path [get_timing_paths -delay_type max -max_paths 1]
set timing_slack [get_attribute $timing_path slack]
set summary_handle [open [file join $report_directory summary.tsv] w]
puts $summary_handle "metric\tvalue"
puts $summary_handle "top\t$top_name"
puts $summary_handle "clock_period_ns\t$clock_period_ns"
puts $summary_handle "timing_slack_ns\t$timing_slack"
puts $summary_handle "target_library\t$target_library_path"
close $summary_handle

exit
