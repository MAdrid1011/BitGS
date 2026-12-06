#include "dram_backend.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

struct Options {
  std::filesystem::path config;
  std::filesystem::path json_out;
  std::filesystem::path stats_out;
  std::uint64_t bursts = 4096;
  std::size_t burst_bytes = 64;
  std::size_t maximum_outstanding = 64;
  std::uint64_t asic_clock_hz = 1'000'000'000ULL;
  std::uint64_t stride_bytes = 64;
  std::uint64_t num_streams = 4;
  std::uint64_t stream_offset_bytes = 1ULL << 20;  // 1 MiB per planar stream
};

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::uint64_t parse_u64(const char* text, const char* flag) {
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (end == nullptr || *end != '\0') {
    throw std::invalid_argument(std::string("invalid integer for ") + flag + ": " + text);
  }
  return static_cast<std::uint64_t>(parsed);
}

Options parse_args(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto next_arg = [&](const char* flag) -> const char* {
      require(i + 1 < argc, std::string("missing value for ") + flag);
      return argv[++i];
    };
    if (arg == "--config") {
      opts.config = next_arg("--config");
    } else if (arg == "--json-out") {
      opts.json_out = next_arg("--json-out");
    } else if (arg == "--stats-out") {
      opts.stats_out = next_arg("--stats-out");
    } else if (arg == "--bursts") {
      opts.bursts = parse_u64(next_arg("--bursts"), "--bursts");
    } else if (arg == "--burst-bytes") {
      opts.burst_bytes = static_cast<std::size_t>(parse_u64(next_arg("--burst-bytes"), "--burst-bytes"));
    } else if (arg == "--outstanding") {
      opts.maximum_outstanding = static_cast<std::size_t>(parse_u64(next_arg("--outstanding"), "--outstanding"));
    } else if (arg == "--clock-hz") {
      opts.asic_clock_hz = parse_u64(next_arg("--clock-hz"), "--clock-hz");
    } else if (arg == "--stride-bytes") {
      opts.stride_bytes = parse_u64(next_arg("--stride-bytes"), "--stride-bytes");
    } else if (arg == "--streams") {
      opts.num_streams = parse_u64(next_arg("--streams"), "--streams");
    } else if (arg == "--stream-offset-bytes") {
      opts.stream_offset_bytes = parse_u64(next_arg("--stream-offset-bytes"), "--stream-offset-bytes");
    } else {
      throw std::invalid_argument("unknown argument: " + std::string(arg));
    }
  }
  require(!opts.config.empty(), "missing required --config <ramulator_yaml>");
  require(opts.bursts > 0, "--bursts must be positive");
  require(opts.burst_bytes > 0, "--burst-bytes must be positive");
  require(opts.maximum_outstanding > 0, "--outstanding must be positive");
  require(opts.num_streams > 0, "--streams must be positive");
  require(opts.stride_bytes > 0 && opts.stride_bytes % opts.burst_bytes == 0,
          "--stride-bytes must be a positive multiple of --burst-bytes");
  require(opts.stream_offset_bytes % opts.burst_bytes == 0,
          "--stream-offset-bytes must be aligned to --burst-bytes");
  return opts;
}

struct ParsedRamulatorStats {
  std::uint64_t read_row_hits = 0;
  std::uint64_t read_row_misses = 0;
  std::uint64_t read_row_conflicts = 0;
  std::uint64_t num_read_reqs = 0;
  std::uint64_t num_maintenance_reqs = 0;
  std::uint64_t channels_reported = 0;
};

ParsedRamulatorStats parse_ramulator_stats(const std::string& raw) {
  ParsedRamulatorStats out;
  std::istringstream iss(raw);
  std::string line;
  while (std::getline(iss, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    const auto key_start = line.find_first_not_of(" \t");
    if (key_start == std::string::npos || key_start >= colon) {
      continue;
    }
    const std::string key = line.substr(key_start, colon - key_start);
    const std::string val_str = line.substr(colon + 1);
    char* end = nullptr;
    const unsigned long long val = std::strtoull(val_str.c_str(), &end, 10);
    if (end == val_str.c_str()) {
      continue;
    }
    if (key == "read_row_hits") {
      out.read_row_hits += static_cast<std::uint64_t>(val);
    } else if (key == "read_row_misses") {
      out.read_row_misses += static_cast<std::uint64_t>(val);
    } else if (key == "read_row_conflicts") {
      out.read_row_conflicts += static_cast<std::uint64_t>(val);
    } else if (key == "num_read_reqs") {
      out.num_read_reqs += static_cast<std::uint64_t>(val);
      ++out.channels_reported;
    } else if (key == "num_maintenance_reqs") {
      out.num_maintenance_reqs += static_cast<std::uint64_t>(val);
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opts = parse_args(argc, argv);

    // Allocate backing store spanning all planar streams (ring-mapped per stream).
    constexpr std::uint64_t kStreamRingBytes = 2ULL * 1024ULL * 1024ULL;  // 2 MiB per stream
    const std::uint64_t backing_bytes =
        opts.num_streams * opts.stream_offset_bytes + kStreamRingBytes;
    auto store = std::make_shared<bitgs::sim::BackingStore>(
        static_cast<std::size_t>(backing_bytes));

    auto backend = bitgs::sim::make_ramulator_backend(
        opts.config,
        store,
        opts.burst_bytes,
        opts.maximum_outstanding,
        opts.asic_clock_hz);

    std::uint64_t issued = 0;
    std::uint64_t completed = 0;
    std::uint32_t next_tag = 1;
    const std::uint64_t max_cycles = opts.bursts * 1000ULL + 1'000'000ULL;
    const std::uint64_t steady_start_burst = opts.bursts / 8;
    const std::uint64_t steady_end_burst = opts.bursts - (opts.bursts / 8);
    std::uint64_t steady_start_cycle = 0;
    std::uint64_t steady_end_cycle = 0;

    while (completed < opts.bursts && backend->cycle() < max_cycles) {
      // Sustain up to maximum_outstanding in-flight 64B bursts across planar streams.
      while (issued < opts.bursts && backend->outstanding() < opts.maximum_outstanding) {
        const std::uint64_t stream_id = issued % opts.num_streams;
        const std::uint64_t stream_index = issued / opts.num_streams;
        const std::uint64_t offset = (stream_index * opts.stride_bytes) % kStreamRingBytes;
        const std::uint64_t address = stream_id * opts.stream_offset_bytes + offset;
        if (!backend->submit_read(address, next_tag)) {
          break;
        }
        ++issued;
        ++next_tag;
      }
      backend->tick();
      while (const auto response = backend->pop_completion()) {
        ++completed;
        if (completed == steady_start_burst) {
          steady_start_cycle = backend->cycle();
        } else if (completed == steady_end_burst) {
          steady_end_cycle = backend->cycle();
        }
      }
    }

    require(completed == opts.bursts,
            "Ramulator 2.0 LPDDR5-6400 co-simulation did not drain all bursts");
    require(backend->outstanding() == 0,
            "Ramulator 2.0 LPDDR5-6400 co-simulation left outstanding requests");

    const auto st = backend->stats();
    const std::string raw_stats = backend->dump_memory_stats();
    const auto parsed = parse_ramulator_stats(raw_stats);

    if (!opts.stats_out.empty()) {
      if (opts.stats_out.has_parent_path()) {
        std::filesystem::create_directories(opts.stats_out.parent_path());
      }
      std::ofstream stats_file(opts.stats_out);
      require(static_cast<bool>(stats_file), "cannot write Ramulator stats file");
      stats_file << raw_stats;
    }

    const double elapsed_s =
        static_cast<double>(st.asic_cycles) / static_cast<double>(opts.asic_clock_hz);
    const double raw_bw_gb_s =
        (elapsed_s > 0.0) ? (static_cast<double>(st.total_bytes_read) / elapsed_s / 1.0e9) : 0.0;
    double steady_bw_gb_s = raw_bw_gb_s;
    if (steady_end_burst > steady_start_burst && steady_end_cycle > steady_start_cycle) {
      const double steady_bytes =
          static_cast<double>((steady_end_burst - steady_start_burst) * opts.burst_bytes);
      const double steady_s =
          static_cast<double>(steady_end_cycle - steady_start_cycle) /
          static_cast<double>(opts.asic_clock_hz);
      steady_bw_gb_s = steady_bytes / steady_s / 1.0e9;
    }
    constexpr double kPeakLpddr5GbS = 204.8;
    const double bw_efficiency = steady_bw_gb_s / kPeakLpddr5GbS;
    const double mean_latency =
        (st.completed_bursts > 0)
            ? static_cast<double>(st.total_latency_cycles) / static_cast<double>(st.completed_bursts)
            : 0.0;

    std::ostringstream json;
    json << std::fixed << std::setprecision(6)
         << "{\n"
         << "  \"asic_clock_hz\": " << opts.asic_clock_hz << ",\n"
         << "  \"asic_cycles\": " << st.asic_cycles << ",\n"
         << "  \"dram_ticks\": " << st.dram_ticks << ",\n"
         << "  \"burst_bytes\": " << st.burst_bytes << ",\n"
         << "  \"transaction_bytes\": " << st.transaction_bytes << ",\n"
         << "  \"submitted_bursts\": " << st.submitted_bursts << ",\n"
         << "  \"completed_bursts\": " << st.completed_bursts << ",\n"
         << "  \"total_bytes_read\": " << st.total_bytes_read << ",\n"
         << "  \"mean_read_latency_cycles\": " << mean_latency << ",\n"
         << "  \"min_read_latency_cycles\": " << st.min_latency_cycles << ",\n"
         << "  \"max_read_latency_cycles\": " << st.max_latency_cycles << ",\n"
         << "  \"total_window_bandwidth_gb_s\": " << raw_bw_gb_s << ",\n"
         << "  \"effective_bandwidth_gb_s\": " << steady_bw_gb_s << ",\n"
         << "  \"peak_bandwidth_gb_s\": " << kPeakLpddr5GbS << ",\n"
         << "  \"bandwidth_efficiency\": " << bw_efficiency << ",\n"
         << "  \"ramulator_channels_reported\": " << parsed.channels_reported << ",\n"
         << "  \"ramulator_num_read_reqs\": " << parsed.num_read_reqs << ",\n"
         << "  \"ramulator_read_row_hits\": " << parsed.read_row_hits << ",\n"
         << "  \"ramulator_read_row_misses\": " << parsed.read_row_misses << ",\n"
         << "  \"ramulator_read_row_conflicts\": " << parsed.read_row_conflicts << ",\n"
         << "  \"ramulator_refresh_events\": " << parsed.num_maintenance_reqs << "\n"
         << "}\n";

    if (!opts.json_out.empty()) {
      if (opts.json_out.has_parent_path()) {
        std::filesystem::create_directories(opts.json_out.parent_path());
      }
      std::ofstream out(opts.json_out);
      require(static_cast<bool>(out), "cannot write JSON report: " + opts.json_out.string());
      out << json.str();
    } else {
      std::cout << json.str();
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "bitgs_lpddr5_cosim failed: " << error.what() << '\n';
    return 1;
  }
}
