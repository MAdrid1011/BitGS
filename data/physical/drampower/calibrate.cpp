#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <DRAMPower/command/Command.h>
#include <DRAMPower/memspec/MemSpecLPDDR5.h>
#include <DRAMPower/standards/lpddr5/LPDDR5.h>
#include <DRAMUtils/config/toggling_rate.h>
#include <DRAMUtils/memspec/MemSpec.h>

using DRAMPower::CmdType;
using DRAMPower::Command;
using DRAMPower::LPDDR5;
using DRAMPower::MemSpecLPDDR5;
using DRAMPower::TargetCoordinate;
using DRAMPower::timestamp_t;

namespace {

constexpr double kTckSeconds = 1.25e-9;
constexpr std::size_t kReadsPerRow = 128;
constexpr std::size_t kReadBits = 64 * 8;
constexpr timestamp_t kRcd = 15;
constexpr timestamp_t kReadSpacing = 4;
constexpr timestamp_t kRtp = 8;
constexpr timestamp_t kRp = 15;
constexpr timestamp_t kRfc = 168;
constexpr timestamp_t kRefi = 3125;
constexpr std::size_t kRows = 256;

LPDDR5 make_dram(const MemSpecLPDDR5& spec) {
  using DRAMUtils::Config::ToggleRateDefinition;
  using DRAMUtils::Config::TogglingRateIdlePattern;
  const ToggleRateDefinition toggle_rate{
      0.5, 0.5, 0.5, 0.5,
      TogglingRateIdlePattern::L,
      TogglingRateIdlePattern::L,
  };
  return LPDDR5(spec, DRAMPower::config::SimConfig{toggle_rate});
}

double idle_energy(const MemSpecLPDDR5& spec, timestamp_t cycles) {
  auto dram = make_dram(spec);
  dram.doCommand({cycles, CmdType::END_OF_SIMULATION});
  return dram.getTotalEnergy(cycles);
}

struct TraceResult {
  double energy_j;
  timestamp_t cycles;
  std::size_t reads;
};

TraceResult stream_energy(const MemSpecLPDDR5& spec) {
  auto dram = make_dram(spec);
  timestamp_t time = 0;
  for (std::size_t row = 0; row < kRows; ++row) {
    const std::size_t bank = row % 16;
    const std::size_t rank = (row / 16) % 2;
    dram.doCommand({time, CmdType::ACT, {bank, 0, rank, row}});
    timestamp_t rd_time = time + kRcd;
    for (std::size_t read = 0; read < kReadsPerRow; ++read) {
      dram.doCommand({rd_time, CmdType::RD,
                      {bank, 0, rank, row, read * 32}, nullptr, kReadBits});
      rd_time += kReadSpacing;
    }
    const timestamp_t pre_time = rd_time + kRtp;
    dram.doCommand({pre_time, CmdType::PRE, {bank, 0, rank, row}});
    time = pre_time + kRp;
  }
  dram.doCommand({time, CmdType::END_OF_SIMULATION});
  return {dram.getTotalEnergy(time), time, kRows * kReadsPerRow};
}

TraceResult refresh_energy(const MemSpecLPDDR5& spec) {
  auto dram = make_dram(spec);
  dram.doCommand({0, CmdType::REFA, {0, 0, 0}});
  dram.doCommand({0, CmdType::REFA, {0, 0, 1}});
  dram.doCommand({kRfc, CmdType::END_OF_SIMULATION});
  return {dram.getTotalEnergy(kRfc), kRfc, 0};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: calibrate MEMSPEC.json\n";
    return 2;
  }
  const auto parsed = DRAMUtils::parse_memspec_from_file(
      std::filesystem::path(argv[1]));
  if (!parsed) {
    throw std::runtime_error("unable to parse LPDDR5 memspec");
  }
  const auto spec = MemSpecLPDDR5::from_memspec(*parsed);

  const timestamp_t idle_cycles = 1'000'000;
  const double idle_j = idle_energy(spec, idle_cycles);
  const double idle_power_w_per_channel = idle_j / (idle_cycles * kTckSeconds);

  const auto stream = stream_energy(spec);
  const double stream_idle_j = idle_power_w_per_channel * stream.cycles * kTckSeconds;
  const double incremental_read_j =
      (stream.energy_j - stream_idle_j) / static_cast<double>(stream.reads);

  const auto refresh = refresh_energy(spec);
  const double refresh_idle_j = idle_power_w_per_channel * refresh.cycles * kTckSeconds;
  const double incremental_refresh_j = refresh.energy_j - refresh_idle_j;

  std::cout << std::setprecision(17)
            << "{\n"
            << "  \"drampower_version\": \"6.3.1\",\n"
            << "  \"tck_seconds\": " << kTckSeconds << ",\n"
            << "  \"channels\": 16,\n"
            << "  \"ranks_per_channel\": 2,\n"
            << "  \"burst_bytes\": 64,\n"
            << "  \"reads_per_activation\": " << kReadsPerRow << ",\n"
            << "  \"refresh_interval_cycles\": " << kRefi << ",\n"
            << "  \"idle_power_w_per_channel\": " << idle_power_w_per_channel << ",\n"
            << "  \"incremental_read_j_per_64b_burst\": " << incremental_read_j << ",\n"
            << "  \"incremental_refresh_j_per_channel_event\": " << incremental_refresh_j << ",\n"
            << "  \"stream_trace_cycles\": " << stream.cycles << ",\n"
            << "  \"stream_trace_reads\": " << stream.reads << "\n"
            << "}\n";
}
