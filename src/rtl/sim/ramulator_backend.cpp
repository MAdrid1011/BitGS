#include "dram_backend.h"

#include <ramulator/base/config.h>
#include <ramulator/base/factory.h>
#include <ramulator/base/request.h>
#include <ramulator/frontend/i_frontend.h>
#include <ramulator/memory_system/i_memory_system.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace bitgs::sim {
namespace {

class RamulatorDramBackend final : public DramBackend {
 public:
  RamulatorDramBackend(
      const std::filesystem::path& config,
      std::shared_ptr<BackingStore> store,
      std::size_t burst_bytes,
      std::size_t maximum_outstanding,
      std::uint64_t asic_clock_hz)
      : store_(std::move(store)),
        burst_bytes_(burst_bytes),
        maximum_outstanding_(maximum_outstanding),
        asic_clock_hz_(asic_clock_hz) {
    if (!store_ || burst_bytes_ == 0 || maximum_outstanding_ == 0 || asic_clock_hz_ == 0) {
      throw std::invalid_argument("Ramulator backend parameters must be positive");
    }
    const auto parsed = Ramulator::Config::parse_config_file(config.string());
    frontend_ = Ramulator::Factory::create_frontend(parsed);
    memory_ = Ramulator::Factory::create_memory_system(parsed);
    frontend_->connect_memory_system(memory_);
    memory_->connect_frontend(frontend_);
    transaction_bytes_ = static_cast<std::size_t>(memory_->get_tx_bytes());
    if (transaction_bytes_ == 0 || burst_bytes_ % transaction_bytes_ != 0) {
      throw std::runtime_error("the DBLU burst must contain whole Ramulator transactions");
    }
    const auto tck_ns = static_cast<long double>(memory_->get_tCK());
    if (!(tck_ns > 0.0L)) {
      throw std::runtime_error("Ramulator returned an invalid DRAM clock period");
    }
    const auto dram_hz = 1.0e9L / tck_ns;
    dram_ticks_per_asic_cycle_ = dram_hz / static_cast<long double>(asic_clock_hz_);
    stats_.burst_bytes = burst_bytes_;
    stats_.transaction_bytes = transaction_bytes_;
  }

  ~RamulatorDramBackend() override {
    frontend_->finalize();
    memory_->finalize();
    delete frontend_;
    delete memory_;
  }

  bool submit_read(std::uint64_t address, std::uint32_t tag) override {
    if (logical_reads_.size() >= maximum_outstanding_) {
      return false;
    }
    if (logical_reads_.contains(tag)) {
      throw std::invalid_argument("DRAM request tag is already outstanding");
    }
    if (address % burst_bytes_ != 0) {
      throw std::invalid_argument("DRAM burst address is not aligned");
    }
    auto logical = std::make_shared<LogicalRead>();
    logical->address = address;
    logical->tag = tag;
    logical->submit_cycle = cycle_;
    logical->remaining_fragments = burst_bytes_ / transaction_bytes_;
    if (!send_fragment(logical, address)) {
      return false;
    }
    ++stats_.submitted_bursts;
    logical_reads_.emplace(tag, logical);
    for (std::size_t offset = transaction_bytes_; offset < burst_bytes_; offset += transaction_bytes_) {
      pending_fragments_.push_back(Fragment{logical, address + offset});
    }
    return true;
  }

  void tick() override {
    ++cycle_;
    stats_.asic_cycles = cycle_;
    while (!pending_fragments_.empty()) {
      const auto fragment = pending_fragments_.front();
      if (!send_fragment(fragment.logical, fragment.address)) {
        break;
      }
      pending_fragments_.pop_front();
    }
    dram_phase_ += dram_ticks_per_asic_cycle_;
    while (dram_phase_ >= 1.0L) {
      memory_->tick();
      ++stats_.dram_ticks;
      dram_phase_ -= 1.0L;
    }
  }

  std::optional<DramCompletion> pop_completion() override {
    if (completed_.empty()) {
      return std::nullopt;
    }
    auto completion = std::move(completed_.front());
    completed_.pop_front();
    return completion;
  }

  std::uint64_t cycle() const noexcept override { return cycle_; }
  std::size_t outstanding() const noexcept override { return logical_reads_.size(); }
  DramStatistics stats() const noexcept override { return stats_; }

  std::string dump_memory_stats() const override {
    std::ostringstream oss;
    memory_->print_stats(oss);
    return oss.str();
  }

 private:
  struct LogicalRead {
    std::uint64_t address = 0;
    std::uint32_t tag = 0;
    std::uint64_t submit_cycle = 0;
    std::size_t remaining_fragments = 0;
  };

  struct Fragment {
    std::shared_ptr<LogicalRead> logical;
    std::uint64_t address;
  };

  bool send_fragment(const std::shared_ptr<LogicalRead>& logical, std::uint64_t address) {
    return frontend_->receive_external_requests(
        Ramulator::Request::Type::Read,
        static_cast<Ramulator::Addr_t>(address),
        0,
        [this, logical](Ramulator::Request&) {
          if (--logical->remaining_fragments == 0) {
            const auto latency = cycle_ - logical->submit_cycle;
            ++stats_.completed_bursts;
            stats_.total_bytes_read += burst_bytes_;
            stats_.total_latency_cycles += latency;
            stats_.min_latency_cycles = std::min(stats_.min_latency_cycles, latency);
            stats_.max_latency_cycles = std::max(stats_.max_latency_cycles, latency);
            completed_.push_back(DramCompletion{
                logical->tag,
                cycle_,
                store_->read(logical->address, burst_bytes_),
            });
            logical_reads_.erase(logical->tag);
          }
        },
        static_cast<int>(transaction_bytes_));
  }

  std::shared_ptr<BackingStore> store_;
  std::size_t burst_bytes_;
  std::size_t maximum_outstanding_;
  std::uint64_t asic_clock_hz_;
  std::size_t transaction_bytes_ = 0;
  std::uint64_t cycle_ = 0;
  DramStatistics stats_{};
  long double dram_ticks_per_asic_cycle_ = 0.0L;
  long double dram_phase_ = 0.0L;
  Ramulator::IFrontEnd* frontend_ = nullptr;
  Ramulator::IMemorySystem* memory_ = nullptr;
  std::unordered_map<std::uint32_t, std::shared_ptr<LogicalRead>> logical_reads_;
  std::deque<Fragment> pending_fragments_;
  std::deque<DramCompletion> completed_;
};

}  // namespace

std::unique_ptr<DramBackend> make_ramulator_backend(
    const std::filesystem::path& config,
    std::shared_ptr<BackingStore> store,
    std::size_t burst_bytes,
    std::size_t maximum_outstanding,
    std::uint64_t asic_clock_hz) {
  return std::make_unique<RamulatorDramBackend>(
      config,
      std::move(store),
      burst_bytes,
      maximum_outstanding,
      asic_clock_hz);
}

}  // namespace bitgs::sim
