#include "dram_backend.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace bitgs::sim {

BackingStore::BackingStore(std::size_t bytes) : bytes_(bytes) {}

std::shared_ptr<BackingStore> BackingStore::load(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("cannot open backing-store image: " + path.string());
  }
  const auto end = input.tellg();
  if (end < 0) {
    throw std::runtime_error("cannot determine backing-store image size: " + path.string());
  }
  auto store = std::make_shared<BackingStore>(static_cast<std::size_t>(end));
  input.seekg(0);
  input.read(
      reinterpret_cast<char*>(store->bytes_.data()),
      static_cast<std::streamsize>(store->bytes_.size()));
  if (!input) {
    throw std::runtime_error("cannot read complete backing-store image: " + path.string());
  }
  return store;
}

void BackingStore::write(std::uint64_t address, std::span<const std::byte> data) {
  const auto end = address + data.size();
  if (end < address) {
    throw std::overflow_error("backing-store write address overflow");
  }
  if (end > bytes_.size()) {
    bytes_.resize(static_cast<std::size_t>(end));
  }
  std::copy(data.begin(), data.end(), bytes_.begin() + static_cast<std::ptrdiff_t>(address));
}

std::vector<std::byte> BackingStore::read(std::uint64_t address, std::size_t bytes) const {
  const auto end = address + bytes;
  if (end < address || end > bytes_.size()) {
    throw std::out_of_range("backing-store read exceeds the memory image");
  }
  return std::vector<std::byte>(
      bytes_.begin() + static_cast<std::ptrdiff_t>(address),
      bytes_.begin() + static_cast<std::ptrdiff_t>(end));
}

std::size_t BackingStore::size() const noexcept { return bytes_.size(); }

FunctionalDramBackend::FunctionalDramBackend(
    std::shared_ptr<BackingStore> store,
    std::size_t burst_bytes,
    std::uint64_t latency_cycles,
    std::size_t maximum_outstanding)
    : store_(std::move(store)),
      burst_bytes_(burst_bytes),
      latency_cycles_(latency_cycles),
      maximum_outstanding_(maximum_outstanding) {
  if (!store_ || burst_bytes_ == 0 || latency_cycles_ == 0 || maximum_outstanding_ == 0) {
    throw std::invalid_argument("functional DRAM parameters must be positive");
  }
  stats_.burst_bytes = burst_bytes_;
  stats_.transaction_bytes = burst_bytes_;
}

bool FunctionalDramBackend::submit_read(std::uint64_t address, std::uint32_t tag) {
  if (pending_.size() >= maximum_outstanding_) {
    return false;
  }
  if (address % burst_bytes_ != 0) {
    throw std::invalid_argument("DRAM burst address is not aligned");
  }
  pending_.push_back(PendingRead{address, tag, cycle_, cycle_ + latency_cycles_});
  ++stats_.submitted_bursts;
  return true;
}

void FunctionalDramBackend::tick() {
  ++cycle_;
  stats_.asic_cycles = cycle_;
  stats_.dram_ticks = cycle_;
  while (!pending_.empty() && pending_.front().ready_cycle <= cycle_) {
    const auto request = pending_.front();
    pending_.pop_front();
    const auto latency = cycle_ - request.submit_cycle;
    ++stats_.completed_bursts;
    stats_.total_bytes_read += burst_bytes_;
    stats_.total_latency_cycles += latency;
    stats_.min_latency_cycles = std::min(stats_.min_latency_cycles, latency);
    stats_.max_latency_cycles = std::max(stats_.max_latency_cycles, latency);
    completed_.push_back(DramCompletion{
        request.tag,
        cycle_,
        store_->read(request.address, burst_bytes_),
    });
  }
}

std::optional<DramCompletion> FunctionalDramBackend::pop_completion() {
  if (completed_.empty()) {
    return std::nullopt;
  }
  auto completion = std::move(completed_.front());
  completed_.pop_front();
  return completion;
}

std::uint64_t FunctionalDramBackend::cycle() const noexcept { return cycle_; }

std::size_t FunctionalDramBackend::outstanding() const noexcept { return pending_.size(); }

DramStatistics FunctionalDramBackend::stats() const noexcept { return stats_; }

}  // namespace bitgs::sim
