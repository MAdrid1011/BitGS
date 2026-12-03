#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace bitgs::sim {

struct DramCompletion {
  std::uint32_t tag = 0;
  std::uint64_t completion_cycle = 0;
  std::vector<std::byte> data;
};

class BackingStore {
 public:
  explicit BackingStore(std::size_t bytes = 0);

  static std::shared_ptr<BackingStore> load(const std::filesystem::path& path);
  void write(std::uint64_t address, std::span<const std::byte> data);
  std::vector<std::byte> read(std::uint64_t address, std::size_t bytes) const;
  std::size_t size() const noexcept;

 private:
  std::vector<std::byte> bytes_;
};

class DramBackend {
 public:
  virtual ~DramBackend() = default;
  virtual bool submit_read(std::uint64_t address, std::uint32_t tag) = 0;
  virtual void tick() = 0;
  virtual std::optional<DramCompletion> pop_completion() = 0;
  virtual std::uint64_t cycle() const noexcept = 0;
  virtual std::size_t outstanding() const noexcept = 0;
};

class FunctionalDramBackend final : public DramBackend {
 public:
  FunctionalDramBackend(
      std::shared_ptr<BackingStore> store,
      std::size_t burst_bytes,
      std::uint64_t latency_cycles,
      std::size_t maximum_outstanding);

  bool submit_read(std::uint64_t address, std::uint32_t tag) override;
  void tick() override;
  std::optional<DramCompletion> pop_completion() override;
  std::uint64_t cycle() const noexcept override;
  std::size_t outstanding() const noexcept override;

 private:
  struct PendingRead {
    std::uint64_t address;
    std::uint32_t tag;
    std::uint64_t ready_cycle;
  };

  std::shared_ptr<BackingStore> store_;
  std::size_t burst_bytes_;
  std::uint64_t latency_cycles_;
  std::size_t maximum_outstanding_;
  std::uint64_t cycle_ = 0;
  std::deque<PendingRead> pending_;
  std::deque<DramCompletion> completed_;
};

std::unique_ptr<DramBackend> make_ramulator_backend(
    const std::filesystem::path& config,
    std::shared_ptr<BackingStore> store,
    std::size_t burst_bytes,
    std::size_t maximum_outstanding,
    std::uint64_t asic_clock_hz);

}  // namespace bitgs::sim
