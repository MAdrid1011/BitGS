#include "dram_backend.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main(int argc, char** argv) {
  constexpr std::size_t kBurstBytes = 64;
  constexpr std::size_t kMaximumOutstanding = 8;
  constexpr std::uint64_t kAsicClockHz = 1'000'000'000;
  constexpr std::uint64_t kMaximumCycles = 100'000;
  constexpr std::array<std::uint64_t, 4> kAddresses = {
      0,
      kBurstBytes,
      4096,
      4096 + kBurstBytes,
  };

  if (argc != 2) {
    std::cerr << "usage: ramulator_backend_test CONFIG\n";
    return 2;
  }

  auto store = std::make_shared<bitgs::sim::BackingStore>(8192);
  std::unordered_map<std::uint32_t, std::array<std::byte, kBurstBytes>> expected;
  for (std::size_t request = 0; request < kAddresses.size(); ++request) {
    std::array<std::byte, kBurstBytes> pattern{};
    for (std::size_t byte = 0; byte < pattern.size(); ++byte) {
      pattern[byte] = static_cast<std::byte>((request * 67 + byte) & 0xffU);
    }
    store->write(kAddresses[request], pattern);
    expected.emplace(static_cast<std::uint32_t>(request + 1), pattern);
  }

  auto backend = bitgs::sim::make_ramulator_backend(
      std::filesystem::path(argv[1]),
      store,
      kBurstBytes,
      kMaximumOutstanding,
      kAsicClockHz);
  for (std::size_t request = 0; request < kAddresses.size(); ++request) {
    require(
        backend->submit_read(kAddresses[request], static_cast<std::uint32_t>(request + 1)),
        "Ramulator read was not accepted");
  }

  std::size_t completed = 0;
  while (completed < kAddresses.size() && backend->cycle() < kMaximumCycles) {
    backend->tick();
    while (const auto response = backend->pop_completion()) {
      const auto expected_it = expected.find(response->tag);
      require(expected_it != expected.end(), "Ramulator response tag mismatch");
      require(response->completion_cycle > 0, "Ramulator response cycle is invalid");
      require(response->data.size() == kBurstBytes, "Ramulator response size mismatch");
      require(
          std::equal(
              response->data.begin(),
              response->data.end(),
              expected_it->second.begin()),
          "Ramulator response data mismatch");
      expected.erase(expected_it);
      ++completed;
    }
  }

  require(completed == kAddresses.size(), "Ramulator requests did not complete before timeout");
  require(expected.empty(), "Ramulator responses were incomplete");
  require(backend->outstanding() == 0, "Ramulator outstanding count did not drain");
  std::cout << "Ramulator LPDDR5 backend passed in " << backend->cycle() << " ASIC cycles\n";
}
