#include "dram_backend.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  constexpr std::size_t kBurstBytes = 64;
  constexpr std::uint64_t kLatencyCycles = 3;
  constexpr std::size_t kMaximumOutstanding = 4;
  auto store = std::make_shared<bitgs::sim::BackingStore>(2 * kBurstBytes);
  std::array<std::byte, kBurstBytes> pattern{};
  for (std::size_t index = 0; index < pattern.size(); ++index) {
    pattern[index] = static_cast<std::byte>(index);
  }
  store->write(kBurstBytes, pattern);

  bitgs::sim::FunctionalDramBackend backend(
      store,
      kBurstBytes,
      kLatencyCycles,
      kMaximumOutstanding);
  require(backend.submit_read(kBurstBytes, 7), "functional read was not accepted");
  backend.tick();
  backend.tick();
  require(!backend.pop_completion().has_value(), "functional read completed too early");
  backend.tick();
  auto completion = backend.pop_completion();
  require(completion.has_value(), "functional read did not complete");
  require(completion->tag == 7, "functional response tag mismatch");
  require(completion->completion_cycle == kLatencyCycles, "functional response cycle mismatch");
  require(completion->data.size() == pattern.size(), "functional response size mismatch");
  require(
      std::equal(completion->data.begin(), completion->data.end(), pattern.begin()),
      "functional response data mismatch");
  std::cout << "functional DRAM backend passed\n";
}
