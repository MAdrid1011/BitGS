#include <cstdint>
#include <iostream>
#include <stdexcept>

#include "VPartialProductReuseControl.h"
#include "verilated.h"

namespace {

constexpr std::uint32_t kAllNonzeroVisibilityDigits = 0x7FFF;
constexpr std::uint32_t kReuseFillProducts = 270;
constexpr std::uint32_t kTestVisibilityDigit = 15;
constexpr std::uint32_t kTestColorDigit = 7;
constexpr std::uint32_t kTestProduct =
    kTestVisibilityDigit * kTestColorDigit;
constexpr std::uint32_t kAllSharedSlices = 0x3FFFF;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

class Simulation {
 public:
  Simulation() {
    device_.clock = 0;
    device_.reset = 1;
    clear_inputs();
    tick();
    tick();
    device_.reset = 0;
    tick();
  }

  VPartialProductReuseControl& device() { return device_; }

  void settle() { device_.eval(); }

  void tick() {
    device_.clock = 0;
    device_.eval();
    device_.clock = 1;
    device_.eval();
    device_.clock = 0;
    device_.eval();
  }

 private:
  void clear_inputs() {
    device_.io_pathRequest_valid = 0;
    device_.io_pathDecision_ready = 1;
    device_.io_lookup_valid = 0;
    device_.io_response_ready = 1;
    device_.io_multiplierRequest_ready = 1;
    device_.io_multiplierResponse_valid = 0;
    device_.io_gcuSliceRequest = 0;
    device_.io_dppaSliceRequest = 0;
  }

  VPartialProductReuseControl device_;
};

bool select_path(
    Simulation& simulation,
    std::uint32_t slot,
    std::uint32_t coverage,
    std::uint32_t products_per_pixel) {
  auto& device = simulation.device();
  device.io_pathRequest_valid = 1;
  device.io_pathRequest_bits_activeGaussianSlot = slot;
  device.io_pathRequest_bits_tilePixelCoverage = coverage;
  device.io_pathRequest_bits_visibilityDigitMask = kAllNonzeroVisibilityDigits;
  device.io_pathRequest_bits_earlyStopProductsPerPixel = products_per_pixel;
  simulation.settle();
  require(device.io_pathRequest_ready, "path request was not accepted");
  simulation.tick();
  device.io_pathRequest_valid = 0;
  simulation.settle();
  require(device.io_pathDecision_valid, "path decision did not return");
  require(device.io_pathDecision_bits_reuseFillWork == kReuseFillProducts,
          "reuse fill work mismatch");
  require(
      device.io_pathDecision_bits_diagonalEarlyStopWork ==
          coverage * products_per_pixel,
      "diagonal early-stop work mismatch");
  const bool reuse = device.io_pathDecision_bits_useReusePath;
  simulation.tick();
  return reuse;
}

void submit_lookup(Simulation& simulation, std::uint64_t consumer_mask) {
  auto& device = simulation.device();
  device.io_lookup_valid = 1;
  device.io_lookup_bits_activeGaussianSlot = 1;
  device.io_lookup_bits_channel = 2;
  device.io_lookup_bits_colorDigitIndex = 5;
  device.io_lookup_bits_visibilityNibble = kTestVisibilityDigit;
  device.io_lookup_bits_colorNibble = kTestColorDigit;
  device.io_lookup_bits_consumerMask = consumer_mask;
  simulation.settle();
  require(device.io_lookup_ready, "lookup request was not accepted");
  simulation.tick();
  device.io_lookup_valid = 0;
}

void check_first_miss(Simulation& simulation, std::uint64_t consumer_mask) {
  auto& device = simulation.device();
  submit_lookup(simulation, consumer_mask);
  simulation.settle();
  require(device.io_multiplierRequest_valid, "first lookup did not miss");
  require(device.io_multiplierRequest_bits_visibilityNibble ==
              kTestVisibilityDigit,
          "visibility operand mismatch");
  require(device.io_multiplierRequest_bits_colorNibble == kTestColorDigit,
          "color operand mismatch");
  simulation.tick();
  device.io_multiplierResponse_valid = 1;
  device.io_multiplierResponse_bits = kTestProduct;
  simulation.settle();
  require(device.io_multiplierResponse_ready, "multiplier response stalled");
  simulation.tick();
  device.io_multiplierResponse_valid = 0;
  simulation.settle();
  require(device.io_response_valid, "fill response missing");
  require(!device.io_response_bits_hit, "miss was reported as a hit");
  require(device.io_response_bits_product == kTestProduct,
          "fill product mismatch");
  require(device.io_response_bits_consumerMask == consumer_mask,
          "fill broadcast mask mismatch");
  simulation.tick();
}

void check_second_hit(Simulation& simulation, std::uint64_t consumer_mask) {
  auto& device = simulation.device();
  submit_lookup(simulation, consumer_mask);
  simulation.settle();
  require(!device.io_multiplierRequest_valid, "cached lookup reissued multiply");
  simulation.tick();
  simulation.settle();
  require(device.io_response_valid, "cached response missing");
  require(device.io_response_bits_hit, "cached lookup did not hit");
  require(device.io_response_bits_product == kTestProduct,
          "cached product mismatch");
  require(device.io_response_bits_consumerMask == consumer_mask,
          "hit broadcast mask mismatch");
  simulation.tick();
}

void check_work_conserving_mux(Simulation& simulation) {
  auto& device = simulation.device();
  device.io_gcuSliceRequest = kAllSharedSlices;
  device.io_dppaSliceRequest = kAllSharedSlices;
  simulation.settle();
  require(device.io_gcuSliceGrant == kAllSharedSlices,
          "initial conflict did not grant GCU slices");
  require(device.io_dppaSliceGrant == 0, "conflicting slices were double granted");
  simulation.tick();
  simulation.settle();
  require(device.io_dppaSliceGrant == kAllSharedSlices,
          "conflict priority did not alternate to DPPA slices");
  device.io_gcuSliceRequest = 0;
  simulation.settle();
  require(device.io_dppaSliceGrant == kAllSharedSlices,
          "idle GCU side blocked DPPA work");
  device.io_dppaSliceRequest = 0;
  device.io_gcuSliceRequest = 0x15555;
  simulation.settle();
  require(device.io_gcuSliceGrant == 0x15555,
          "idle DPPA side blocked GCU work");
  simulation.tick();
  device.io_gcuSliceRequest = 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Verilated::commandArgs(argc, argv);
    Simulation simulation;
    require(!select_path(simulation, 0, 2, 20),
            "low-coverage tile did not select diagonal early stop");
    require(select_path(simulation, 1, 16, 24),
            "high-coverage tile did not select reuse");
    constexpr std::uint64_t kConsumerMask = 0x8000000000000021ULL;
    check_first_miss(simulation, kConsumerMask);
    check_second_hit(simulation, kConsumerMask);
    check_work_conserving_mux(simulation);
    require(select_path(simulation, 1, 16, 24),
            "reassigned high-coverage slot did not select reuse");
    check_first_miss(simulation, kConsumerMask);
    std::cout << "CPC partial-product reuse control passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CPC partial-product reuse control failed: "
              << error.what() << '\n';
    return 1;
  }
}
