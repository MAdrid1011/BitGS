#include "VCrossChannelBitRenderingUnit.h"

#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include <verilated.h>

namespace {

constexpr std::uint32_t kBuffers = 2;
constexpr std::uint32_t kPixelsPerBuffer = 64;
#ifndef BITGS_CBRU_INPUT_LANES
#define BITGS_CBRU_INPUT_LANES 1
#endif

constexpr std::uint32_t kInputLanes = BITGS_CBRU_INPUT_LANES;
constexpr std::uint32_t kContributions = kBuffers * kPixelsPerBuffer;
static_assert(kInputLanes >= 1 && kInputLanes <= 4);
static_assert(kContributions % kInputLanes == 0);
constexpr std::uint32_t kColorChannels = 3;
constexpr std::uint32_t kDigitsPerOperand = 6;
constexpr std::uint64_t kFullBlocks =
    kContributions * kColorChannels * kDigitsPerOperand * kDigitsPerOperand;
constexpr std::uint64_t kMaximumCycles = 100'000;
constexpr float kInitialColor = 1.0F;
constexpr float kAlpha = 0x1p-30F;

std::uint32_t bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

class Simulation {
 public:
  Simulation() {
    Verilated::randReset(0);
    device_.io_contribution_valid = 0;
    device_.io_contribution_bits_valid = 0;
    device_.io_pixelWrite_valid = 0;
    device_.io_pixelRead_valid = 0;
    device_.io_pixelReadResult_ready = 1;
    device_.reset = 1;
    tick();
    tick();
    device_.reset = 0;
    tick();
  }

  void tick() {
    require(cycle_ < kMaximumCycles, "CBRU throughput test timed out");
    device_.clock = 0;
    device_.eval();
    device_.clock = 1;
    device_.eval();
    ++cycle_;
  }

  void settle() { device_.eval(); }
  std::uint64_t cycle() const { return cycle_; }
  VCrossChannelBitRenderingUnit& device() { return device_; }

 private:
  VCrossChannelBitRenderingUnit device_;
  std::uint64_t cycle_ = 0;
};

void initialize_pixels(Simulation& simulation) {
  auto& device = simulation.device();
  for (std::uint32_t buffer = 0; buffer < kBuffers; ++buffer) {
    for (std::uint32_t pixel = 0; pixel < kPixelsPerBuffer; ++pixel) {
      device.io_pixelWrite_valid = 1;
      device.io_pixelWrite_bits_address_buffer = buffer;
      device.io_pixelWrite_bits_address_pixelIndex = pixel;
      device.io_pixelWrite_bits_state_color_0 = bits(kInitialColor);
      device.io_pixelWrite_bits_state_color_1 = bits(kInitialColor);
      device.io_pixelWrite_bits_state_color_2 = bits(kInitialColor);
      device.io_pixelWrite_bits_state_transmittance = bits(1.0F);
      simulation.settle();
      while (!device.io_pixelWrite_ready) {
        simulation.tick();
      }
      simulation.tick();
    }
  }
  device.io_pixelWrite_valid = 0;
}

#define DRIVE_LANE(N)                                                        \
  device.io_contribution_bits_lanes_##N##_buffer = buffer;                   \
  device.io_contribution_bits_lanes_##N##_contextId = context;               \
  device.io_contribution_bits_lanes_##N##_pixelIndex = pixel;                \
  device.io_contribution_bits_lanes_##N##_alpha = bits(kAlpha);              \
  device.io_contribution_bits_lanes_##N##_color_0 = bits(0.75F);             \
  device.io_contribution_bits_lanes_##N##_color_1 = bits(0.5F);              \
  device.io_contribution_bits_lanes_##N##_color_2 = bits(0.25F)

void drive_lane(
    VCrossChannelBitRenderingUnit& device,
    std::uint32_t lane,
    std::uint32_t linear_pixel) {
  const std::uint32_t buffer = linear_pixel / kPixelsPerBuffer;
  const std::uint32_t pixel = linear_pixel % kPixelsPerBuffer;
  const std::uint32_t context = linear_pixel % 32;
  switch (lane) {
    case 0: DRIVE_LANE(0); break;
#if BITGS_CBRU_INPUT_LANES > 1
    case 1: DRIVE_LANE(1); break;
#endif
#if BITGS_CBRU_INPUT_LANES > 2
    case 2: DRIVE_LANE(2); break;
#endif
#if BITGS_CBRU_INPUT_LANES > 3
    case 3: DRIVE_LANE(3); break;
#endif
    default: throw std::invalid_argument("invalid GCU lane");
  }
}

#undef DRIVE_LANE

std::uint64_t render(Simulation& simulation) {
  auto& device = simulation.device();
  const std::uint64_t start = simulation.cycle();
  for (std::uint32_t first = 0; first < kContributions; first += kInputLanes) {
    device.io_contribution_valid = 1;
    device.io_contribution_bits_valid = (1U << kInputLanes) - 1U;
    for (std::uint32_t lane = 0; lane < kInputLanes; ++lane) {
      drive_lane(device, lane, first + lane);
    }
    simulation.settle();
    while (!device.io_contribution_ready) {
      simulation.tick();
    }
    simulation.tick();
  }
  device.io_contribution_valid = 0;
  device.io_contribution_bits_valid = 0;
  while (device.io_busy) {
    simulation.tick();
  }
  return simulation.cycle() - start;
}

void verify_pixel(Simulation& simulation, std::uint32_t buffer, std::uint32_t pixel) {
  auto& device = simulation.device();
  device.io_pixelRead_valid = 1;
  device.io_pixelRead_bits_buffer = buffer;
  device.io_pixelRead_bits_pixelIndex = pixel;
  simulation.settle();
  while (!device.io_pixelRead_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_pixelRead_valid = 0;
  while (!device.io_pixelReadResult_valid) {
    simulation.tick();
  }
  require(device.io_pixelReadResult_bits_state_color_0 == bits(kInitialColor),
          "red output mismatch");
  require(device.io_pixelReadResult_bits_state_color_1 == bits(kInitialColor),
          "green output mismatch");
  require(device.io_pixelReadResult_bits_state_color_2 == bits(kInitialColor),
          "blue output mismatch");
  require(device.io_pixelReadResult_bits_state_transmittance == bits(1.0F),
          "transmittance output mismatch");
  simulation.tick();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Verilated::commandArgs(argc, argv);
    require(argc == 2, "expected the ablation mode argument");
    const bool bit_rendering = std::strcmp(argv[1], "asic_bit_rendering") == 0 ||
                               std::strcmp(argv[1], "asic_bitgs") == 0;
    Simulation simulation;
    initialize_pixels(simulation);
    const auto rendering_cycles = render(simulation);
    require(simulation.device().io_completedContributions == kContributions,
            "completion count mismatch");
    if (bit_rendering) {
      require(simulation.device().io_generatedBlocks < kFullBlocks,
              "bit rendering failed to stop partial-product generation early");
    } else {
      require(simulation.device().io_generatedBlocks == kFullBlocks,
              "base datapath did not execute every partial-product block");
    }
    verify_pixel(simulation, 0, 0);
    verify_pixel(simulation, 1, kPixelsPerBuffer - 1);
    std::cout << "CBRU steady-state test passed: contributions="
              << kContributions << ", cycles=" << rendering_cycles
              << ", blocks=" << simulation.device().io_generatedBlocks << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CBRU steady-state test failed: " << error.what() << '\n';
    return 1;
  }
}
