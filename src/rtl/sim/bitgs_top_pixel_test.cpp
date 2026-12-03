#include "VBitGSTop.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include <verilated.h>

namespace {

constexpr std::uint64_t kMaximumCycles = 100'000;

std::uint32_t bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

float value(std::uint32_t binary) {
  return std::bit_cast<float>(binary);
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
    initialize_inputs();
    device_.reset = 1;
    tick();
    tick();
    device_.reset = 0;
    tick();
  }

  void tick() {
    require(cycle_ < kMaximumCycles, "BitGSTop pixel test timed out");
    device_.clock = 0;
    device_.eval();
    device_.clock = 1;
    device_.eval();
    ++cycle_;
  }

  VBitGSTop& device() { return device_; }
  std::uint64_t cycle() const { return cycle_; }
  void settle() { device_.eval(); }

 private:
  void initialize_inputs() {
    device_.io_ppu_groupTransformInput_valid = 0;
    device_.io_ppu_groupTransformOutput_ready = 1;
    device_.io_ppu_coarseInput_valid = 0;
    device_.io_ppu_positionInput_valid = 0;
    device_.io_ppu_shapeInput_valid = 0;
    device_.io_ppu_combinedInput_valid = 0;
    device_.io_ppu_stateWrite_valid = 0;
    device_.io_ppu_completion_ready = 1;
    device_.io_ppu_tileColumns = 1;
    device_.io_ppu_tileRows = 1;

    device_.io_qisu_tileStart_valid = 0;
    device_.io_qisu_intervalInput_valid = 0;
    device_.io_qisu_tileCommit_valid = 0;
    device_.io_qisu_orderedOutput_ready = 1;
    device_.io_qisu_refinementRequest_ready = 1;
    device_.io_qisu_refinementResponse_valid = 0;

    device_.io_dblu_query_valid = 0;
    device_.io_dblu_prediction_ready = 1;
    device_.io_dblu_update_valid = 0;
    device_.io_dblu_load_valid = 0;
    device_.io_dblu_flushAssembly = 0;
    device_.io_dblu_dramRequest_ready = 1;
    device_.io_dblu_dramResponse_valid = 0;
    device_.io_dblu_refinement_ready = 1;

    device_.io_cbru_contribution_valid = 0;
    device_.io_cbru_contribution_bits_valid = 0;
    device_.io_cbru_pixelWrite_valid = 0;
    device_.io_cbru_pixelRead_valid = 0;
    device_.io_cbru_pixelReadResult_ready = 1;
  }

  VBitGSTop device_;
  std::uint64_t cycle_ = 0;
};

struct Contribution {
  float alpha;
  std::array<float, 3> color;
};

void initialize_pixel(Simulation& simulation) {
  auto& device = simulation.device();
  device.io_cbru_pixelWrite_valid = 1;
  device.io_cbru_pixelWrite_bits_address_buffer = 0;
  device.io_cbru_pixelWrite_bits_address_pixelIndex = 0;
  device.io_cbru_pixelWrite_bits_state_color_0 = bits(0.0F);
  device.io_cbru_pixelWrite_bits_state_color_1 = bits(0.0F);
  device.io_cbru_pixelWrite_bits_state_color_2 = bits(0.0F);
  device.io_cbru_pixelWrite_bits_state_transmittance = bits(1.0F);
  simulation.settle();
  while (!device.io_cbru_pixelWrite_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_cbru_pixelWrite_valid = 0;
}

void submit_contribution(
    Simulation& simulation,
    const Contribution& contribution,
    std::uint32_t context) {
  auto& device = simulation.device();
  device.io_cbru_contribution_valid = 1;
  device.io_cbru_contribution_bits_valid = 1;
  device.io_cbru_contribution_bits_lanes_0_buffer = 0;
  device.io_cbru_contribution_bits_lanes_0_contextId = context;
  device.io_cbru_contribution_bits_lanes_0_pixelIndex = 0;
  device.io_cbru_contribution_bits_lanes_0_alpha = bits(contribution.alpha);
  device.io_cbru_contribution_bits_lanes_0_color_0 = bits(contribution.color[0]);
  device.io_cbru_contribution_bits_lanes_0_color_1 = bits(contribution.color[1]);
  device.io_cbru_contribution_bits_lanes_0_color_2 = bits(contribution.color[2]);
  simulation.settle();
  while (!device.io_cbru_contribution_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_cbru_contribution_valid = 0;
  device.io_cbru_contribution_bits_valid = 0;
}

std::array<std::uint32_t, 4> read_pixel(Simulation& simulation) {
  auto& device = simulation.device();
  while (device.io_cbru_busy) {
    simulation.tick();
  }
  device.io_cbru_pixelRead_valid = 1;
  device.io_cbru_pixelRead_bits_buffer = 0;
  device.io_cbru_pixelRead_bits_pixelIndex = 0;
  simulation.settle();
  while (!device.io_cbru_pixelRead_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_cbru_pixelRead_valid = 0;
  while (!device.io_cbru_pixelReadResult_valid) {
    simulation.tick();
  }
  const std::array<std::uint32_t, 4> result = {
      device.io_cbru_pixelReadResult_bits_state_color_0,
      device.io_cbru_pixelReadResult_bits_state_color_1,
      device.io_cbru_pixelReadResult_bits_state_color_2,
      device.io_cbru_pixelReadResult_bits_state_transmittance,
  };
  simulation.tick();
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const std::array<Contribution, 5> contributions = {{
      {0.25F, {0.75F, 0.5F, 0.125F}},
      {0.5F, {0.25F, 0.375F, 0.625F}},
      {0.125F, {0.0625F, 0.875F, 0.75F}},
      {0.03125F, {1.0F, 0.25F, 0.5F}},
      {0.2F, {0.3F, 0.4F, 0.5F}},
  }};

  Simulation simulation;
  initialize_pixel(simulation);
  std::array<float, 3> expected_color = {0.0F, 0.0F, 0.0F};
  float expected_transmittance = 1.0F;
  for (std::size_t index = 0; index < contributions.size(); ++index) {
    const auto& contribution = contributions[index];
    const float visibility = expected_transmittance * contribution.alpha;
    for (std::size_t channel = 0; channel < expected_color.size(); ++channel) {
      expected_color[channel] = std::fma(
          visibility,
          contribution.color[channel],
          expected_color[channel]);
    }
    expected_transmittance = std::fma(
        expected_transmittance,
        -contribution.alpha,
        expected_transmittance);
    submit_contribution(simulation, contribution, static_cast<std::uint32_t>(index));
    const auto prefix = read_pixel(simulation);
    for (std::size_t channel = 0; channel < expected_color.size(); ++channel) {
      require(prefix[channel] == bits(expected_color[channel]),
              "prefix RGB state does not match ordered blending");
    }
    require(prefix[3] == bits(expected_transmittance),
            "prefix transmittance does not match ordered blending");
  }

  const auto actual = read_pixel(simulation);
  for (std::size_t channel = 0; channel < expected_color.size(); ++channel) {
    if (actual[channel] != bits(expected_color[channel])) {
      std::cerr << "RGB channel " << channel << " mismatch: expected "
                << expected_color[channel] << " (0x" << std::hex
                << bits(expected_color[channel]) << "), got "
                << value(actual[channel]) << " (0x" << actual[channel] << ")"
                << std::dec << ", completed="
                << simulation.device().io_cbru_completedContributions
                << ", cycles=" << simulation.cycle() << "\n";
      return 1;
    }
  }
  if (actual[3] != bits(expected_transmittance)) {
    std::cerr << "transmittance mismatch: expected " << expected_transmittance
              << " (0x" << std::hex << bits(expected_transmittance)
              << "), got " << value(actual[3]) << " (0x" << actual[3] << ")\n";
    return 1;
  }
  require(
      simulation.device().io_cbru_completedContributions == contributions.size(),
      "completed-contribution counter mismatch");
  std::cout << "BitGSTop pixel path passed in " << std::dec << simulation.cycle()
            << " cycles with " << simulation.device().io_cbru_generatedBlocks
            << " generated 4x4 blocks\n";
}
