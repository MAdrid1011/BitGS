#include "VBitGSTop.h"

#include "dram_backend.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <verilated.h>

namespace {

constexpr std::uint64_t kMaximumCycles = 100'000;
constexpr std::size_t kDramBurstBytes = 64;
constexpr std::size_t kDramWords = kDramBurstBytes / sizeof(std::uint32_t);
constexpr std::uint64_t kDefaultAsicClockHz = 1'000'000'000ULL;
constexpr std::size_t kImageWidth = 2;
constexpr std::size_t kImageHeight = 2;
constexpr std::size_t kPixels = kImageWidth * kImageHeight;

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
    require(cycle_ < kMaximumCycles, "BitGSTop system test timed out");
    device_.clock = 0;
    device_.eval();
    device_.clock = 1;
    device_.eval();
    ++cycle_;
  }

  void settle() { device_.eval(); }
  VBitGSTop& device() { return device_; }
  std::uint64_t cycle() const { return cycle_; }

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
    device_.io_qisu_orderedOutput_ready = 0;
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

void exercise_ppu(Simulation& simulation) {
  auto& device = simulation.device();
  device.io_ppu_groupTransformInput_valid = 1;
  device.io_ppu_groupTransformInput_bits_groupId = 7;
  device.io_ppu_groupTransformInput_bits_attributeStream = 2;
  device.io_ppu_groupTransformInput_bits_values_0 = bits(1.0F);
  device.io_ppu_groupTransformInput_bits_values_1 = bits(1.5F);
  simulation.settle();
  while (!device.io_ppu_groupTransformInput_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_ppu_groupTransformInput_valid = 0;
  while (!device.io_ppu_groupTransformOutput_valid) {
    simulation.tick();
  }
  require(device.io_ppu_groupTransformOutput_bits_groupId == 7,
          "PPU changed the Gaussian group identifier");
  require(device.io_ppu_groupTransformOutput_bits_attributeStream == 2,
          "PPU changed the attribute stream identifier");
  simulation.tick();
}

void exercise_qisu(Simulation& simulation) {
  auto& device = simulation.device();
  device.io_qisu_tileStart_valid = 1;
  device.io_qisu_tileStart_bits = 3;
  simulation.settle();
  while (!device.io_qisu_tileStart_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_qisu_tileStart_valid = 0;

  device.io_qisu_intervalInput_valid = 1;
  device.io_qisu_intervalInput_bits_lower = bits(1.0F);
  device.io_qisu_intervalInput_bits_upper = bits(1.0F);
  device.io_qisu_intervalInput_bits_gaussianId = 42;
  device.io_qisu_intervalInput_bits_currentLayer = 0;
  device.io_qisu_intervalInput_bits_valid = 1;
  device.io_qisu_intervalInput_bits_reserved = 0;
  simulation.settle();
  while (!device.io_qisu_intervalInput_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_qisu_intervalInput_valid = 0;

  device.io_qisu_tileCommit_valid = 1;
  device.io_qisu_tileCommit_bits = 1;
  simulation.settle();
  while (!device.io_qisu_tileCommit_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_qisu_tileCommit_valid = 0;

  while (!device.io_qisu_orderedOutput_valid) {
    simulation.tick();
  }
  require(device.io_qisu_orderedTileId == 3,
          "QISU changed the tile identifier");
  require(device.io_qisu_orderedOutput_bits_gaussianId == 42,
          "QISU did not emit the only depth interval");
  device.io_qisu_orderedOutput_ready = 1;
  simulation.tick();
  device.io_qisu_orderedOutput_ready = 0;
}

void copy_response_data(VBitGSTop& device, std::span<const std::byte> bytes) {
  require(bytes.size() == kDramBurstBytes, "unexpected DRAM response width");
  for (std::size_t word = 0; word < kDramWords; ++word) {
    std::uint32_t packed = 0;
    for (std::size_t byte = 0; byte < sizeof(packed); ++byte) {
      packed |= std::to_integer<std::uint32_t>(
                    bytes[word * sizeof(packed) + byte])
                << (8 * byte);
    }
    device.io_dblu_dramResponse_bits_data[word] = packed;
  }
}

struct DbluCosimResult {
  std::uint8_t first_correction = 0;
  bitgs::sim::DramStatistics dram_stats{};
  std::string ramulator_stats_text;
};

DbluCosimResult exercise_dblu(
    Simulation& simulation,
    const std::filesystem::path& ramulator_config,
    std::uint64_t asic_clock_hz) {
  auto store = std::make_shared<bitgs::sim::BackingStore>(16 * kDramBurstBytes);
  for (std::size_t layer = 0; layer < 4; ++layer) {
    const std::array<std::byte, 1> correction = {
        static_cast<std::byte>(6 + layer),
    };
    store->write(layer * kDramBurstBytes, correction);
  }
  std::unique_ptr<bitgs::sim::DramBackend> dram;
  if (!ramulator_config.empty()) {
#ifdef BITGS_HAS_RAMULATOR
    dram = bitgs::sim::make_ramulator_backend(
        ramulator_config,
        store,
        kDramBurstBytes,
        8,
        asic_clock_hz);
#else
    throw std::runtime_error(
        "Ramulator 2.0 config specified but binary was built without BITGS_HAS_RAMULATOR");
#endif
  } else {
    dram = std::make_unique<bitgs::sim::FunctionalDramBackend>(
        store,
        kDramBurstBytes,
        5,
        8);
  }

  auto& device = simulation.device();
  // Exercise RF-CAM update -> query -> load coalescing through DBLU <-> LPDDR5.
  device.io_dblu_update_valid = 1;
  device.io_dblu_update_bits_attributeStream = 2;
  device.io_dblu_update_bits_currentLayer = 0;
  device.io_dblu_update_bits_uncertaintyIndex = 4;
  device.io_dblu_update_bits_actualAdditionalLayers = 1;
  simulation.settle();
  while (!device.io_dblu_update_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_dblu_update_valid = 0;

  device.io_dblu_query_valid = 1;
  device.io_dblu_query_bits_attributeStream = 2;
  device.io_dblu_query_bits_currentLayer = 0;
  device.io_dblu_query_bits_uncertaintyIndex = 4;
  simulation.settle();
  while (!device.io_dblu_query_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_dblu_query_valid = 0;
  while (!device.io_dblu_prediction_valid) {
    simulation.tick();
  }
  const std::uint8_t predicted_delta =
      device.io_dblu_prediction_bits_additionalLayers;
  require(predicted_delta >= 1, "DBLU RF-CAM returned invalid delta_k prediction");
  simulation.tick();

  device.io_dblu_load_valid = 1;
  device.io_dblu_load_bits_gaussianId = 42;
  device.io_dblu_load_bits_gaussianInGroup = 0;
  device.io_dblu_load_bits_attributeStream = 2;
  device.io_dblu_load_bits_currentLayer = 0;
  device.io_dblu_load_bits_additionalLayers = predicted_delta;
  device.io_dblu_load_bits_firstLayerAddress = 0;
  device.io_dblu_load_bits_layerStrideBytes = kDramBurstBytes;
  device.io_dblu_load_bits_waitingContexts = 1;
  simulation.settle();
  while (!device.io_dblu_load_ready) {
    simulation.tick();
  }
  simulation.tick();
  device.io_dblu_load_valid = 0;

  std::uint8_t first_correction = 0;
  bool saw_refinement = false;
  bool last_refinement = false;
  while (!last_refinement) {
    simulation.settle();
    if (device.io_dblu_dramRequest_valid && device.io_dblu_dramRequest_ready) {
      require(dram->submit_read(
                  device.io_dblu_dramRequest_bits_address,
                  device.io_dblu_dramRequest_bits_tag),
              "DRAM backend rejected an accepted request");
    }
    simulation.tick();
    dram->tick();

    if (auto completion = dram->pop_completion()) {
      device.io_dblu_dramResponse_valid = 1;
      device.io_dblu_dramResponse_bits_tag = completion->tag;
      copy_response_data(device, completion->data);
      simulation.settle();
      while (!device.io_dblu_dramResponse_ready) {
        simulation.tick();
        dram->tick();
      }
      simulation.tick();
      dram->tick();
      device.io_dblu_dramResponse_valid = 0;
    }

    if (device.io_dblu_refinement_valid) {
      if (!saw_refinement) {
        first_correction = device.io_dblu_refinement_bits_correction;
        saw_refinement = true;
      }
      last_refinement = device.io_dblu_refinement_bits_last;
    }
  }
  require(saw_refinement, "DBLU did not return a refinement layer");
  require(first_correction == 6,
          "DBLU extracted the wrong correction nibble from DRAM");
  require(dram->outstanding() == 0, "DRAM backend still has outstanding requests");
  return DbluCosimResult{
      first_correction,
      dram->stats(),
      dram->dump_memory_stats(),
  };
}

struct Contribution {
  float alpha;
  std::array<float, 3> color;
};

void initialize_pixel(Simulation& simulation, std::uint32_t pixel) {
  auto& device = simulation.device();
  device.io_cbru_pixelWrite_valid = 1;
  device.io_cbru_pixelWrite_bits_address_buffer = 0;
  device.io_cbru_pixelWrite_bits_address_pixelIndex = pixel;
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
    std::uint32_t pixel,
    std::uint32_t context,
    const Contribution& contribution) {
  auto& device = simulation.device();
  device.io_cbru_contribution_valid = 1;
  device.io_cbru_contribution_bits_valid = 1;
  device.io_cbru_contribution_bits_lanes_0_buffer = 0;
  device.io_cbru_contribution_bits_lanes_0_contextId = context;
  device.io_cbru_contribution_bits_lanes_0_pixelIndex = pixel;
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

std::array<std::uint32_t, 4> read_pixel(
    Simulation& simulation,
    std::uint32_t pixel) {
  auto& device = simulation.device();
  while (device.io_cbru_busy) {
    simulation.tick();
  }
  device.io_cbru_pixelRead_valid = 1;
  device.io_cbru_pixelRead_bits_buffer = 0;
  device.io_cbru_pixelRead_bits_pixelIndex = pixel;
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

std::array<std::array<float, 3>, kPixels> exercise_cbru(
    Simulation& simulation,
    std::uint8_t correction) {
  std::array<std::array<float, 3>, kPixels> image{};
  const float correction_scale = static_cast<float>(correction) / 64.0F;
  for (std::size_t pixel = 0; pixel < kPixels; ++pixel) {
    initialize_pixel(simulation, pixel);
    const std::array<Contribution, 2> contributions = {{
        {0.25F + 0.03125F * static_cast<float>(pixel),
         {0.25F + correction_scale, 0.5F, 0.125F * static_cast<float>(pixel + 1)}},
        {0.5F,
         {0.125F * static_cast<float>(pixel), 0.25F + correction_scale, 0.75F}},
    }};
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
      submit_contribution(
          simulation,
          pixel,
          static_cast<std::uint32_t>(pixel * contributions.size() + index),
          contribution);
    }
    const auto actual = read_pixel(simulation, pixel);
    for (std::size_t channel = 0; channel < expected_color.size(); ++channel) {
      require(actual[channel] == bits(expected_color[channel]),
              "CBRU RGB output is not bitwise-identical to ordered FP32 blending");
      image[pixel][channel] = value(actual[channel]);
    }
    require(actual[3] == bits(expected_transmittance),
            "CBRU transmittance is not bitwise-identical to ordered FP32 blending");
  }
  return image;
}

void write_ppm(
    const std::filesystem::path& path,
    const std::array<std::array<float, 3>, kPixels>& image) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("cannot create rendered fixture: " + path.string());
  }
  output << "P6\n" << kImageWidth << ' ' << kImageHeight << "\n255\n";
  for (const auto& pixel : image) {
    for (float channel : pixel) {
      const auto clamped = std::max(0.0F, std::min(1.0F, channel));
      const auto byte = static_cast<unsigned char>(std::lround(clamped * 255.0F));
      output.write(reinterpret_cast<const char*>(&byte), 1);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Verilated::commandArgs(argc, argv);
    std::filesystem::path output_ppm;
    std::filesystem::path ramulator_config;
    std::filesystem::path stats_out;
    std::uint64_t asic_clock_hz = kDefaultAsicClockHz;

    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--ramulator-config" && i + 1 < argc) {
        ramulator_config = argv[++i];
      } else if (arg == "--stats-out" && i + 1 < argc) {
        stats_out = argv[++i];
      } else if (arg == "--output-ppm" && i + 1 < argc) {
        output_ppm = argv[++i];
      } else if (arg == "--clock-hz" && i + 1 < argc) {
        asic_clock_hz = std::stoull(argv[++i]);
      } else if (!arg.starts_with("--") && output_ppm.empty()) {
        output_ppm = argv[i];
      } else {
        throw std::invalid_argument(
            "usage: VBitGSTop [output.ppm] [--ramulator-config CONFIG] [--stats-out PATH] [--clock-hz HZ]");
      }
    }

    Simulation simulation;
    exercise_ppu(simulation);
    exercise_qisu(simulation);
    const auto dblu_result = exercise_dblu(simulation, ramulator_config, asic_clock_hz);
    const auto image = exercise_cbru(simulation, dblu_result.first_correction);
    if (!output_ppm.empty()) {
      write_ppm(output_ppm, image);
    }
    if (!stats_out.empty() && !dblu_result.ramulator_stats_text.empty()) {
      if (stats_out.has_parent_path()) {
        std::filesystem::create_directories(stats_out.parent_path());
      }
      std::ofstream out(stats_out);
      require(static_cast<bool>(out), "cannot write Ramulator stats output");
      out << dblu_result.ramulator_stats_text;
    }
    const char* dram_label = ramulator_config.empty() ? "functional" : "ramulator2_lpddr5";
    std::cout << "BitGSTop system path passed in " << simulation.cycle()
              << " cycles, rendered " << kPixels << " RGB pixels, generated "
              << simulation.device().io_cbru_generatedBlocks
              << " 4x4 blocks, dram=" << dram_label
              << ", dram_bursts=" << dblu_result.dram_stats.completed_bursts
              << ", dram_cycles=" << dblu_result.dram_stats.asic_cycles << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "BitGSTop system path failed: " << error.what() << '\n';
    return 1;
  }
}
