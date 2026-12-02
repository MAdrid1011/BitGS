#include <torch/extension.h>
#include <cuda_runtime.h>

void memory_replay_cuda(
    torch::Tensor payload,
    torch::Tensor output,
    int64_t active_bytes,
    int64_t threads_per_block);

void product_replay_cuda(
    torch::Tensor block_costs,
    torch::Tensor output,
    int64_t digit_bits,
    int64_t threads_per_block);

void memory_replay(
    torch::Tensor payload,
    torch::Tensor output,
    int64_t active_bytes,
    int64_t threads_per_block) {
  TORCH_CHECK(payload.is_cuda(), "payload must be a CUDA tensor");
  TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
  TORCH_CHECK(payload.scalar_type() == torch::kUInt8, "payload must be uint8");
  TORCH_CHECK(output.scalar_type() == torch::kInt32, "output must be int32");
  TORCH_CHECK(payload.is_contiguous() && output.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(active_bytes > 0 && active_bytes <= payload.numel(), "active_bytes is out of range");
  TORCH_CHECK(
      active_bytes % sizeof(uint4) == 0,
      "active_bytes must be a multiple of uint4");
  TORCH_CHECK(threads_per_block > 0, "threads_per_block must be positive");
  TORCH_CHECK(output.numel() % threads_per_block == 0, "output length must define whole blocks");
  memory_replay_cuda(payload, output, active_bytes, threads_per_block);
}

void product_replay(
    torch::Tensor block_costs,
    torch::Tensor output,
    int64_t digit_bits,
    int64_t threads_per_block) {
  TORCH_CHECK(block_costs.is_cuda(), "block_costs must be a CUDA tensor");
  TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
  TORCH_CHECK(block_costs.scalar_type() == torch::kUInt8, "block_costs must be uint8");
  TORCH_CHECK(output.scalar_type() == torch::kInt32, "output must be int32");
  TORCH_CHECK(block_costs.is_contiguous() && output.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(block_costs.numel() == output.numel(), "one output is required per event");
  TORCH_CHECK(digit_bits > 0 && digit_bits < 8, "digit_bits must fit in uint8");
  TORCH_CHECK(threads_per_block > 0, "threads_per_block must be positive");
  product_replay_cuda(block_costs, output, digit_bits, threads_per_block);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("memory_replay", &memory_replay, "BitGS memory stream replay");
  module.def("product_replay", &product_replay, "BitGS partial-product replay");
}

