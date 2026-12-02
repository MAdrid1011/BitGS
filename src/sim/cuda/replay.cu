#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

namespace {

__global__ void memory_replay_kernel(
    const uint4* __restrict__ payload,
    int64_t vector_count,
    int32_t* __restrict__ output) {
  const int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  uint32_t checksum = 0;
  for (int64_t index = thread; index < vector_count; index += stride) {
    const uint4 value = payload[index];
    checksum ^= value.x;
    checksum ^= value.y;
    checksum ^= value.z;
    checksum ^= value.w;
  }
  output[thread] = static_cast<int32_t>(checksum);
}

__global__ void product_replay_kernel(
    const uint8_t* __restrict__ block_costs,
    int64_t event_count,
    int digit_bits,
    int32_t* __restrict__ output) {
  const int64_t event = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (event >= event_count) {
    return;
  }
  const uint32_t mask = (uint32_t{1} << digit_bits) - 1;
  const uint32_t cost = block_costs[event];
  int32_t accumulator = 0;
  for (uint32_t block = 0; block < cost; block += sizeof(int32_t)) {
    union PackedDigits {
      int32_t packed;
      int8_t digit[sizeof(int32_t)];
    } left{}, right{};
#pragma unroll
    for (uint32_t lane = 0; lane < sizeof(int32_t); ++lane) {
      const bool valid = block + lane < cost;
      left.digit[lane] = valid
          ? static_cast<int8_t>((static_cast<uint32_t>(event) + block + lane) & mask)
          : int8_t{0};
      right.digit[lane] = valid
          ? static_cast<int8_t>(((static_cast<uint32_t>(event) >> digit_bits) + block + lane) & mask)
          : int8_t{0};
    }
    accumulator = __dp4a(left.packed, right.packed, accumulator);
  }
  output[event] = accumulator;
}

}  // namespace

void memory_replay_cuda(
    torch::Tensor payload,
    torch::Tensor output,
    int64_t active_bytes,
    int64_t threads_per_block) {
  const c10::cuda::CUDAGuard device_guard(payload.device());
  const int64_t blocks = output.numel() / threads_per_block;
  const auto stream = at::cuda::getCurrentCUDAStream(payload.device().index());
  memory_replay_kernel<<<blocks, threads_per_block, 0, stream>>>(
      reinterpret_cast<const uint4*>(payload.data_ptr<uint8_t>()),
      active_bytes / sizeof(uint4),
      output.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void product_replay_cuda(
    torch::Tensor block_costs,
    torch::Tensor output,
    int64_t digit_bits,
    int64_t threads_per_block) {
  const c10::cuda::CUDAGuard device_guard(block_costs.device());
  const int64_t blocks = (block_costs.numel() + threads_per_block - 1) / threads_per_block;
  const auto stream = at::cuda::getCurrentCUDAStream(block_costs.device().index());
  product_replay_kernel<<<blocks, threads_per_block, 0, stream>>>(
      block_costs.data_ptr<uint8_t>(),
      block_costs.numel(),
      static_cast<int>(digit_bits),
      output.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

