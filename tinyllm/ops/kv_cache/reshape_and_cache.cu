#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Float8_e4m3fn.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int kThreads = 128;

struct InputStrides {
    int64_t batch;
    int64_t head;
    int64_t token;
    int64_t feature;
};

InputStrides input_strides(const at::Tensor& tensor) {
    return {tensor.stride(0), tensor.stride(1), tensor.stride(2), tensor.stride(3)};
}

template <typename scalar_t>
__global__ void reshape_and_cache_kernel(
    const scalar_t* key,
    const scalar_t* value,
    scalar_t* key_cache,
    scalar_t* value_cache,
    const int64_t* slots,
    int64_t query_width,
    int64_t heads,
    int64_t head_dim,
    int64_t slot_capacity,
    InputStrides key_strides,
    InputStrides value_strides
) {
    // One thread block copies one token. Its threads cover the contiguous
    // [head, feature] destination, even when the source projections are strided.
    const int64_t row = blockIdx.x;
    const int64_t slot = slots[row];
    if (slot < 0 || slot >= slot_capacity) {
        return;
    }

    const int64_t batch = row / query_width;
    const int64_t token = row % query_width;
    const scalar_t* token_key = key + batch * key_strides.batch + token * key_strides.token;
    const scalar_t* token_value = value + batch * value_strides.batch + token * value_strides.token;
    const int64_t token_size = heads * head_dim;
    scalar_t* cached_key = key_cache + slot * token_size;
    scalar_t* cached_value = value_cache + slot * token_size;
    for (int64_t index = threadIdx.x; index < token_size; index += blockDim.x) {
        const int64_t head = index / head_dim;
        const int64_t feature = index % head_dim;
        cached_key[index] = token_key[head * key_strides.head + feature * key_strides.feature];
        cached_value[index] = token_value[head * value_strides.head + feature * value_strides.feature];
    }
}

void reshape_and_cache_cuda(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& slots
) {
    const auto device = key.device();
    TORCH_CHECK(
        key.is_cuda() && value.device() == device && key_cache.device() == device &&
            value_cache.device() == device && slots.device() == device,
        "KV cache inputs must be on the same CUDA device"
    );
    TORCH_CHECK(
        key.dim() == 4 && value.sizes() == key.sizes(),
        "K/V must have matching [batch, heads, query, features] shapes"
    );
    TORCH_CHECK(
        key_cache.dim() == 4 && value_cache.sizes() == key_cache.sizes() &&
            key_cache.is_contiguous() && value_cache.is_contiguous(),
        "K/V caches must have matching contiguous [blocks, block_size, heads, features] shapes"
    );
    TORCH_CHECK(
        key.size(1) == key_cache.size(2) && key.size(3) == key_cache.size(3),
        "K/V head dimensions must match the cache"
    );
    TORCH_CHECK(
        slots.dim() == 2 && slots.size(0) == key.size(0) && slots.size(1) == key.size(2) &&
            slots.scalar_type() == at::kLong && slots.is_contiguous(),
        "KV slots must be a contiguous int64 [batch, query] tensor"
    );
    const auto dtype = key.scalar_type();
    TORCH_CHECK(
        dtype == value.scalar_type() && dtype == key_cache.scalar_type() &&
            dtype == value_cache.scalar_type(),
        "K/V and cache dtypes must match"
    );

    const int64_t rows = slots.numel();
    if (rows == 0 || key.numel() == 0) {
        return;
    }
    TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max(), "KV cache write grid is too large");
    const int64_t slot_capacity = key_cache.size(0) * key_cache.size(1);
    const InputStrides key_strides = input_strides(key);
    const InputStrides value_strides = input_strides(value);
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(key.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "reshape_and_cache_cuda", [&] {
        reshape_and_cache_kernel<<<rows, kThreads, 0, stream>>>(
            key.const_data_ptr<scalar_t>(),
            value.const_data_ptr<scalar_t>(),
            key_cache.mutable_data_ptr<scalar_t>(),
            value_cache.mutable_data_ptr<scalar_t>(),
            slots.const_data_ptr<int64_t>(),
            key.size(2),
            key.size(1),
            key.size(3),
            slot_capacity,
            key_strides,
            value_strides
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ c10::Float8_e4m3fn quantize_kv_e4m3(float value, float inv_scale) {
    const float scaled = fminf(fmaxf(value * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    return static_cast<c10::Float8_e4m3fn>(scaled);
}

template <typename scalar_t>
__global__ void reshape_and_cache_fp8_kernel(
    const scalar_t* key,
    const scalar_t* value,
    c10::Float8_e4m3fn* key_cache,
    c10::Float8_e4m3fn* value_cache,
    const int64_t* slots,
    int64_t query_width,
    int64_t heads,
    int64_t head_dim,
    int64_t slot_capacity,
    InputStrides key_strides,
    InputStrides value_strides,
    float inv_k_scale,
    float inv_v_scale
) {
    const int64_t row = blockIdx.x;
    const int64_t slot = slots[row];
    if (slot < 0 || slot >= slot_capacity) {
        return;
    }

    const int64_t batch = row / query_width;
    const int64_t token = row % query_width;
    const scalar_t* token_key = key + batch * key_strides.batch + token * key_strides.token;
    const scalar_t* token_value = value + batch * value_strides.batch + token * value_strides.token;
    const int64_t token_size = heads * head_dim;
    c10::Float8_e4m3fn* cached_key = key_cache + slot * token_size;
    c10::Float8_e4m3fn* cached_value = value_cache + slot * token_size;
    for (int64_t index = threadIdx.x; index < token_size; index += blockDim.x) {
        const int64_t head = index / head_dim;
        const int64_t feature = index % head_dim;
        const float k_val = static_cast<float>(
            token_key[head * key_strides.head + feature * key_strides.feature]
        );
        const float v_val = static_cast<float>(
            token_value[head * value_strides.head + feature * value_strides.feature]
        );
        cached_key[index] = quantize_kv_e4m3(k_val, inv_k_scale);
        cached_value[index] = quantize_kv_e4m3(v_val, inv_v_scale);
    }
}

void reshape_and_cache_fp8_cuda(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& slots,
    double k_scale,
    double v_scale
) {
    const auto device = key.device();
    TORCH_CHECK(
        key.is_cuda() && value.device() == device && key_cache.device() == device &&
            value_cache.device() == device && slots.device() == device,
        "FP8 KV cache inputs must be on the same CUDA device"
    );
    TORCH_CHECK(
        key.dim() == 4 && value.sizes() == key.sizes(),
        "K/V must have matching [batch, heads, query, features] shapes"
    );
    TORCH_CHECK(
        key_cache.dim() == 4 && value_cache.sizes() == key_cache.sizes() &&
            key_cache.is_contiguous() && value_cache.is_contiguous(),
        "FP8 K/V caches must have matching contiguous [blocks, block_size, heads, features] shapes"
    );
    TORCH_CHECK(
        key.size(1) == key_cache.size(2) && key.size(3) == key_cache.size(3),
        "K/V head dimensions must match the cache"
    );
    TORCH_CHECK(
        slots.dim() == 2 && slots.size(0) == key.size(0) && slots.size(1) == key.size(2) &&
            slots.scalar_type() == at::kLong && slots.is_contiguous(),
        "KV slots must be a contiguous int64 [batch, query] tensor"
    );
    const auto dtype = key.scalar_type();
    TORCH_CHECK(
        dtype == value.scalar_type() &&
            (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16),
        "FP8 KV cache expects matching float32, float16, or bfloat16 K/V inputs"
    );
    TORCH_CHECK(
        key_cache.scalar_type() == at::kFloat8_e4m3fn &&
            value_cache.scalar_type() == at::kFloat8_e4m3fn,
        "FP8 K/V caches must have float8_e4m3fn dtype"
    );
    TORCH_CHECK(k_scale > 0.0 && v_scale > 0.0, "FP8 KV cache scales must be positive");

    const int64_t rows = slots.numel();
    if (rows == 0 || key.numel() == 0) {
        return;
    }
    TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max(), "KV cache write grid is too large");
    const int64_t slot_capacity = key_cache.size(0) * key_cache.size(1);
    const InputStrides key_strides = input_strides(key);
    const InputStrides value_strides = input_strides(value);
    const float inv_k_scale = static_cast<float>(1.0 / k_scale);
    const float inv_v_scale = static_cast<float>(1.0 / v_scale);
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(key.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, dtype, "reshape_and_cache_fp8_cuda", [&] {
            reshape_and_cache_fp8_kernel<<<rows, kThreads, 0, stream>>>(
                key.const_data_ptr<scalar_t>(),
                value.const_data_ptr<scalar_t>(),
                key_cache.mutable_data_ptr<c10::Float8_e4m3fn>(),
                value_cache.mutable_data_ptr<c10::Float8_e4m3fn>(),
                slots.const_data_ptr<int64_t>(),
                key.size(2),
                key.size(1),
                key.size(3),
                slot_capacity,
                key_strides,
                value_strides,
                inv_k_scale,
                inv_v_scale
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(tinyllm_cuda, m) {
    m.def("reshape_and_cache(Tensor key, Tensor value, Tensor(a!) key_cache, "
          "Tensor(b!) value_cache, Tensor slots) -> ()");
    m.def("reshape_and_cache_fp8(Tensor key, Tensor value, Tensor(a!) key_cache, "
          "Tensor(b!) value_cache, Tensor slots, float k_scale=1.0, float v_scale=1.0) -> ()");
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("reshape_and_cache", &reshape_and_cache_cuda);
    m.impl("reshape_and_cache_fp8", &reshape_and_cache_fp8_cuda);
}
