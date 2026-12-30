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
#include <tuple>

namespace {

constexpr int kWarpSize = 32;
constexpr int kBlockThreads = 256;
constexpr int kWarpRowWidthLimit = 128;
constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr float kFp8E4M3Max = 448.0f;

template <typename scalar_t>
struct alignas(16) Vec128 {
    static constexpr int kElems = 16 / sizeof(scalar_t);
    scalar_t v[kElems];
};

template <int N>
struct alignas(N) Fp8Vec {
    c10::Float8_e4m3fn v[N];
};

template <typename scalar_t>
bool is_vec_aligned(const void* input, const void* output, int64_t width) {
    constexpr int kElems = Vec128<scalar_t>::kElems;
    return (width % kElems == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0) &&
           (reinterpret_cast<uintptr_t>(output) % kElems == 0);
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
        value = fmaxf(value, __shfl_down_sync(kFullWarpMask, value, distance));
    }
    return value;
}

template <int Threads>
__device__ __forceinline__ float block_max(float thread_max) {
    float val = warp_max(thread_max);
    if constexpr (Threads == kWarpSize) {
        return __shfl_sync(kFullWarpMask, val, 0);
    } else {
        constexpr int num_warps = Threads / kWarpSize;
        const int lane = threadIdx.x % kWarpSize;
        __shared__ float warp_maxs[num_warps];
        __shared__ float row_max;
        if (lane == 0) {
            warp_maxs[threadIdx.x / kWarpSize] = val;
        }
        __syncthreads();
        if (threadIdx.x < kWarpSize) {
            const float reduced = warp_max(lane < num_warps ? warp_maxs[lane] : 0.0f);
            if (lane == 0) {
                row_max = reduced;
            }
        }
        __syncthreads();
        return row_max;
    }
}

__device__ __forceinline__ c10::Float8_e4m3fn quantize_e4m3(float value, float inv_scale) {
    const float scaled = fminf(fmaxf(value * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    return static_cast<c10::Float8_e4m3fn>(scaled);
}

template <typename scalar_t, int Threads>
__global__ void dynamic_per_token_quant_fp8_scalar_kernel(
    const scalar_t* __restrict__ input,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t width,
    float scale_eps
) {
    const int64_t row = blockIdx.x;
    const scalar_t* row_input = input + row * width;
    c10::Float8_e4m3fn* row_output = output + row * width;

    float thread_amax = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        thread_amax = fmaxf(thread_amax, fabsf(static_cast<float>(row_input[col])));
    }

    const float row_amax = block_max<Threads>(thread_amax);
    const float scale = fmaxf(row_amax, scale_eps) / kFp8E4M3Max;
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        row_output[col] = quantize_e4m3(static_cast<float>(row_input[col]), inv_scale);
    }
}

template <typename scalar_t, int Threads>
__global__ void dynamic_per_token_quant_fp8_vec_kernel(
    const scalar_t* __restrict__ input,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t width,
    float scale_eps
) {
    using InVec = Vec128<scalar_t>;
    constexpr int kElems = InVec::kElems;
    using OutVec = Fp8Vec<kElems>;

    const int64_t row = blockIdx.x;
    const int64_t vec_width = width / kElems;
    const auto* row_input = reinterpret_cast<const InVec*>(input + row * width);
    auto* row_output = reinterpret_cast<OutVec*>(output + row * width);

    float thread_amax = 0.0f;
    for (int64_t col = threadIdx.x; col < vec_width; col += Threads) {
        const InVec x = row_input[col];
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            thread_amax = fmaxf(thread_amax, fabsf(static_cast<float>(x.v[i])));
        }
    }

    const float row_amax = block_max<Threads>(thread_amax);
    const float scale = fmaxf(row_amax, scale_eps) / kFp8E4M3Max;
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < vec_width; col += Threads) {
        const InVec x = row_input[col];
        OutVec q;
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            q.v[i] = quantize_e4m3(static_cast<float>(x.v[i]), inv_scale);
        }
        row_output[col] = q;
    }
}

template <typename scalar_t, int Threads>
void launch_dynamic_per_token_quant_fp8(
    const at::Tensor& input,
    at::Tensor& output,
    at::Tensor& scales,
    int64_t rows,
    int64_t width,
    float scale_eps,
    cudaStream_t stream
) {
    const auto* in_ptr = input.const_data_ptr<scalar_t>();
    auto* out_ptr = output.mutable_data_ptr<c10::Float8_e4m3fn>();
    auto* scale_ptr = scales.mutable_data_ptr<float>();

    if (is_vec_aligned<scalar_t>(in_ptr, out_ptr, width)) {
        dynamic_per_token_quant_fp8_vec_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, out_ptr, scale_ptr, width, scale_eps
        );
    } else {
        dynamic_per_token_quant_fp8_scalar_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, out_ptr, scale_ptr, width, scale_eps
        );
    }
}

std::tuple<at::Tensor, at::Tensor> dynamic_per_token_quant_fp8_cuda(
    const at::Tensor& input,
    double scale_eps
) {
    TORCH_CHECK(
        input.is_cuda() && input.is_contiguous(),
        "dynamic_per_token_quant_fp8 expects a contiguous CUDA tensor"
    );
    TORCH_CHECK(input.dim() == 2, "dynamic_per_token_quant_fp8 expects a 2D [tokens, width] tensor");
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    TORCH_CHECK(width > 0, "dynamic_per_token_quant_fp8 expects a positive width");
    TORCH_CHECK(scale_eps > 0.0, "dynamic_per_token_quant_fp8 expects scale_eps > 0");
    const auto dtype = input.scalar_type();
    TORCH_CHECK(
        dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "dynamic_per_token_quant_fp8 supports float32, float16, and bfloat16"
    );

    const c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty({rows, 1}, input.options().dtype(at::kFloat));
    if (rows == 0) {
        return std::make_tuple(output, scales);
    }
    TORCH_CHECK(
        rows <= std::numeric_limits<int32_t>::max(),
        "dynamic_per_token_quant_fp8 has too many rows for a one-dimensional CUDA grid"
    );

    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    const float eps_f = static_cast<float>(scale_eps);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, dtype, "tinyllm_dynamic_per_token_quant_fp8", [&] {
            if (width <= kWarpRowWidthLimit) {
                launch_dynamic_per_token_quant_fp8<scalar_t, kWarpSize>(
                    input, output, scales, rows, width, eps_f, stream
                );
            } else {
                launch_dynamic_per_token_quant_fp8<scalar_t, kBlockThreads>(
                    input, output, scales, rows, width, eps_f, stream
                );
            }
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(output, scales);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(tinyllm_cuda, m) {
    m.def("dynamic_per_token_quant_fp8(Tensor input, float scale_eps=1e-12) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("dynamic_per_token_quant_fp8", &dynamic_per_token_quant_fp8_cuda);
}
