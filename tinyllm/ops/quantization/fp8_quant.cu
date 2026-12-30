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

struct SumMax {
    float sum;
    float max_val;
};

template <typename scalar_t>
bool is_vec_aligned_2(const void* input, const void* output, int64_t width) {
    constexpr int kElems = Vec128<scalar_t>::kElems;
    return (width % kElems == 0) && (reinterpret_cast<uintptr_t>(input) % 16 == 0) &&
           (reinterpret_cast<uintptr_t>(output) % kElems == 0);
}

template <typename scalar_t>
bool is_vec_aligned_3(
    const void* input,
    const void* weight,
    const void* output,
    int64_t width
) {
    return is_vec_aligned_2<scalar_t>(input, output, width) &&
           (reinterpret_cast<uintptr_t>(weight) % 16 == 0);
}

template <typename scalar_t>
bool is_vec_aligned_4(
    const void* input,
    const void* residual,
    const void* weight,
    const void* output,
    int64_t width
) {
    return is_vec_aligned_3<scalar_t>(input, weight, output, width) &&
           (reinterpret_cast<uintptr_t>(residual) % 16 == 0);
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
        value = fmaxf(value, __shfl_down_sync(kFullWarpMask, value, distance));
    }
    return value;
}

__device__ __forceinline__ SumMax warp_sum_max(SumMax value) {
#pragma unroll
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
        value.sum += __shfl_down_sync(kFullWarpMask, value.sum, distance);
        value.max_val = fmaxf(value.max_val, __shfl_down_sync(kFullWarpMask, value.max_val, distance));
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

template <int Threads>
__device__ __forceinline__ SumMax block_sum_max(float thread_sum, float thread_max) {
    SumMax val = warp_sum_max({thread_sum, thread_max});
    if constexpr (Threads == kWarpSize) {
        return {
            __shfl_sync(kFullWarpMask, val.sum, 0),
            __shfl_sync(kFullWarpMask, val.max_val, 0),
        };
    } else {
        constexpr int num_warps = Threads / kWarpSize;
        const int lane = threadIdx.x % kWarpSize;
        __shared__ float warp_sums[num_warps];
        __shared__ float warp_maxs[num_warps];
        __shared__ SumMax row_val;
        if (lane == 0) {
            warp_sums[threadIdx.x / kWarpSize] = val.sum;
            warp_maxs[threadIdx.x / kWarpSize] = val.max_val;
        }
        __syncthreads();
        if (threadIdx.x < kWarpSize) {
            const SumMax reduced = warp_sum_max({
                lane < num_warps ? warp_sums[lane] : 0.0f,
                lane < num_warps ? warp_maxs[lane] : 0.0f,
            });
            if (lane == 0) {
                row_val = reduced;
            }
        }
        __syncthreads();
        return row_val;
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
__global__ void rms_norm_quant_fp8_scalar_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t width,
    float eps,
    float scale_eps
) {
    const int64_t row = blockIdx.x;
    const scalar_t* row_input = input + row * width;
    c10::Float8_e4m3fn* row_output = output + row * width;

    float thread_sum = 0.0f;
    float thread_wmax = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        const float val = static_cast<float>(row_input[col]);
        const float w = static_cast<float>(weight[col]);
        thread_sum += val * val;
        thread_wmax = fmaxf(thread_wmax, fabsf(val * w));
    }

    const SumMax stats = block_sum_max<Threads>(thread_sum, thread_wmax);
    const float inv_rms = rsqrtf(stats.sum / static_cast<float>(width) + eps);
    const float row_amax = stats.max_val * inv_rms;
    const float scale = fmaxf(row_amax, scale_eps) / kFp8E4M3Max;
    const float combined_scale = inv_rms / scale;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        const float val = static_cast<float>(row_input[col]);
        const float w = static_cast<float>(weight[col]);
        row_output[col] = quantize_e4m3(val * w, combined_scale);
    }
}

template <typename scalar_t, int Threads>
__global__ void rms_norm_quant_fp8_vec_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t width,
    float eps,
    float scale_eps
) {
    using InVec = Vec128<scalar_t>;
    constexpr int kElems = InVec::kElems;
    using OutVec = Fp8Vec<kElems>;

    const int64_t row = blockIdx.x;
    const int64_t vec_width = width / kElems;
    const auto* row_input = reinterpret_cast<const InVec*>(input + row * width);
    const auto* weight_vec = reinterpret_cast<const InVec*>(weight);
    auto* row_output = reinterpret_cast<OutVec*>(output + row * width);

    float thread_sum = 0.0f;
    float thread_wmax = 0.0f;
    for (int64_t col = threadIdx.x; col < vec_width; col += Threads) {
        const InVec x = row_input[col];
        const InVec w = weight_vec[col];
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const float val = static_cast<float>(x.v[i]);
            const float w_f = static_cast<float>(w.v[i]);
            thread_sum += val * val;
            thread_wmax = fmaxf(thread_wmax, fabsf(val * w_f));
        }
    }

    const SumMax stats = block_sum_max<Threads>(thread_sum, thread_wmax);
    const float inv_rms = rsqrtf(stats.sum / static_cast<float>(width) + eps);
    const float row_amax = stats.max_val * inv_rms;
    const float scale = fmaxf(row_amax, scale_eps) / kFp8E4M3Max;
    const float combined_scale = inv_rms / scale;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < vec_width; col += Threads) {
        const InVec x = row_input[col];
        const InVec w = weight_vec[col];
        OutVec q;
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const float val = static_cast<float>(x.v[i]);
            const float w_f = static_cast<float>(w.v[i]);
            q.v[i] = quantize_e4m3(val * w_f, combined_scale);
        }
        row_output[col] = q;
    }
}

template <typename scalar_t, int Threads>
__global__ void fused_add_rms_norm_quant_fp8_scalar_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t width,
    float eps,
    float scale_eps
) {
    const int64_t row = blockIdx.x;
    const scalar_t* row_input = input + row * width;
    scalar_t* row_residual = residual + row * width;
    c10::Float8_e4m3fn* row_output = output + row * width;

    float thread_sum = 0.0f;
    float thread_wmax = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        const scalar_t updated = static_cast<scalar_t>(
            static_cast<float>(row_residual[col]) + static_cast<float>(row_input[col])
        );
        row_residual[col] = updated;
        const float val = static_cast<float>(updated);
        const float w = static_cast<float>(weight[col]);
        thread_sum += val * val;
        thread_wmax = fmaxf(thread_wmax, fabsf(val * w));
    }

    const SumMax stats = block_sum_max<Threads>(thread_sum, thread_wmax);
    const float inv_rms = rsqrtf(stats.sum / static_cast<float>(width) + eps);
    const float row_amax = stats.max_val * inv_rms;
    const float scale = fmaxf(row_amax, scale_eps) / kFp8E4M3Max;
    const float combined_scale = inv_rms / scale;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        const float val = static_cast<float>(row_residual[col]);
        const float w = static_cast<float>(weight[col]);
        row_output[col] = quantize_e4m3(val * w, combined_scale);
    }
}

template <typename scalar_t, int Threads>
__global__ void fused_add_rms_norm_quant_fp8_vec_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t width,
    float eps,
    float scale_eps
) {
    using InVec = Vec128<scalar_t>;
    constexpr int kElems = InVec::kElems;
    using OutVec = Fp8Vec<kElems>;

    const int64_t row = blockIdx.x;
    const int64_t vec_width = width / kElems;
    const auto* row_input = reinterpret_cast<const InVec*>(input + row * width);
    auto* row_residual = reinterpret_cast<InVec*>(residual + row * width);
    const auto* weight_vec = reinterpret_cast<const InVec*>(weight);
    auto* row_output = reinterpret_cast<OutVec*>(output + row * width);

    float thread_sum = 0.0f;
    float thread_wmax = 0.0f;
    for (int64_t col = threadIdx.x; col < vec_width; col += Threads) {
        const InVec x = row_input[col];
        InVec r = row_residual[col];
        const InVec w = weight_vec[col];
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const scalar_t updated = static_cast<scalar_t>(
                static_cast<float>(r.v[i]) + static_cast<float>(x.v[i])
            );
            r.v[i] = updated;
            const float val = static_cast<float>(updated);
            const float w_f = static_cast<float>(w.v[i]);
            thread_sum += val * val;
            thread_wmax = fmaxf(thread_wmax, fabsf(val * w_f));
        }
        row_residual[col] = r;
    }

    const SumMax stats = block_sum_max<Threads>(thread_sum, thread_wmax);
    const float inv_rms = rsqrtf(stats.sum / static_cast<float>(width) + eps);
    const float row_amax = stats.max_val * inv_rms;
    const float scale = fmaxf(row_amax, scale_eps) / kFp8E4M3Max;
    const float combined_scale = inv_rms / scale;
    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < vec_width; col += Threads) {
        const InVec r = row_residual[col];
        const InVec w = weight_vec[col];
        OutVec q;
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const float val = static_cast<float>(r.v[i]);
            const float w_f = static_cast<float>(w.v[i]);
            q.v[i] = quantize_e4m3(val * w_f, combined_scale);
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

    if (is_vec_aligned_2<scalar_t>(in_ptr, out_ptr, width)) {
        dynamic_per_token_quant_fp8_vec_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, out_ptr, scale_ptr, width, scale_eps
        );
    } else {
        dynamic_per_token_quant_fp8_scalar_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, out_ptr, scale_ptr, width, scale_eps
        );
    }
}

template <typename scalar_t, int Threads>
void launch_rms_norm_quant_fp8(
    const at::Tensor& input,
    const at::Tensor& weight,
    at::Tensor& output,
    at::Tensor& scales,
    int64_t rows,
    int64_t width,
    float eps,
    float scale_eps,
    cudaStream_t stream
) {
    const auto* in_ptr = input.const_data_ptr<scalar_t>();
    const auto* w_ptr = weight.const_data_ptr<scalar_t>();
    auto* out_ptr = output.mutable_data_ptr<c10::Float8_e4m3fn>();
    auto* scale_ptr = scales.mutable_data_ptr<float>();

    if (is_vec_aligned_3<scalar_t>(in_ptr, w_ptr, out_ptr, width)) {
        rms_norm_quant_fp8_vec_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, w_ptr, out_ptr, scale_ptr, width, eps, scale_eps
        );
    } else {
        rms_norm_quant_fp8_scalar_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, w_ptr, out_ptr, scale_ptr, width, eps, scale_eps
        );
    }
}

template <typename scalar_t, int Threads>
void launch_fused_add_rms_norm_quant_fp8(
    const at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    at::Tensor& output,
    at::Tensor& scales,
    int64_t rows,
    int64_t width,
    float eps,
    float scale_eps,
    cudaStream_t stream
) {
    const auto* in_ptr = input.const_data_ptr<scalar_t>();
    auto* res_ptr = residual.mutable_data_ptr<scalar_t>();
    const auto* w_ptr = weight.const_data_ptr<scalar_t>();
    auto* out_ptr = output.mutable_data_ptr<c10::Float8_e4m3fn>();
    auto* scale_ptr = scales.mutable_data_ptr<float>();

    if (is_vec_aligned_4<scalar_t>(in_ptr, res_ptr, w_ptr, out_ptr, width)) {
        fused_add_rms_norm_quant_fp8_vec_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, res_ptr, w_ptr, out_ptr, scale_ptr, width, eps, scale_eps
        );
    } else {
        fused_add_rms_norm_quant_fp8_scalar_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            in_ptr, res_ptr, w_ptr, out_ptr, scale_ptr, width, eps, scale_eps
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

std::tuple<at::Tensor, at::Tensor> rms_norm_quant_fp8_cuda(
    const at::Tensor& input,
    const at::Tensor& weight,
    double eps,
    double scale_eps
) {
    TORCH_CHECK(
        input.is_cuda() && weight.device() == input.device(),
        "rms_norm_quant_fp8 expects input and weight on the same GPU"
    );
    TORCH_CHECK(
        input.is_contiguous() && weight.is_contiguous(),
        "rms_norm_quant_fp8 expects contiguous input and weight"
    );
    TORCH_CHECK(input.dim() == 2, "rms_norm_quant_fp8 expects a 2D [tokens, width] tensor");
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    TORCH_CHECK(width > 0 && weight.dim() == 1 && weight.numel() == width, "weight shape mismatch");
    TORCH_CHECK(scale_eps > 0.0, "rms_norm_quant_fp8 expects scale_eps > 0");
    const auto dtype = input.scalar_type();
    TORCH_CHECK(
        dtype == weight.scalar_type() &&
            (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16),
        "rms_norm_quant_fp8 supports matching float32, float16, or bfloat16 tensors"
    );

    const c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty({rows, 1}, input.options().dtype(at::kFloat));
    if (rows == 0) {
        return std::make_tuple(output, scales);
    }
    TORCH_CHECK(
        rows <= std::numeric_limits<int32_t>::max(),
        "rms_norm_quant_fp8 has too many rows for a one-dimensional CUDA grid"
    );

    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    const float eps_f = static_cast<float>(eps);
    const float scale_eps_f = static_cast<float>(scale_eps);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, dtype, "tinyllm_rms_norm_quant_fp8", [&] {
            if (width <= kWarpRowWidthLimit) {
                launch_rms_norm_quant_fp8<scalar_t, kWarpSize>(
                    input, weight, output, scales, rows, width, eps_f, scale_eps_f, stream
                );
            } else {
                launch_rms_norm_quant_fp8<scalar_t, kBlockThreads>(
                    input, weight, output, scales, rows, width, eps_f, scale_eps_f, stream
                );
            }
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(output, scales);
}

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_quant_fp8_cuda(
    const at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps,
    double scale_eps
) {
    TORCH_CHECK(
        input.is_cuda() && residual.device() == input.device() && weight.device() == input.device(),
        "fused_add_rms_norm_quant_fp8 expects tensors on the same GPU"
    );
    TORCH_CHECK(
        input.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
        "fused_add_rms_norm_quant_fp8 expects contiguous input, residual, and weight"
    );
    TORCH_CHECK(
        input.dim() == 2 && residual.sizes() == input.sizes(),
        "fused_add_rms_norm_quant_fp8 expects matching 2D [tokens, width] input and residual"
    );
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    TORCH_CHECK(width > 0 && weight.dim() == 1 && weight.numel() == width, "weight shape mismatch");
    TORCH_CHECK(scale_eps > 0.0, "fused_add_rms_norm_quant_fp8 expects scale_eps > 0");
    const auto dtype = input.scalar_type();
    TORCH_CHECK(
        dtype == residual.scalar_type() && dtype == weight.scalar_type() &&
            (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16),
        "fused_add_rms_norm_quant_fp8 supports matching float32, float16, or bfloat16 tensors"
    );

    const c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty({rows, 1}, input.options().dtype(at::kFloat));
    if (rows == 0) {
        return std::make_tuple(output, scales);
    }
    TORCH_CHECK(
        rows <= std::numeric_limits<int32_t>::max(),
        "fused_add_rms_norm_quant_fp8 has too many rows for a one-dimensional CUDA grid"
    );

    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    const float eps_f = static_cast<float>(eps);
    const float scale_eps_f = static_cast<float>(scale_eps);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, dtype, "tinyllm_fused_add_rms_norm_quant_fp8", [&] {
            if (width <= kWarpRowWidthLimit) {
                launch_fused_add_rms_norm_quant_fp8<scalar_t, kWarpSize>(
                    input, residual, weight, output, scales, rows, width, eps_f, scale_eps_f, stream
                );
            } else {
                launch_fused_add_rms_norm_quant_fp8<scalar_t, kBlockThreads>(
                    input, residual, weight, output, scales, rows, width, eps_f, scale_eps_f, stream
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
    m.def(
        "rms_norm_quant_fp8(Tensor input, Tensor weight, float eps, float scale_eps=1e-12) "
        "-> (Tensor, Tensor)"
    );
    m.def(
        "fused_add_rms_norm_quant_fp8(Tensor input, Tensor(a!) residual, Tensor weight, "
        "float eps, float scale_eps=1e-12) -> (Tensor, Tensor)"
    );
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("dynamic_per_token_quant_fp8", &dynamic_per_token_quant_fp8_cuda);
    m.impl("rms_norm_quant_fp8", &rms_norm_quant_fp8_cuda);
    m.impl("fused_add_rms_norm_quant_fp8", &fused_add_rms_norm_quant_fp8_cuda);
}
