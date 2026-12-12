#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int kWarpSize = 32;
constexpr int kBlockThreads = 256;
constexpr int kWarpRowWidthLimit = 128;
constexpr unsigned int kFullWarpMask = 0xffffffffu;

template <typename scalar_t>
struct alignas(16) Vec128 {
    static constexpr int kElems = 16 / sizeof(scalar_t);
    scalar_t v[kElems];
};

template <typename scalar_t>
bool is_vec128_aligned(const void* ptr, int64_t width) {
    constexpr int kElems = Vec128<scalar_t>::kElems;
    return (width % kElems == 0) && (reinterpret_cast<uintptr_t>(ptr) % 16 == 0);
}

// Leading axes in reverse order, padded with size-one axes for rank < 4.
// The last axis (the normalized features) always has stride one.
struct RowLayout {
    int64_t sizes[3];
    int64_t strides[3];

    __device__ int64_t offset(int64_t row) const {
        int64_t result = 0;
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            result += (row % sizes[axis]) * strides[axis];
            row /= sizes[axis];
        }
        return result;
    }
};

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
        value += __shfl_down_sync(kFullWarpMask, value, distance);
    }
    return value;
}

template <int Threads>
__device__ __forceinline__ float block_inv_rms(float thread_sum, int64_t width, float eps) {
    float sum = warp_sum(thread_sum);
    if constexpr (Threads == kWarpSize) {
        // Q/K rows fit in a single warp, so use a shuffle to broadcast the sum.
        const float row_sum = __shfl_sync(kFullWarpMask, sum, 0);
        return rsqrtf(row_sum / static_cast<float>(width) + eps);
    } else {
        constexpr int num_warps = Threads / kWarpSize;
        const int lane = threadIdx.x % kWarpSize;
        __shared__ float warp_sums[num_warps];
        __shared__ float row_inv_rms;
        if (lane == 0) {
            warp_sums[threadIdx.x / kWarpSize] = sum;
        }
        __syncthreads();
        if (threadIdx.x < kWarpSize) {
            const float row_sum = warp_sum(lane < num_warps ? warp_sums[lane] : 0.0f);
            if (lane == 0) {
                row_inv_rms = rsqrtf(row_sum / static_cast<float>(width) + eps);
            }
        }
        __syncthreads();
        return row_inv_rms;
    }
}

template <typename scalar_t, int Threads, bool Contiguous>
__global__ void rms_norm_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ output,
    int64_t width,
    float eps,
    RowLayout layout
) {
    const int64_t row = blockIdx.x;
    const scalar_t* row_input = input + (Contiguous ? row * width : layout.offset(row));
    scalar_t* row_output = output + row * width;

    float sum = 0.0f;
    for (int64_t column = threadIdx.x; column < width; column += Threads) {
        const float value = static_cast<float>(row_input[column]);
        sum += value * value;
    }
    const float inv_rms = block_inv_rms<Threads>(sum, width, eps);

    // Round the normalized value to the input dtype before applying the weight.
    for (int64_t column = threadIdx.x; column < width; column += Threads) {
        const scalar_t normalized = static_cast<scalar_t>(
            static_cast<float>(row_input[column]) * inv_rms
        );
        row_output[column] = static_cast<scalar_t>(
            static_cast<float>(normalized) * static_cast<float>(weight[column])
        );
    }
}

template <typename scalar_t, int Threads>
__global__ void rms_norm_vec_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ output,
    int64_t width,
    float eps
) {
    using Vec = Vec128<scalar_t>;
    constexpr int kElems = Vec::kElems;
    const int64_t num_vecs = width / kElems;
    const int64_t row = blockIdx.x;
    const Vec* row_input = reinterpret_cast<const Vec*>(input + row * width);
    const Vec* weight_vec = reinterpret_cast<const Vec*>(weight);
    Vec* row_output = reinterpret_cast<Vec*>(output + row * width);

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < num_vecs; i += Threads) {
        const Vec x = row_input[i];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
            const float value = static_cast<float>(x.v[k]);
            sum += value * value;
        }
    }
    const float inv_rms = block_inv_rms<Threads>(sum, width, eps);

    for (int64_t i = threadIdx.x; i < num_vecs; i += Threads) {
        const Vec x = row_input[i];
        const Vec w = weight_vec[i];
        Vec out;
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
            const scalar_t normalized = static_cast<scalar_t>(static_cast<float>(x.v[k]) * inv_rms);
            out.v[k] = static_cast<scalar_t>(
                static_cast<float>(normalized) * static_cast<float>(w.v[k])
            );
        }
        row_output[i] = out;
    }
}

template <typename scalar_t, int Threads>
__global__ void fused_add_rms_norm_scalar_kernel(
    scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    int64_t width,
    float eps
) {
    const int64_t row = blockIdx.x;
    scalar_t* row_input = input + row * width;
    scalar_t* row_residual = residual + row * width;

    float sum = 0.0f;
    for (int64_t column = threadIdx.x; column < width; column += Threads) {
        const scalar_t updated = static_cast<scalar_t>(
            static_cast<float>(row_residual[column]) + static_cast<float>(row_input[column])
        );
        row_residual[column] = updated;
        const float value = static_cast<float>(updated);
        sum += value * value;
    }
    const float inv_rms = block_inv_rms<Threads>(sum, width, eps);

    for (int64_t column = threadIdx.x; column < width; column += Threads) {
        const scalar_t normalized = static_cast<scalar_t>(
            static_cast<float>(row_residual[column]) * inv_rms
        );
        row_input[column] = static_cast<scalar_t>(
            static_cast<float>(normalized) * static_cast<float>(weight[column])
        );
    }
}

template <typename scalar_t, int Threads>
__global__ void fused_add_rms_norm_vec_kernel(
    scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    int64_t width,
    float eps
) {
    using Vec = Vec128<scalar_t>;
    constexpr int kElems = Vec::kElems;
    const int64_t num_vecs = width / kElems;
    const int64_t row = blockIdx.x;
    Vec* row_input = reinterpret_cast<Vec*>(input + row * width);
    Vec* row_residual = reinterpret_cast<Vec*>(residual + row * width);
    const Vec* weight_vec = reinterpret_cast<const Vec*>(weight);

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < num_vecs; i += Threads) {
        const Vec x = row_input[i];
        Vec r = row_residual[i];
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
            const scalar_t updated = static_cast<scalar_t>(
                static_cast<float>(r.v[k]) + static_cast<float>(x.v[k])
            );
            r.v[k] = updated;
            const float value = static_cast<float>(updated);
            sum += value * value;
        }
        row_residual[i] = r;
    }
    const float inv_rms = block_inv_rms<Threads>(sum, width, eps);

    for (int64_t i = threadIdx.x; i < num_vecs; i += Threads) {
        const Vec r = row_residual[i];
        const Vec w = weight_vec[i];
        Vec out;
#pragma unroll
        for (int k = 0; k < kElems; ++k) {
            const scalar_t normalized = static_cast<scalar_t>(static_cast<float>(r.v[k]) * inv_rms);
            out.v[k] = static_cast<scalar_t>(
                static_cast<float>(normalized) * static_cast<float>(w.v[k])
            );
        }
        row_input[i] = out;
    }
}

template <typename scalar_t, int Threads>
void launch_rms_norm(
    const at::Tensor& input,
    const at::Tensor& weight,
    at::Tensor& output,
    int64_t rows,
    int64_t width,
    float eps,
    RowLayout layout,
    cudaStream_t stream
) {
    const scalar_t* input_data = input.const_data_ptr<scalar_t>();
    const scalar_t* weight_data = weight.const_data_ptr<scalar_t>();
    scalar_t* output_data = output.mutable_data_ptr<scalar_t>();
    if (input.is_contiguous()) {
        if (is_vec128_aligned<scalar_t>(input_data, width) &&
            is_vec128_aligned<scalar_t>(weight_data, width) &&
            is_vec128_aligned<scalar_t>(output_data, width)) {
            rms_norm_vec_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
                input_data, weight_data, output_data, width, eps
            );
        } else {
            rms_norm_kernel<scalar_t, Threads, true><<<rows, Threads, 0, stream>>>(
                input_data, weight_data, output_data, width, eps, layout
            );
        }
    } else {
        rms_norm_kernel<scalar_t, Threads, false><<<rows, Threads, 0, stream>>>(
            input_data, weight_data, output_data, width, eps, layout
        );
    }
}

template <typename scalar_t, int Threads>
void launch_fused_add_rms_norm(
    at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    int64_t rows,
    int64_t width,
    float eps,
    cudaStream_t stream
) {
    scalar_t* input_data = input.mutable_data_ptr<scalar_t>();
    scalar_t* residual_data = residual.mutable_data_ptr<scalar_t>();
    const scalar_t* weight_data = weight.const_data_ptr<scalar_t>();
    if (is_vec128_aligned<scalar_t>(input_data, width) &&
        is_vec128_aligned<scalar_t>(residual_data, width) &&
        is_vec128_aligned<scalar_t>(weight_data, width)) {
        fused_add_rms_norm_vec_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            input_data, residual_data, weight_data, width, eps
        );
    } else {
        fused_add_rms_norm_scalar_kernel<scalar_t, Threads><<<rows, Threads, 0, stream>>>(
            input_data, residual_data, weight_data, width, eps
        );
    }
}

at::Tensor rms_norm_cuda(const at::Tensor& input, const at::Tensor& weight, double eps) {
    TORCH_CHECK(
        input.is_cuda() && input.device() == weight.device(),
        "RMSNorm expects tensors on the same GPU"
    );
    TORCH_CHECK(input.dim() >= 1 && input.dim() <= 4, "RMSNorm expects rank 1 through 4");
    const int64_t width = input.size(-1);
    TORCH_CHECK(
        width > 0 && input.stride(-1) == 1,
        "RMSNorm needs a nonempty, contiguous last dimension"
    );
    TORCH_CHECK(
        weight.dim() == 1 && weight.numel() == width && weight.is_contiguous(),
        "RMSNorm expects a contiguous weight vector matching the last dimension"
    );
    const auto dtype = input.scalar_type();
    TORCH_CHECK(dtype == weight.scalar_type(), "RMSNorm expects matching input and weight dtypes");
    TORCH_CHECK(
        dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "RMSNorm supports float32, float16, and bfloat16"
    );

    const c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options());
    const int64_t rows = input.numel() / width;
    if (rows == 0) {
        return output;
    }
    TORCH_CHECK(
        rows <= std::numeric_limits<int32_t>::max(),
        "RMSNorm has too many rows for a one-dimensional CUDA grid"
    );

    RowLayout layout{{1, 1, 1}, {0, 0, 0}};
    for (int64_t axis = 0; axis < input.dim() - 1; ++axis) {
        const int64_t dim = input.dim() - 2 - axis;
        layout.sizes[axis] = input.size(dim);
        layout.strides[axis] = input.stride(dim);
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "tinyllm_rms_norm", [&] {
        if (width <= kWarpRowWidthLimit) {
            launch_rms_norm<scalar_t, kWarpSize>(input, weight, output, rows, width, eps, layout, stream);
        } else {
            launch_rms_norm<scalar_t, kBlockThreads>(input, weight, output, rows, width, eps, layout, stream);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

void fused_add_rms_norm_cuda(
    at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps
) {
    TORCH_CHECK(
        input.is_cuda() && input.device() == residual.device() && input.device() == weight.device(),
        "fused_add_rms_norm expects tensors on the same GPU"
    );
    TORCH_CHECK(
        input.is_contiguous() && residual.is_contiguous(),
        "fused_add_rms_norm expects contiguous input and residual tensors"
    );
    TORCH_CHECK(
        input.sizes() == residual.sizes(),
        "fused_add_rms_norm expects matching input and residual shapes"
    );
    TORCH_CHECK(input.dim() >= 1 && input.dim() <= 4, "fused_add_rms_norm expects rank 1 through 4");
    const int64_t width = input.size(-1);
    TORCH_CHECK(width > 0, "fused_add_rms_norm needs a nonempty last dimension");
    TORCH_CHECK(
        weight.dim() == 1 && weight.numel() == width && weight.is_contiguous(),
        "fused_add_rms_norm expects a contiguous weight vector matching the last dimension"
    );
    const auto dtype = input.scalar_type();
    TORCH_CHECK(
        dtype == residual.scalar_type() && dtype == weight.scalar_type(),
        "fused_add_rms_norm expects matching input, residual, and weight dtypes"
    );
    TORCH_CHECK(
        dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "fused_add_rms_norm supports float32, float16, and bfloat16"
    );

    const c10::cuda::CUDAGuard guard(input.device());
    const int64_t rows = input.numel() / width;
    if (rows == 0) {
        return;
    }
    TORCH_CHECK(
        rows <= std::numeric_limits<int32_t>::max(),
        "fused_add_rms_norm has too many rows for a one-dimensional CUDA grid"
    );
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, dtype, "tinyllm_fused_add_rms_norm", [&] {
            if (width <= kWarpRowWidthLimit) {
                launch_fused_add_rms_norm<scalar_t, kWarpSize>(
                    input, residual, weight, rows, width, eps, stream
                );
            } else {
                launch_fused_add_rms_norm<scalar_t, kBlockThreads>(
                    input, residual, weight, rows, width, eps, stream
                );
            }
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(tinyllm_cuda, m) {
    m.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
    m.def("fused_add_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps) -> ()");
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("rms_norm", &rms_norm_cuda);
    m.impl("fused_add_rms_norm", &fused_add_rms_norm_cuda);
}
