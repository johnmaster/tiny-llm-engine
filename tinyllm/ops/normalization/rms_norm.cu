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

__device__ float warp_sum(float value) {
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
        value += __shfl_down_sync(kFullWarpMask, value, distance);
    }
    return value;
}

template <typename scalar_t, int Threads, bool Contiguous>
__global__ void rms_norm_kernel(
    const scalar_t* input,
    const scalar_t* weight,
    scalar_t* output,
    int64_t width,
    float eps,
    RowLayout layout
) {
    const int64_t row = blockIdx.x;
    const scalar_t* row_input = input + (Contiguous ? row * width : layout.offset(row));
    scalar_t* row_output = output + row * width;
    const int lane = threadIdx.x % kWarpSize;

    // Each thread accumulates its own columns in FP32 before the warp reduction.
    float sum = 0.0f;
    for (int64_t column = threadIdx.x; column < width; column += Threads) {
        const float value = static_cast<float>(row_input[column]);
        sum += value * value;
    }
    sum = warp_sum(sum);

    float inv_rms;
    if constexpr (Threads == kWarpSize) {
        // Q/K rows fit in a single warp, so use a shuffle to broadcast the sum.
        const float row_sum = __shfl_sync(kFullWarpMask, sum, 0);
        inv_rms = rsqrtf(row_sum / static_cast<float>(width) + eps);
    } else {
        constexpr int num_warps = Threads / kWarpSize;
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
        inv_rms = row_inv_rms;
    }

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
        rms_norm_kernel<scalar_t, Threads, true><<<rows, Threads, 0, stream>>>(
            input_data, weight_data, output_data, width, eps, layout
        );
    } else {
        rms_norm_kernel<scalar_t, Threads, false><<<rows, Threads, 0, stream>>>(
            input_data, weight_data, output_data, width, eps, layout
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

}  // namespace

TORCH_LIBRARY_FRAGMENT(tinyllm_cuda, m) {
    m.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("rms_norm", &rms_norm_cuda);
}
