#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int kThreads = 256;

template <typename scalar_t>
__global__ void silu_and_mul_kernel(
    const scalar_t* gate_up,
    scalar_t* output,
    int64_t width,
    int64_t elements
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }

    const int64_t row = index / width;
    const int64_t column = index % width;
    const scalar_t* packed_row = gate_up + row * (2 * width);
    const float gate = static_cast<float>(packed_row[column]);
    const float up = static_cast<float>(packed_row[column + width]);

    // Match the two eager ops by rounding SiLU before the product.
    const auto activation = static_cast<scalar_t>(gate / (1.0f + expf(-gate)));
    output[index] = static_cast<scalar_t>(static_cast<float>(activation) * up);
}

at::Tensor silu_and_mul_cuda(const at::Tensor& gate_up) {
    TORCH_CHECK(
        gate_up.is_cuda() && gate_up.is_contiguous(),
        "SiLU and mul expects a contiguous CUDA tensor"
    );
    TORCH_CHECK(gate_up.dim() > 0, "SiLU and mul expects a positive, even last dimension");
    const int64_t packed_width = gate_up.size(-1);
    TORCH_CHECK(
        packed_width > 0 && packed_width % 2 == 0,
        "SiLU and mul expects a positive, even last dimension"
    );
    const auto dtype = gate_up.scalar_type();
    TORCH_CHECK(
        dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "SiLU and mul supports float32, float16, and bfloat16"
    );

    const c10::cuda::CUDAGuard guard(gate_up.device());
    const int64_t width = packed_width / 2;
    auto shape = gate_up.sizes().vec();
    shape.back() = width;
    auto output = at::empty(shape, gate_up.options());
    const int64_t elements = output.numel();
    if (elements == 0) {
        return output;
    }
    const int64_t blocks = (elements - 1) / kThreads + 1;
    TORCH_CHECK(blocks <= std::numeric_limits<int32_t>::max(), "SiLU and mul grid is too large");
    const auto stream = c10::cuda::getCurrentCUDAStream(gate_up.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "silu_and_mul_cuda", [&] {
        silu_and_mul_kernel<<<blocks, kThreads, 0, stream>>>(
            gate_up.const_data_ptr<scalar_t>(),
            output.mutable_data_ptr<scalar_t>(),
            width,
            elements
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(tinyllm_cuda, m) {
    m.def("silu_and_mul(Tensor gate_up) -> Tensor");
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("silu_and_mul", &silu_and_mul_cuda);
}
