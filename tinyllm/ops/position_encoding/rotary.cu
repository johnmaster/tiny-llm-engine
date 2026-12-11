#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace {

constexpr int kThreads = 128;

bool supported_dtype(at::ScalarType dtype) {
    return dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16;
}

template <typename scalar_t>
__global__ void rotary_cos_sin_kernel(
    const int64_t* positions,
    const float* inv_freq,
    scalar_t* cos,
    scalar_t* sin,
    int64_t elements,
    int64_t sequence,
    int64_t half,
    int64_t batch_stride,
    int64_t sequence_stride,
    int64_t frequency_stride
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    const int64_t row = index / half;
    const int64_t frequency = index % half;
    const int64_t batch = row / sequence;
    const int64_t token = row % sequence;
    const int64_t position = positions[batch * batch_stride + token * sequence_stride];
    const float phase = static_cast<float>(position) * inv_freq[frequency * frequency_stride];
    float sine;
    float cosine;
    sincosf(phase, &sine, &cosine);

    // Both feature halves use the same position and frequency.
    const int64_t first = row * (2 * half) + frequency;
    const int64_t second = first + half;
    const auto cos_value = static_cast<scalar_t>(cosine);
    const auto sin_value = static_cast<scalar_t>(sine);
    cos[first] = cos_value;
    cos[second] = cos_value;
    sin[first] = sin_value;
    sin[second] = sin_value;
}

std::tuple<at::Tensor, at::Tensor> rotary_cos_sin_cuda(
    const at::Tensor& positions,
    const at::Tensor& inv_freq,
    at::ScalarType dtype
) {
    TORCH_CHECK(
        positions.is_cuda() && positions.device() == inv_freq.device(),
        "RoPE positions and frequencies must be on the same GPU"
    );
    TORCH_CHECK(
        positions.dim() == 2 && positions.scalar_type() == at::kLong,
        "RoPE expects int64 positions with shape [batch, sequence]"
    );
    TORCH_CHECK(
        inv_freq.dim() == 1 && inv_freq.scalar_type() == at::kFloat,
        "RoPE expects a vector of FP32 frequencies"
    );
    TORCH_CHECK(supported_dtype(dtype), "RoPE supports float32, float16, and bfloat16");

    const c10::cuda::CUDAGuard guard(positions.device());
    const int64_t sequence = positions.size(1);
    const int64_t half = inv_freq.numel();
    auto cos = at::empty({positions.size(0), sequence, 2 * half}, positions.options().dtype(dtype));
    auto sin = at::empty_like(cos);
    const int64_t elements = cos.numel() / 2;
    if (elements == 0) {
        return {cos, sin};
    }
    const int64_t blocks = (elements - 1) / kThreads + 1;
    TORCH_CHECK(blocks <= std::numeric_limits<int32_t>::max(), "RoPE coefficient grid is too large");
    const auto stream = c10::cuda::getCurrentCUDAStream(positions.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "rotary_cos_sin_cuda", [&] {
        rotary_cos_sin_kernel<<<blocks, kThreads, 0, stream>>>(
            positions.const_data_ptr<int64_t>(),
            inv_freq.const_data_ptr<float>(),
            cos.mutable_data_ptr<scalar_t>(),
            sin.mutable_data_ptr<scalar_t>(),
            elements,
            sequence,
            half,
            positions.stride(0),
            positions.stride(1),
            inv_freq.stride(0)
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {cos, sin};
}

struct HeadLayout {
    int64_t heads;
    int64_t batch_stride;
    int64_t head_stride;
    int64_t sequence_stride;
};

struct CoefficientLayout {
    int64_t batch_stride;
    int64_t sequence_stride;
};

HeadLayout head_layout(const at::Tensor& tensor) {
    return {tensor.size(1), tensor.stride(0), tensor.stride(1), tensor.stride(2)};
}

CoefficientLayout coefficient_layout(const at::Tensor& tensor) {
    // A zero batch stride reuses the coefficients for every batch row.
    return {tensor.size(0) == 1 ? 0 : tensor.stride(0), tensor.stride(1)};
}

template <typename scalar_t>
__device__ scalar_t rotate_feature(float value, float partner, scalar_t cos, scalar_t sin) {
    // The PyTorch expression rounds each product before adding.
    const auto scaled = static_cast<scalar_t>(__fmul_rn(value, static_cast<float>(cos)));
    const auto rotated = static_cast<scalar_t>(__fmul_rn(partner, static_cast<float>(sin)));
    return static_cast<scalar_t>(__fadd_rn(static_cast<float>(scaled), static_cast<float>(rotated)));
}

template <typename scalar_t>
__global__ void apply_rotary_kernel(
    const scalar_t* query,
    const scalar_t* key,
    const scalar_t* cos,
    const scalar_t* sin,
    scalar_t* rotated_query,
    scalar_t* rotated_key,
    int64_t sequence,
    int64_t width,
    HeadLayout query_layout,
    HeadLayout key_layout,
    CoefficientLayout cos_layout,
    CoefficientLayout sin_layout
) {
    // A block handles one head at one sequence position, for either Q or K.
    const int64_t all_heads = query_layout.heads + key_layout.heads;
    const int64_t row = blockIdx.x / all_heads;
    const int64_t slot = blockIdx.x % all_heads;
    const int64_t batch = row / sequence;
    const int64_t token = row % sequence;
    const bool is_query = slot < query_layout.heads;
    const HeadLayout layout = is_query ? query_layout : key_layout;
    const int64_t head = is_query ? slot : slot - query_layout.heads;
    const int64_t input_offset =
        batch * layout.batch_stride + head * layout.head_stride + token * layout.sequence_stride;
    const scalar_t* input = (is_query ? query : key) + input_offset;
    scalar_t* output = (is_query ? rotated_query : rotated_key) + (row * layout.heads + head) * width;
    cos += batch * cos_layout.batch_stride + token * cos_layout.sequence_stride;
    sin += batch * sin_layout.batch_stride + token * sin_layout.sequence_stride;

    const int64_t half = width / 2;
    for (int64_t feature = threadIdx.x; feature < half; feature += blockDim.x) {
        const int64_t partner = feature + half;
        const float first = static_cast<float>(input[feature]);
        const float second = static_cast<float>(input[partner]);
        output[feature] = rotate_feature(first, -second, cos[feature], sin[feature]);
        output[partner] = rotate_feature(second, first, cos[partner], sin[partner]);
    }
}

std::tuple<at::Tensor, at::Tensor> apply_rotary_cuda(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& cos,
    const at::Tensor& sin
) {
    const auto device = query.device();
    const auto dtype = query.scalar_type();
    TORCH_CHECK(query.is_cuda() && supported_dtype(dtype), "RoPE expects floating-point CUDA tensors");
    for (const auto* tensor : {&key, &cos, &sin}) {
        TORCH_CHECK(
            tensor->device() == device && tensor->scalar_type() == dtype,
            "RoPE expects matching devices and dtypes"
        );
    }
    TORCH_CHECK(
        query.dim() == 4 && key.dim() == 4 && cos.dim() == 3 && sin.dim() == 3,
        "RoPE expects rank-four Q/K and rank-three coefficients"
    );
    const int64_t batch = query.size(0);
    const int64_t sequence = query.size(2);
    const int64_t width = query.size(3);
    TORCH_CHECK(
        key.size(0) == batch && key.size(2) == sequence && key.size(3) == width && width % 2 == 0,
        "RoPE Q/K must share batch, sequence, and even head dimensions"
    );
    for (const auto* coefficients : {&cos, &sin}) {
        TORCH_CHECK(
            (coefficients->size(0) == 1 || coefficients->size(0) == batch) &&
                coefficients->size(1) == sequence && coefficients->size(2) == width,
            "RoPE coefficients must match Q/K dimensions or broadcast over the batch"
        );
    }
    TORCH_CHECK(
        query.stride(-1) == 1 && key.stride(-1) == 1 && cos.stride(-1) == 1 && sin.stride(-1) == 1,
        "RoPE expects a contiguous feature axis"
    );

    const c10::cuda::CUDAGuard guard(device);
    // Store the output in token-major order, and expose [B, H, S, D] views.
    auto rotated_query =
        at::empty({batch, sequence, query.size(1), width}, query.options()).transpose(1, 2);
    auto rotated_key = at::empty({batch, sequence, key.size(1), width}, key.options()).transpose(1, 2);
    if (query.numel() == 0 && key.numel() == 0) {
        return {rotated_query, rotated_key};
    }
    const int64_t rows = query.numel() / width + key.numel() / width;
    TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max(), "RoPE rotation grid is too large");
    const auto stream = c10::cuda::getCurrentCUDAStream(query.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "apply_rotary_cuda", [&] {
        apply_rotary_kernel<<<rows, kThreads, 0, stream>>>(
            query.const_data_ptr<scalar_t>(),
            key.const_data_ptr<scalar_t>(),
            cos.const_data_ptr<scalar_t>(),
            sin.const_data_ptr<scalar_t>(),
            rotated_query.mutable_data_ptr<scalar_t>(),
            rotated_key.mutable_data_ptr<scalar_t>(),
            sequence,
            width,
            head_layout(query),
            head_layout(key),
            coefficient_layout(cos),
            coefficient_layout(sin)
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rotated_query, rotated_key};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(tinyllm_cuda, m) {
    m.def("rotary_cos_sin(Tensor positions, Tensor inv_freq, ScalarType dtype) -> (Tensor, Tensor)");
    m.def("apply_rotary(Tensor query, Tensor key, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tinyllm_cuda, CUDA, m) {
    m.impl("rotary_cos_sin", &rotary_cos_sin_cuda);
    m.impl("apply_rotary", &apply_rotary_cuda);
}
