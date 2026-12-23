#include <ATen/ATen.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/DeviceType.h>
#include <c10/musa/MUSAException.h>
#include <c10/util/BFloat16.h>
#include <musa_bf16.h>
#include <c10/musa/MUSAStream.h>

#include <cmath>
#include <cstdint>
#include <tuple>

// The normal build is deliberately mutation-free.  The two non-zero values
// are used only by the isolated fault-injection runner; they are compile-time
// variants of this same dispatcher, never Python tensor stand-ins.
#ifndef RMSNORM_MUTATION
#define RMSNORM_MUTATION 0
#endif

#define RMSNORM_MUTATION_NO_STORE 1
#define RMSNORM_MUTATION_WRONG_ROW 2

namespace {

constexpr int kThreads = 256;

template <typename scalar_t>
__device__ inline float to_float(scalar_t value) {
  return static_cast<float>(value);
}

template <typename scalar_t>
__device__ inline scalar_t from_float(float value) {
  return static_cast<scalar_t>(value);
}

template <typename scalar_t>
__global__ void rmsnorm_forward_kernel(
    const scalar_t* input,
    const scalar_t* weight,
    scalar_t* output,
    float* inverse_rms,
    int64_t rows,
    int64_t hidden_size,
    int64_t input_row_stride,
    int64_t input_col_stride,
    int64_t output_row_stride,
    int64_t output_col_stride,
    float epsilon) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }

  const int64_t source_row =
      RMSNORM_MUTATION == RMSNORM_MUTATION_WRONG_ROW && rows > 1
          ? (row + 1) % rows
          : row;
  const scalar_t* input_row = input + source_row * input_row_stride;
  scalar_t* output_row = output + row * output_row_stride;
  float sum_squares = 0.0f;
  for (int64_t column = 0; column < hidden_size; ++column) {
    const float value = to_float(input_row[column * input_col_stride]);
    sum_squares += value * value;
  }

  const float inv = 1.0f / sqrtf(sum_squares / static_cast<float>(hidden_size) + epsilon);
  // No-store is a real native mutation: the output and saved value are not
  // written by this kernel.  The host-side NaN initialization below makes the
  // comparator deterministic while preserving the absence of device stores.
#if RMSNORM_MUTATION != RMSNORM_MUTATION_NO_STORE
  inverse_rms[row] = inv;
#endif
  for (int64_t column = 0; column < hidden_size; ++column) {
    const float normalized = to_float(input_row[column * input_col_stride]) * inv;
    // ReferenceLlamaRMSNorm casts the normalized value to the input dtype
    // before the elementwise weight multiply. Keep that rounding boundary.
    const scalar_t normalized_quantized = from_float<scalar_t>(normalized);
    const float scaled = to_float(normalized_quantized) * to_float(weight[column]);
#if RMSNORM_MUTATION != RMSNORM_MUTATION_NO_STORE
    output_row[column * output_col_stride] = from_float<scalar_t>(scaled);
#endif
  }
}

template <typename scalar_t>
__global__ void rmsnorm_backward_rows_kernel(
    const scalar_t* input,
    const scalar_t* grad_output,
    const scalar_t* weight,
    const float* inverse_rms,
    scalar_t* grad_input,
    float* grad_weight_rows,
    int64_t rows,
    int64_t hidden_size,
    int64_t input_row_stride,
    int64_t input_col_stride,
    int64_t grad_output_row_stride,
    int64_t grad_output_col_stride,
    int64_t grad_input_row_stride,
    int64_t grad_input_col_stride) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }

  const int64_t source_row =
      RMSNORM_MUTATION == RMSNORM_MUTATION_WRONG_ROW && rows > 1
          ? (row + 1) % rows
          : row;
  const scalar_t* input_row = input + source_row * input_row_stride;
  const scalar_t* grad_output_row = grad_output + row * grad_output_row_stride;
  scalar_t* grad_input_row = grad_input + row * grad_input_row_stride;
  const float inv = inverse_rms[source_row];

  float dot = 0.0f;
  for (int64_t column = 0; column < hidden_size; ++column) {
    const float x = to_float(input_row[column * input_col_stride]);
    const float x_hat = x * inv;
    const float dy = to_float(grad_output_row[column * grad_output_col_stride]);
    dot += dy * to_float(weight[column]) * x_hat;
  }
  dot /= static_cast<float>(hidden_size);

  for (int64_t column = 0; column < hidden_size; ++column) {
    const float x = to_float(input_row[column * input_col_stride]);
    const float x_hat = x * inv;
    const float dy = to_float(grad_output_row[column * grad_output_col_stride]);
    const float w = to_float(weight[column]);
    const float dx = inv * (dy * w - x_hat * dot);
#if RMSNORM_MUTATION != RMSNORM_MUTATION_NO_STORE
    grad_input_row[column * grad_input_col_stride] = from_float<scalar_t>(dx);
#endif

    // Match the forward cast boundary for d(weight), while accumulating in
    // FP32 in a separate deterministic reduction kernel.
    const scalar_t x_hat_quantized = from_float<scalar_t>(x_hat);
#if RMSNORM_MUTATION != RMSNORM_MUTATION_NO_STORE
    grad_weight_rows[row * hidden_size + column] =
        dy * to_float(x_hat_quantized);
#endif
  }
}

template <typename scalar_t>
__global__ void rmsnorm_reduce_weight_kernel(
    const float* grad_weight_rows,
    scalar_t* grad_weight,
    int64_t rows,
    int64_t hidden_size) {
  const int64_t column = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= hidden_size) {
    return;
  }

  float sum = 0.0f;
  for (int64_t row = 0; row < rows; ++row) {
    sum += grad_weight_rows[row * hidden_size + column];
  }
#if RMSNORM_MUTATION != RMSNORM_MUTATION_NO_STORE
  grad_weight[column] = from_float<scalar_t>(sum);
#endif
}

template <typename scalar_t>
std::tuple<at::Tensor, at::Tensor> launch_forward(
    const at::Tensor& input,
    const at::Tensor& weight,
    double epsilon) {
  const int64_t rows = input.size(0);
  const int64_t hidden_size = input.size(1);
#if RMSNORM_MUTATION == RMSNORM_MUTATION_NO_STORE
  // NaNs are initialized by the host, not by the kernel, so a suppressed
  // store can never accidentally pass an allclose comparison.
  auto output = at::empty_strided(input.sizes(), input.strides(), input.options());
  output.fill_(std::nanf(""));
#else
  auto output = at::empty_strided(input.sizes(), input.strides(), input.options());
#endif
#if RMSNORM_MUTATION == RMSNORM_MUTATION_NO_STORE
  // Initialize every suppressed destination with NaNs on the host so a
  // no-store mutation cannot accidentally inherit allocator contents.
  auto inverse_rms = at::full({rows}, std::nanf(""), input.options().dtype(at::kFloat));
#else
  auto inverse_rms = at::empty({rows}, input.options().dtype(at::kFloat));
#endif
  const dim3 block(kThreads, 1, 1);
  const dim3 grid((static_cast<uint64_t>(rows) + kThreads - 1) / kThreads, 1, 1);
  const auto stream = c10::musa::getCurrentMUSAStream(input.device().index());
  rmsnorm_forward_kernel<scalar_t><<<grid, block, 0, stream>>>(
      static_cast<const scalar_t*>(input.data_ptr()),
      static_cast<const scalar_t*>(weight.data_ptr()),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<float*>(inverse_rms.data_ptr()),
      rows,
      hidden_size,
      input.stride(0),
      input.stride(1),
      output.stride(0),
      output.stride(1),
      static_cast<float>(epsilon));
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return {output, inverse_rms};
}

template <typename scalar_t>
std::tuple<at::Tensor, at::Tensor> launch_backward(
    const at::Tensor& input,
    const at::Tensor& grad_output,
    const at::Tensor& weight,
    const at::Tensor& inverse_rms) {
  const int64_t rows = input.size(0);
  const int64_t hidden_size = input.size(1);
#if RMSNORM_MUTATION == RMSNORM_MUTATION_NO_STORE
  auto grad_input = at::empty_strided(input.sizes(), input.strides(), input.options());
  grad_input.fill_(std::nanf(""));
#else
  auto grad_input = at::empty_strided(input.sizes(), input.strides(), input.options());
#endif
  auto grad_weight_rows = at::empty({rows, hidden_size}, input.options().dtype(at::kFloat));
#if RMSNORM_MUTATION == RMSNORM_MUTATION_NO_STORE
  grad_weight_rows.fill_(std::nanf(""));
#endif
  auto grad_weight = at::empty_like(weight);
  const dim3 block(kThreads, 1, 1);
  const dim3 row_grid((static_cast<uint64_t>(rows) + kThreads - 1) / kThreads, 1, 1);
  const auto stream = c10::musa::getCurrentMUSAStream(input.device().index());
  rmsnorm_backward_rows_kernel<scalar_t><<<row_grid, block, 0, stream>>>(
      static_cast<const scalar_t*>(input.data_ptr()),
      static_cast<const scalar_t*>(grad_output.data_ptr()),
      static_cast<const scalar_t*>(weight.data_ptr()),
      static_cast<const float*>(inverse_rms.data_ptr()),
      static_cast<scalar_t*>(grad_input.data_ptr()),
      static_cast<float*>(grad_weight_rows.data_ptr()),
      rows,
      hidden_size,
      input.stride(0),
      input.stride(1),
      grad_output.stride(0),
      grad_output.stride(1),
      grad_input.stride(0),
      grad_input.stride(1));
  C10_MUSA_KERNEL_LAUNCH_CHECK();

  const dim3 weight_grid(
      (static_cast<uint64_t>(hidden_size) + kThreads - 1) / kThreads, 1, 1);
  rmsnorm_reduce_weight_kernel<scalar_t><<<weight_grid, block, 0, stream>>>(
      static_cast<const float*>(grad_weight_rows.data_ptr()),
      static_cast<scalar_t*>(grad_weight.data_ptr()),
      rows,
      hidden_size);
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return {grad_input, grad_weight};
}

void check_common(
    const at::Tensor& input,
    const at::Tensor& weight,
    const char* operation) {
  TORCH_CHECK(
      input.device().type() == c10::DeviceType::PrivateUse1,
      operation,
      " requires MUSA tensors; refusing a CPU/CUDA fallback");
  TORCH_CHECK(input.dim() == 2, operation, " expects a 2-D flattened input");
  TORCH_CHECK(input.size(1) > 0, operation, " expects a non-empty hidden dimension");
  TORCH_CHECK(
      input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16,
      operation,
      " supports only FP32 and BF16");
  TORCH_CHECK(weight.device() == input.device(), operation, " input/weight devices differ");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == input.size(1), operation, " bad weight shape");
  TORCH_CHECK(weight.is_contiguous(), operation, " requires a contiguous weight");
  TORCH_CHECK(input.stride(0) >= 0 && input.stride(1) >= 0, operation, " negative strides are unsupported");
}

} // namespace

std::tuple<at::Tensor, at::Tensor> rmsnorm_forward_musa(
    const at::Tensor& input,
    const at::Tensor& weight,
    double epsilon) {
  check_common(input, weight, "rmsnorm_forward");
  TORCH_CHECK(epsilon >= 0.0, "rmsnorm_forward expects a non-negative epsilon");
  if (input.scalar_type() == at::kFloat) {
    return launch_forward<float>(input, weight, epsilon);
  }
  return launch_forward<__mt_bfloat16>(input, weight, epsilon);
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_backward_musa(
    const at::Tensor& input,
    const at::Tensor& grad_output,
    const at::Tensor& weight,
    const at::Tensor& inverse_rms) {
  check_common(input, weight, "rmsnorm_backward");
  TORCH_CHECK(grad_output.device() == input.device(), "rmsnorm_backward devices differ");
  TORCH_CHECK(grad_output.sizes() == input.sizes(), "rmsnorm_backward shape mismatch");
  TORCH_CHECK(grad_output.scalar_type() == input.scalar_type(), "rmsnorm_backward dtype mismatch");
  TORCH_CHECK(inverse_rms.device() == input.device(), "rmsnorm_backward inverse_rms device mismatch");
  TORCH_CHECK(inverse_rms.scalar_type() == at::kFloat && inverse_rms.numel() == input.size(0), "rmsnorm_backward bad inverse_rms");
  if (input.scalar_type() == at::kFloat) {
    return launch_backward<float>(input, grad_output, weight, inverse_rms);
  }
  return launch_backward<__mt_bfloat16>(input, grad_output, weight, inverse_rms);
}
