#include <ATen/ATen.h>
#include <torch/library.h>

#include <cstdint>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> rmsnorm_forward_musa(
    const at::Tensor& input,
    const at::Tensor& weight,
    double epsilon);

std::tuple<at::Tensor, at::Tensor> rmsnorm_backward_musa(
    const at::Tensor& input,
    const at::Tensor& grad_output,
    const at::Tensor& weight,
    const at::Tensor& inverse_rms);

TORCH_LIBRARY(rmsnorm_musa, module) {
  module.def("forward(Tensor input, Tensor weight, float epsilon) -> (Tensor, Tensor)");
  module.def(
      "backward(Tensor input, Tensor grad_output, Tensor weight, Tensor inverse_rms) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(rmsnorm_musa, PrivateUse1, module) {
  module.impl("forward", &rmsnorm_forward_musa);
  module.impl("backward", &rmsnorm_backward_musa);
}
