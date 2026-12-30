#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "base/layer_norm.h"
#include "operator.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

// Inference LayerNorm over the last dimension (VideoNSA vision tower).
// Backed by the ATen/torch_npu implementation.
template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;

  using LayerNorm::operator();

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    const auto device_index = out.device().index();
    const TorchStreamGuard<Device::Type::kAscend> stream_guard{
        stream_, device_index};

    auto in_at = ToAtenTensor<Device::Type::kAscend>(
        const_cast<void*>(input.data()), input.shape(), input.strides(),
        input.dtype(), device_index);
    auto weight_at = ToAtenTensor<Device::Type::kAscend>(
                         const_cast<void*>(weight.data()), weight.shape(),
                         weight.strides(), weight.dtype(), device_index)
                         .contiguous();
    std::optional<at::Tensor> bias_at;
    if (bias.has_value()) {
      bias_at = ToAtenTensor<Device::Type::kAscend>(
                    const_cast<void*>(bias->data()), bias->shape(),
                    bias->strides(), bias->dtype(), device_index)
                    .contiguous();
    }
    auto out_at = ToAtenTensor<Device::Type::kAscend>(
        out.data(), out.shape(), out.strides(), out.dtype(), device_index);

    std::vector<int64_t> norm_shape{static_cast<int64_t>(input.shape().back())};
    auto y = at::layer_norm(in_at, norm_shape, weight_at, bias_at,
                            static_cast<double>(eps));
    out_at.copy_(y);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
