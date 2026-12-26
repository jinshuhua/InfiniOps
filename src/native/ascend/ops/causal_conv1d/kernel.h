#ifndef INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <unordered_map>
#include <stdexcept>

#include "acl/acl.h"
#include "aclrtlaunch_causal_conv1d_fused_float.h"
#include "native/ascend/error_.h"
#include "base/causal_conv1d.h"
#include "operator.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

namespace {
inline bool ascend_910c_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("INFINILM_ASCEND_910C");
    return value != nullptr && std::string(value) == "1";
  }();
  return enabled;
}

inline int64_t causal_conv_tile_from_env(const char* name, int64_t fallback,
                                         int64_t max_tile) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || parsed <= 0) {
    return fallback;
  }
  return parsed > max_tile ? max_tile : static_cast<int64_t>(parsed);
}
}  // namespace

// Depthwise causal conv1d with a sliding conv_state window (Mamba mixer).
//
// Implemented with the ATen/torch_npu backend: the persisted history is
// concatenated in front of the tokens and the depthwise kernel is applied as a
// small sum of shifted multiplies (kernel width is 4 for Mamba-1).
template <>
class Operator<CausalConv1d, Device::Type::kAscend> : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;

  using CausalConv1d::operator();

  bool capture_safe() const override { return false; }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    if (cu_seqlens.has_value()) {
      throw std::runtime_error(
          "Ascend CausalConv1d: packed cu_seqlens input is not supported");
    }
    const auto device_index = out.device().index();
    const TorchStreamGuard<Device::Type::kAscend> stream_guard{
        stream_, device_index};
    auto mk = [&](const Tensor& t) {
      return ToAtenTensor<Device::Type::kAscend>(
          const_cast<void*>(t.data()), t.shape(), t.strides(), t.dtype(),
          device_index);
    };
    const int64_t batch = static_cast<int64_t>(qkv.shape()[0]);
    const int64_t tokens = static_cast<int64_t>(qkv.shape()[1]);
    const int64_t channels = static_cast<int64_t>(qkv.shape()[2]);
    const int64_t kernel = static_cast<int64_t>(weight.shape()[2]);
    const int64_t hist = kernel - 1;
    if (tokens == 0) {
      return;
    }
    const auto f32 = DataType::kFloat32;
    const bool is_910c = ascend_910c_enabled();
    auto out_at = mk(out);          // [B, T, C]
    auto state_at = mk(conv_state);
    // Upstream callers (e.g. Qwen3Next) keep the state channel-major
    // [pool, C, K-1]; the Ascend Mamba path may use [pool, K-1, C].
    const bool state_channels_last = hist > 0 &&
        conv_state.shape()[1] == hist && conv_state.shape()[2] == channels;
    // The 910C Mamba specialization uses channels-last state and relies on the
    // fused kernel applying SiLU.  Channels-first callers (e.g. Qwen3Next)
    // keep the base CausalConv1d contract and apply activation themselves.
    const bool fuse_silu = is_910c && state_channels_last;
    at::Tensor state_work = state_channels_last
        ? state_at
        : state_at.transpose(1, 2);

    // Persistent wT = weight[:,0,:].T : [C,K] -> [K,C] (cached per weight ptr).
    auto w_at = mk(weight).to(at::kFloat).contiguous();
    const void* wkey = weight.data();
    auto wit = wT_cache_.find(wkey);
    if (wit == wT_cache_.end()) {
      wit = wT_cache_.emplace(wkey, w_at.select(1, 0).t().contiguous()).first;
    }
    const at::Tensor& WT = wit->second;  // [K, C]

    at::Tensor bias_at;
    if (bias.has_value()) {
      bias_at = mk(*bias).to(at::kFloat).contiguous();
    } else {
      bias_at = at::zeros({channels}, w_at.options());
    }

    const bool simple = qkv.dtype() == f32 && conv_state.dtype() == f32 &&
        weight.dtype() == f32 && out.dtype() == f32 &&
        !initial_state_indices.has_value() &&
        !final_state_indices.has_value() && final_conv_state.has_value() &&
        final_conv_state->data() == conv_state.data() &&
        final_conv_state->shape() == conv_state.shape() &&
        final_conv_state->strides() == conv_state.strides() &&
        fuse_silu && state_work.is_contiguous();
    if (simple) {
      auto x_c = mk(qkv).to(at::kFloat);  // may be a strided view
      const int64_t default_tile = tokens >= 2048 ? 256 : 512;
      const int64_t c_tile = causal_conv_tile_from_env(
          "INFINI_MAMBA_CAUSAL_CONV_CTILE", default_tile, 512);
      const int64_t ntiles = (channels + c_tile - 1) / c_tile;
      const size_t grid = static_cast<size_t>(batch * ntiles);
      auto stream = static_cast<aclrtStream>(stream_);
      ascend::CheckAcl(
          aclrtlaunch_causal_conv1d_fused_float(
              grid, stream, out_at.data_ptr(),
              const_cast<void*>(x_c.data_ptr()),
              const_cast<void*>(WT.data_ptr()),
              const_cast<void*>(bias_at.data_ptr()),
              const_cast<void*>(state_at.data_ptr()), static_cast<size_t>(batch),
              static_cast<size_t>(tokens), static_cast<size_t>(channels),
              static_cast<size_t>(kernel), static_cast<size_t>(c_tile), grid,
              static_cast<size_t>(x_c.strides()[0]),
              static_cast<size_t>(x_c.strides()[1])),
          "causal_conv1d_fused");
      // SiLU is applied inside the fused kernel for the Mamba 910C layout.
      return;
    }

    // ATen fallback (works on both state layouts; supports indices/packed).
    auto x = mk(qkv).to(at::kFloat).contiguous();  // [B, T, C]
    at::Tensor initial;
    if (initial_state_indices.has_value()) {
      auto idx = mk(*initial_state_indices).to(at::kLong);
      initial = state_work.index_select(0, idx);
    } else {
      initial = state_work.narrow(0, 0, batch);
    }
    initial = initial.contiguous();                                        // [B,K-1,C]
    auto full = at::cat({initial, x}, 1);                                  // [B,T+K-1,C]
    auto w2 = w_at.select(1, 0);                                           // [C,K]
    auto acc = (full.unfold(1, kernel, 1) *
                w2.reshape({1, 1, channels, kernel}))
                   .sum(3);                                                // [B,T,C]
    acc = acc + bias_at.view({1, 1, channels});
    if (fuse_silu) {
      acc = at::silu(acc);
    }
    out_at.copy_(acc);

    auto new_state = full.narrow(1, tokens, hist).contiguous();  // [B,K-1,C]
    if (final_state_indices.has_value()) {
      auto idx = mk(*final_state_indices).to(at::kLong);
      state_work.index_copy_(0, idx, new_state);
    } else if (final_conv_state.has_value()) {
      auto dst = mk(*final_conv_state);
      const bool dst_channels_last = hist > 0 &&
          final_conv_state->shape()[1] == hist &&
          final_conv_state->shape()[2] == channels;
      auto dst_work = dst_channels_last ? dst : dst.transpose(1, 2);
      dst_work.narrow(0, 0, batch).copy_(new_state);
    } else {
      state_work.narrow(0, 0, batch).copy_(new_state);
    }
  }

 private:
  mutable std::unordered_map<const void*, at::Tensor> wT_cache_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_
