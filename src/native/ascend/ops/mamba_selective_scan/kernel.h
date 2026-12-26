#ifndef INFINI_OPS_ASCEND_MAMBA_SELECTIVE_SCAN_KERNEL_H_
#define INFINI_OPS_ASCEND_MAMBA_SELECTIVE_SCAN_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>

#include "acl/acl.h"
#include "aclrtlaunch_mamba_scan_decode_float.h"
#include "aclrtlaunch_mamba_scan_prefill_float.h"
#include "native/ascend/error_.h"
#include "base/mamba_selective_scan.h"
#include "operator.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

// Optional tuning override for the Mamba scan channel tile. The AscendC
// kernels allocate UB for the compile-time maximum tile, so smaller values
// are always safe and increase the number of AI-core jobs.
inline int64_t mamba_scan_tile_from_env(const char* name, int64_t fallback,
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
  return std::min<int64_t>(max_tile, static_cast<int64_t>(parsed));
}

// Mamba-1 selective scan recurrence.
//
//   A     = -exp(A_log)
//   dt    = softplus(dt + dt_bias)
//   state = state * exp(dt * A) + dt * B * x
//   y     = sum_n(state * C) + D * x
//   out   = y * silu(gate)
//
// Implemented with the ATen/torch_npu backend, computed in float32 to match the
// reference kernel. This is a correctness-first implementation (the recurrence
// is evaluated timestep by timestep); a fused AscendC kernel can replace it for
// throughput.
template <>
class Operator<MambaSelectiveScan, Device::Type::kAscend>
    : public MambaSelectiveScan {
 public:
  using MambaSelectiveScan::MambaSelectiveScan;

  using MambaSelectiveScan::operator();

  bool capture_safe() const override { return false; }

  void operator()(Tensor out, const Tensor x, const Tensor dt, const Tensor b,
                  const Tensor c, const Tensor a_log, const Tensor d,
                  const Tensor gate, const Tensor dt_bias,
                  Tensor state) const override {
    const auto device_index = out.device().index();
    const TorchStreamGuard<Device::Type::kAscend> stream_guard{
        stream_, device_index};
    auto mk = [&](const Tensor& t) {
      return ToAtenTensor<Device::Type::kAscend>(
          const_cast<void*>(t.data()), t.shape(), t.strides(), t.dtype(),
          device_index);
    };
    const int64_t batch = static_cast<int64_t>(x.shape()[0]);
    const int64_t tokens = static_cast<int64_t>(x.shape()[1]);
    const int64_t channels = static_cast<int64_t>(x.shape()[2]);
    const int64_t states = static_cast<int64_t>(a_log.shape()[1]);
    if (tokens == 0) {
      return;
    }

    // Persistent A_T = -exp(A_log).T : [C,N] -> [N,C] (state-dim outer layout).
    auto a_at = mk(a_log).to(at::kFloat).contiguous();
    const void* akey = a_log.data();
    auto cit = a_t_cache_.find(akey);
    if (cit == a_t_cache_.end()) {
      cit = a_t_cache_
                .emplace(akey,
                         (-at::exp(a_at)).transpose(0, 1).contiguous())
                .first;
    }
    const at::Tensor& A_T = cit->second;  // [N, C]

    const auto out_dtype = ToAtenDataType(out.dtype());
    auto out_at = mk(out);      // [B, T, C]
    // Accept both state layouts.  Upstream callers use [B, C, N]; the Ascend
    // 910C path uses [B, N, C].  Convert channel-major inputs to a working
    // [B, N, C] tensor and write the updated row back before returning.
    auto state_in_at = mk(state);
    const bool state_channels_last = state_in_at.dim() == 3 &&
        state_in_at.size(1) == states && state_in_at.size(2) == channels;
    at::Tensor state_at = state_in_at;
    bool state_copy_back = false;
    if (state_channels_last) {
      if (!state_in_at.is_contiguous()) {
        state_at = state_in_at.contiguous();
        state_copy_back = true;
      }
    } else {
      state_at = state_in_at.transpose(1, 2).contiguous();
      state_copy_back = true;
    }
    auto store_state = [&]() {
      if (!state_copy_back) return;
      if (state_channels_last) {
        state_in_at.copy_(state_at);
      } else {
        state_in_at.copy_(state_at.transpose(1, 2));
      }
    };

    // Fused AscendC decode kernel: float32, single token.
    if (dtype_ == DataType::kFloat32 && tokens == 1 &&
        x.dtype() == dtype_ && dt.dtype() == dtype_ && b.dtype() == dtype_ &&
        c.dtype() == dtype_ && gate.dtype() == dtype_ && d.dtype() == dtype_ &&
        dt_bias.dtype() == dtype_ && state.dtype() == DataType::kFloat32) {
      auto dt0 = mk(dt).to(at::kFloat).select(1, 0).contiguous();        // [B,C]
      auto bias0 = mk(dt_bias).to(at::kFloat).contiguous();              // [C]
      auto x0 = mk(x).to(at::kFloat).select(1, 0).contiguous();          // [B,C]
      auto gate0 = mk(gate).to(at::kFloat).select(1, 0);                 // [B,C] strided
      auto b0 = mk(b).to(at::kFloat).select(1, 0);                       // [B,N] strided
      auto c0 = mk(c).to(at::kFloat).select(1, 0);                       // [B,N] strided
      auto d_at = mk(d).to(at::kFloat).contiguous();                     // [C]
      auto out0 = out_at.select(1, 0);                                   // [B,C]
      const int64_t c_tile = mamba_scan_tile_from_env(
          "INFINI_MAMBA_DECODE_CTILE", 1024, 1024);
      const int64_t ntiles = (channels + c_tile - 1) / c_tile;
      const size_t grid = static_cast<size_t>(batch * ntiles);
      auto stream = static_cast<aclrtStream>(stream_);
      ascend::CheckAcl(
          aclrtlaunch_mamba_scan_decode_float(
              grid, stream,
              const_cast<void*>(out0.data_ptr()),
              const_cast<void*>(dt0.data_ptr()),
              const_cast<void*>(bias0.data_ptr()),
              const_cast<void*>(x0.data_ptr()),
              const_cast<void*>(b0.data_ptr()),
              const_cast<void*>(c0.data_ptr()),
              const_cast<void*>(A_T.data_ptr()),
              const_cast<void*>(d_at.data_ptr()),
              const_cast<void*>(gate0.data_ptr()),
              const_cast<void*>(state_at.data_ptr()),
              static_cast<size_t>(batch), static_cast<size_t>(channels),
              static_cast<size_t>(states), static_cast<size_t>(c_tile), grid,
              static_cast<size_t>(gate0.strides()[0]),
              static_cast<size_t>(b0.strides()[0]),
              static_cast<size_t>(c0.strides()[0])),
          "mamba_scan_decode");
      // out = (dot + x*D) * silu(gate) is applied inside the kernel.
      store_state();
      return;
    }

    // Fused AscendC prefill kernel: float32, multi-token (collapses the
    // chunked ATen scan's ~1000 ops/layer into one launch).
    if (dtype_ == DataType::kFloat32 && tokens > 1 && states <= 16 &&
        x.dtype() == dtype_ && dt.dtype() == dtype_ && b.dtype() == dtype_ &&
        c.dtype() == dtype_ && gate.dtype() == dtype_ && d.dtype() == dtype_ &&
        dt_bias.dtype() == dtype_ && state.dtype() == DataType::kFloat32) {
      auto dt_c = mk(dt).to(at::kFloat).contiguous();                      // [B,T,C]
      auto bias_c = mk(dt_bias).to(at::kFloat).contiguous();               // [C]
      auto x_c = mk(x).to(at::kFloat).contiguous();                        // [B,T,C]
      auto b_c = mk(b).to(at::kFloat);                                     // [B,T,N] strided
      auto c_c = mk(c).to(at::kFloat);                                     // [B,T,N] strided
      auto d_c = mk(d).to(at::kFloat).contiguous();                        // [C]
      auto gate_c = mk(gate).to(at::kFloat);                              // [B,T,C] strided
      // Long prefills benefit from more AI-core jobs; short prompts keep the
      // larger tile to avoid per-job setup overhead.
      const int64_t default_tile = tokens >= 2048 ? 256 : 512;
      const int64_t c_tile = mamba_scan_tile_from_env(
          "INFINI_MAMBA_PREFILL_CTILE", default_tile, 512);
      const int64_t ntiles = (channels + c_tile - 1) / c_tile;
      const size_t grid = static_cast<size_t>(batch * ntiles);
      auto stream = static_cast<aclrtStream>(stream_);
      ascend::CheckAcl(
          aclrtlaunch_mamba_scan_prefill_float(
              grid, stream,
              const_cast<void*>(out_at.data_ptr()),
              const_cast<void*>(dt_c.data_ptr()),
              const_cast<void*>(x_c.data_ptr()),
              const_cast<void*>(b_c.data_ptr()),
              const_cast<void*>(c_c.data_ptr()),
              const_cast<void*>(A_T.data_ptr()),
              const_cast<void*>(d_c.data_ptr()),
              const_cast<void*>(gate_c.data_ptr()),
              const_cast<void*>(state_at.data_ptr()),
              const_cast<void*>(bias_c.data_ptr()),
              static_cast<size_t>(batch), static_cast<size_t>(channels),
              static_cast<size_t>(states), static_cast<size_t>(tokens),
              static_cast<size_t>(c_tile), grid,
              static_cast<size_t>(gate_c.strides()[0]),
              static_cast<size_t>(gate_c.strides()[1]),
              static_cast<size_t>(b_c.strides()[0]),
              static_cast<size_t>(b_c.strides()[1]),
              static_cast<size_t>(c_c.strides()[0]),
              static_cast<size_t>(c_c.strides()[1])),
          "mamba_scan_prefill");
      // out = (dot + x*D) * silu(gate) is applied inside the kernel.
      store_state();
      return;
    }

    // ATen fallback (prefill / non-float32): [B, N, C] layout.
    auto x_at = mk(x).to(at::kFloat).contiguous();
    auto dt_at = mk(dt).to(at::kFloat).contiguous();
    auto b_at = mk(b).to(at::kFloat).contiguous();
    auto c_at = mk(c).to(at::kFloat).contiguous();
    auto d_at = mk(d).to(at::kFloat).contiguous();
    auto gate_at = mk(gate).to(at::kFloat).contiguous();
    auto bias_at = mk(dt_bias).to(at::kFloat).contiguous();
    auto s = state_at.narrow(0, 0, batch).to(at::kFloat).contiguous().clone();

    if (tokens == 1) {
      auto sp = at::softplus(dt_at.select(1, 0) + bias_at.unsqueeze(0));
      auto disc = at::exp(A_T.unsqueeze(0) * sp.unsqueeze(1));  // [B,N,C]
      auto b0 = b_at.select(1, 0).unsqueeze(-1);
      auto x0 = x_at.select(1, 0);
      auto u = sp.unsqueeze(1) * b0 * x0.unsqueeze(1);
      s.mul_(disc).add_(u);
      auto dot = (s * c_at.select(1, 0).unsqueeze(-1)).sum(1);  // [B,C]
      auto y = at::addcmul(dot, x0, d_at.unsqueeze(0));
      y.mul_(at::silu(gate_at.select(1, 0)));
      out_at.select(1, 0).copy_(y.to(out_dtype));
    } else {
      const int64_t chunk = 8;
      const auto AT4 = A_T.unsqueeze(0).unsqueeze(0);  // [1,1,N,C]
      const auto bias3 = bias_at.view({1, 1, channels});
      for (int64_t t0 = 0; t0 < tokens; t0 += chunk) {
        const int64_t len = std::min<int64_t>(chunk, tokens - t0);
        auto sp_c = at::softplus(dt_at.narrow(1, t0, len) + bias3);  // [B,len,C]
        auto disc_c = at::exp(AT4 * sp_c.unsqueeze(2));              // [B,len,N,C]
        auto b_c = b_at.narrow(1, t0, len).unsqueeze(-1);            // [B,len,N,1]
        auto x_c = x_at.narrow(1, t0, len).unsqueeze(2);             // [B,len,1,C]
        auto u_c = sp_c.unsqueeze(2) * b_c * x_c;                    // [B,len,N,C]
        for (int64_t l = 0; l < len; ++l) {
          s.mul_(disc_c.select(1, l)).add_(u_c.select(1, l));        // [B,N,C]
          auto dot = (s * c_at.select(1, t0 + l).unsqueeze(-1)).sum(1);
          auto y = at::addcmul(dot, x_at.select(1, t0 + l), d_at.unsqueeze(0));
          y.mul_(at::silu(gate_at.select(1, t0 + l)));
          out_at.select(1, t0 + l).copy_(y.to(out_dtype));
        }
      }
    }
    state_at.narrow(0, 0, batch).copy_(s);
    store_state();
  }

 private:
  mutable std::unordered_map<const void*, at::Tensor> a_t_cache_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_MAMBA_SELECTIVE_SCAN_KERNEL_H_
