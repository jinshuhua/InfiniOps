#ifndef INFINI_OPS_ASCEND_MROPE_KERNEL_H_
#define INFINI_OPS_ASCEND_MROPE_KERNEL_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_rope_with_sin_cos_cache.h"
#include "base/mrope.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

// VideoNSA / Qwen2.5-VL multimodal RoPE (3-section mrope).
//
// The hot path uses CANN's fused RopeWithSinCosCache kernel (position lookup
// plus rotation in one launch) when VideoNSA supplies the shared [cos | sin]
// cache as adjacent views.  A capture-safe ATen/torch_npu fallback keeps the
// operator usable for other cache layouts and for devices without the fused
// kernel. The numeric contract matches the reference CUDA kernel: the first
// `rot/2` frequencies are split into temporal/height/width sections (optionally
// interleaved), positions are selected per axis from a `[3, tokens]` table, and
// dims beyond `rot` are copied through unchanged.
template <>
class Operator<Mrope, Device::Type::kAscend> : public Mrope {
 public:
  using Mrope::Mrope;

  using Mrope::operator();

  bool capture_safe() const override { return false; }

 private:
  // Steady decode calls repeat the same descriptors/executor across all
  // layers while only the data pointers change.  Keep one executable state
  // per tiny decode shape; prefill shapes keep the original single-shot path.
  struct FusedRopeCache {
    aclDataType dtype{ACL_DT_UNDEFINED};
    int64_t tokens{0};
    int64_t q_dim{0};
    int64_t k_dim{0};
    int64_t q_stride0{0};
    int64_t q_stride1{0};
    int64_t k_stride0{0};
    int64_t k_stride1{0};
    int64_t qo_stride0{0};
    int64_t qo_stride1{0};
    int64_t ko_stride0{0};
    int64_t ko_stride1{0};
    int64_t p_stride0{0};
    int64_t max_seq{0};
    int64_t half{0};
    int64_t head{0};
    int64_t rot{0};
    int64_t st{0};
    int64_t sh{0};
    int64_t sw{0};
    bool has_section{false};
    aclTensor* t_q{nullptr};
    aclTensor* t_k{nullptr};
    aclTensor* t_qo{nullptr};
    aclTensor* t_ko{nullptr};
    aclTensor* t_p{nullptr};
    aclTensor* t_cache{nullptr};
    aclIntArray* section{nullptr};
    aclOpExecutor* executor{nullptr};
    uint64_t workspace_size{0};
  };

  bool TryFusedRopeCached(const Tensor q, const Tensor k, const Tensor cos,
                          const Tensor p, int head, int rot, int st, int sh,
                          int sw, Tensor qo, Tensor ko) const {
    const auto dtype = ascend::ToAclDtype(q.dtype());
    const int64_t tokens = static_cast<int64_t>(q.size(0));
    const int64_t max_seq = static_cast<int64_t>(cos.size(0));
    const int64_t half = static_cast<int64_t>(cos.size(1));
    for (const auto& e : fused_rope_caches_) {
      if (e->dtype != dtype || e->tokens != tokens ||
          e->q_dim != static_cast<int64_t>(q.size(1)) ||
          e->k_dim != static_cast<int64_t>(k.size(1)) ||
          e->q_stride0 != q.stride(0) || e->q_stride1 != q.stride(1) ||
          e->k_stride0 != k.stride(0) || e->k_stride1 != k.stride(1) ||
          e->qo_stride0 != qo.stride(0) || e->qo_stride1 != qo.stride(1) ||
          e->ko_stride0 != ko.stride(0) || e->ko_stride1 != ko.stride(1) ||
          e->p_stride0 != p.stride(0) || e->max_seq != max_seq ||
          e->half != half || e->head != head || e->rot != rot ||
          e->st != st || e->sh != sh || e->sw != sw ||
          e->has_section != (p.ndim() == 2)) {
        continue;
      }
      aclSetRawTensorAddr(e->t_q, const_cast<void*>(q.data()));
      aclSetRawTensorAddr(e->t_k, const_cast<void*>(k.data()));
      aclSetRawTensorAddr(e->t_qo, qo.data());
      aclSetRawTensorAddr(e->t_ko, ko.data());
      aclSetRawTensorAddr(e->t_p, const_cast<void*>(p.data()));
      aclSetRawTensorAddr(e->t_cache, const_cast<void*>(cos.data()));
      auto stream = static_cast<aclrtStream>(stream_);
      auto& arena =
          ascend::GetWorkspacePool().Ensure(stream, e->workspace_size);
      return aclnnRopeWithSinCosCache(arena.buf, e->workspace_size,
                                      e->executor, stream) == ACL_SUCCESS;
    }

    auto e = std::make_unique<FusedRopeCache>();
    e->dtype = dtype;
    e->tokens = tokens;
    e->q_dim = static_cast<int64_t>(q.size(1));
    e->k_dim = static_cast<int64_t>(k.size(1));
    e->q_stride0 = q.stride(0);
    e->q_stride1 = q.stride(1);
    e->k_stride0 = k.stride(0);
    e->k_stride1 = k.stride(1);
    e->qo_stride0 = qo.stride(0);
    e->qo_stride1 = qo.stride(1);
    e->ko_stride0 = ko.stride(0);
    e->ko_stride1 = ko.stride(1);
    e->p_stride0 = p.stride(0);
    e->max_seq = max_seq;
    e->half = half;
    e->head = head;
    e->rot = rot;
    e->st = st;
    e->sh = sh;
    e->sw = sw;
    e->has_section = p.ndim() == 2;

    e->t_q = ascend::BuildAclTensor(q);
    e->t_k = ascend::BuildAclTensor(k);
    e->t_qo = ascend::BuildAclTensor(qo);
    e->t_ko = ascend::BuildAclTensor(ko);
    e->t_p = ascend::BuildAclTensor(p);
    Tensor packed_cache{const_cast<void*>(cos.data()),
                        Tensor::Shape{static_cast<size_t>(max_seq),
                                      static_cast<size_t>(2 * half)},
                        cos.dtype(), cos.device(),
                        Tensor::Strides{static_cast<int64_t>(2 * half), 1}};
    e->t_cache = ascend::BuildAclTensor(packed_cache);
    if (!e->t_q || !e->t_k || !e->t_qo || !e->t_ko || !e->t_p ||
        !e->t_cache) {
      return false;
    }
    if (p.ndim() == 2) {
      int64_t values[3] = {st, sh, sw};
      e->section = aclCreateIntArray(values, 3);
      if (e->section == nullptr) return false;
    }
    const auto ret = aclnnRopeWithSinCosCacheGetWorkspaceSize(
        e->t_p, e->t_q, e->t_k, e->t_cache, e->section,
        static_cast<int64_t>(head), /*isNeoxStyle=*/true, e->t_qo, e->t_ko,
        &e->workspace_size, &e->executor);
    if (ret != ACL_SUCCESS || e->executor == nullptr) {
      if (e->section != nullptr) aclDestroyIntArray(e->section);
      return false;
    }
    if (aclSetAclOpExecutorRepeatable(e->executor) != ACL_SUCCESS) {
      if (e->section != nullptr) aclDestroyIntArray(e->section);
      return false;
    }
    FusedRopeCache* cached = e.get();
    fused_rope_caches_.push_back(std::move(e));
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, cached->workspace_size);
    return aclnnRopeWithSinCosCache(arena.buf, cached->workspace_size,
                                    cached->executor, stream) == ACL_SUCCESS;
  }

  bool TryFusedRope(const Tensor q, const Tensor k, const Tensor cos,
                    const Tensor sin, const Tensor p, int head, int rot,
                    int st, int sh, int sw, bool interleaved, Tensor qo,
                    Tensor ko) const {
    if (interleaved || p.dtype() != DataType::kInt64) return false;
    if (!(q.dtype() == DataType::kBFloat16 ||
          q.dtype() == DataType::kFloat16 ||
          q.dtype() == DataType::kFloat32)) {
      return false;
    }
    if (q.dtype() != k.dtype() || q.dtype() != cos.dtype() ||
        q.dtype() != sin.dtype() || q.dtype() != qo.dtype() ||
        q.dtype() != ko.dtype()) {
      return false;
    }
    if (head <= 0 || rot <= 0 || rot > head || (rot % 2) != 0) return false;
    if (q.dtype() == DataType::kFloat32) {
      if (head % 16 != 0) return false;
    } else if (head % 32 != 0) {
      return false;
    }
    if (q.ndim() != 2 || k.ndim() != 2 || qo.ndim() != 2 || ko.ndim() != 2) {
      return false;
    }
    if (!qo.IsContiguous() || !ko.IsContiguous()) return false;
    if (qo.data() == q.data() || ko.data() == k.data()) return false;
    if (ascend::IsAscend310P()) return false;

    // The shared cache is [cos | sin]; accept only the adjacent-view form.
    if (cos.ndim() != 2 || sin.ndim() != 2 ||
        cos.size(0) != sin.size(0) || cos.size(1) != sin.size(1)) {
      return false;
    }
    const int64_t max_seq = static_cast<int64_t>(cos.size(0));
    const int64_t half = static_cast<int64_t>(cos.size(1));
    if (max_seq <= 0 || half <= 0 || half * 2 != rot) return false;
    if (cos.stride(1) != 1 || sin.stride(1) != 1 ||
        cos.stride(0) != 2 * half || sin.stride(0) != 2 * half) {
      return false;
    }
    const auto element_size = cos.element_size();
    if (static_cast<const uint8_t*>(sin.data()) !=
        static_cast<const uint8_t*>(cos.data()) + half * element_size) {
      return false;
    }

    const int64_t tokens = static_cast<int64_t>(q.size(0));
    if (p.ndim() == 1) {
      if (p.size(0) != tokens) return false;
    } else if (p.ndim() == 2) {
      if (p.size(0) != 3 || p.size(1) != tokens) return false;
      const bool supported_sections =
          (st == 16 && sh == 24 && sw == 24) ||
          (st == 24 && sh == 20 && sw == 20) ||
          (st == 8 && sh == 12 && sw == 12);
      if (!supported_sections) return false;
    } else {
      return false;
    }
    if (!p.IsContiguous()) return false;

    if (p.ndim() == 1 && tokens <= 64) {
      if (TryFusedRopeCached(q, k, cos, p, head, rot, st, sh, sw, qo, ko)) {
        return true;
      }
    }

    auto t_q = ascend::OwnAclTensor(ascend::BuildAclTensor(q));
    auto t_k = ascend::OwnAclTensor(ascend::BuildAclTensor(k));
    auto t_qo = ascend::OwnAclTensor(ascend::BuildAclTensor(qo));
    auto t_ko = ascend::OwnAclTensor(ascend::BuildAclTensor(ko));
    auto t_p = ascend::OwnAclTensor(ascend::BuildAclTensor(p));

    // The two cache views are adjacent columns of one [cos | sin] buffer.
    Tensor packed_cache{const_cast<void*>(cos.data()),
                        Tensor::Shape{static_cast<size_t>(max_seq),
                                      static_cast<size_t>(2 * half)},
                        cos.dtype(), cos.device(),
                        Tensor::Strides{static_cast<int64_t>(2 * half), 1}};
    auto t_cache = ascend::OwnAclTensor(ascend::BuildAclTensor(packed_cache));

    aclIntArray* mrope_section = nullptr;
    if (p.ndim() == 2) {
      int64_t values[3] = {st, sh, sw};
      mrope_section = aclCreateIntArray(values, 3);
      if (mrope_section == nullptr) return false;
    }

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnRopeWithSinCosCacheGetWorkspaceSize(
        t_p.get(), t_q.get(), t_k.get(), t_cache.get(), mrope_section,
        static_cast<int64_t>(head), /*isNeoxStyle=*/true, t_qo.get(),
        t_ko.get(), &workspace_size, &executor);
    if (ret != ACL_SUCCESS) {
      if (mrope_section != nullptr) aclDestroyIntArray(mrope_section);
      return false;
    }

    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    ret = aclnnRopeWithSinCosCache(arena.buf, workspace_size, executor,
                                   stream);
    if (mrope_section != nullptr) aclDestroyIntArray(mrope_section);
    return ret == ACL_SUCCESS;
  }

  mutable std::vector<std::unique_ptr<FusedRopeCache>> fused_rope_caches_;

 public:
  void operator()(const Tensor q, const Tensor k, const Tensor cos,
                  const Tensor sin, const Tensor p, int head, int rot, int st,
                  int sh, int sw, bool interleaved, Tensor qo,
                  Tensor ko) const override {
    if (TryFusedRope(q, k, cos, sin, p, head, rot, st, sh, sw, interleaved,
                     qo, ko)) {
      return;
    }

    const auto device_index = qo.device().index();
    const TorchStreamGuard<Device::Type::kAscend> stream_guard{
        stream_, device_index};

    auto q_at = ToAtenTensor<Device::Type::kAscend>(
        const_cast<void*>(q.data()), q.shape(), q.strides(), q.dtype(),
        device_index);
    auto k_at = ToAtenTensor<Device::Type::kAscend>(
        const_cast<void*>(k.data()), k.shape(), k.strides(), k.dtype(),
        device_index);
    auto cos_at = ToAtenTensor<Device::Type::kAscend>(
        const_cast<void*>(cos.data()), cos.shape(), cos.strides(), cos.dtype(),
        device_index);
    auto sin_at = ToAtenTensor<Device::Type::kAscend>(
        const_cast<void*>(sin.data()), sin.shape(), sin.strides(), sin.dtype(),
        device_index);
    auto p_at = ToAtenTensor<Device::Type::kAscend>(
        const_cast<void*>(p.data()), p.shape(), p.strides(), p.dtype(),
        device_index);
    auto qo_at = ToAtenTensor<Device::Type::kAscend>(
        qo.data(), qo.shape(), qo.strides(), qo.dtype(), device_index);
    auto ko_at = ToAtenTensor<Device::Type::kAscend>(
        ko.data(), ko.shape(), ko.strides(), ko.dtype(), device_index);

    const int64_t tokens = static_cast<int64_t>(q.size(0));
    if (tokens == 0 || rot <= 0) {
      qo_at.copy_(q_at);
      ko_at.copy_(k_at);
      return;
    }
    const int64_t head_size = static_cast<int64_t>(head);
    const int64_t rotary_dim = static_cast<int64_t>(rot);
    const int64_t half = rotary_dim / 2;
    const int64_t max_pos = static_cast<int64_t>(cos.size(0));

    // axis[i] selects which position row drives rotary frequency i.
    std::vector<int64_t> axis(static_cast<size_t>(half));
    for (int64_t i = 0; i < half; ++i) {
      if (interleaved) {
        const int64_t mod = i % 3;
        const bool h_mask = mod == 1 && i < static_cast<int64_t>(sh) * 3;
        const bool w_mask = mod == 2 && i < static_cast<int64_t>(sw) * 3;
        axis[static_cast<size_t>(i)] = h_mask ? 1 : (w_mask ? 2 : 0);
      } else {
        axis[static_cast<size_t>(i)] =
            i < static_cast<int64_t>(st) ? 0
            : (i < static_cast<int64_t>(st) + sh ? 1 : 2);
      }
    }

    const auto long_cpu_options = at::TensorOptions().dtype(at::kLong);
    auto axis_at =
        at::from_blob(axis.data(), {half}, long_cpu_options).to(p_at.device());

    at::Tensor pos_sel;  // [tokens, half]
    if (p_at.dim() == 2) {
      pos_sel = p_at.index_select(0, axis_at).transpose(0, 1);
    } else {
      pos_sel = p_at.unsqueeze(1).expand({tokens, half});
    }
    auto valid = (pos_sel >= 0) & (pos_sel < max_pos);
    pos_sel = at::where(valid, pos_sel, at::zeros_like(pos_sel))
                  .to(at::kLong)
                  .contiguous();

    // Gather per-element: idx[t,i] = pos[t,i] * half + i into the flattened
    // [max_pos, half] table.
    auto col = at::arange(static_cast<int64_t>(0), half, long_cpu_options)
                   .to(p_at.device());
    auto idx = (pos_sel * half + col.unsqueeze(0)).reshape({tokens * half});

    auto cos_f = cos_at.to(at::kFloat).contiguous().reshape({-1});
    auto sin_f = sin_at.to(at::kFloat).contiguous().reshape({-1});
    auto cos_sel =
        cos_f.index_select(0, idx).reshape({tokens, half}).unsqueeze(1);
    auto sin_sel =
        sin_f.index_select(0, idx).reshape({tokens, half}).unsqueeze(1);

    const auto out_dtype = q_at.scalar_type();
    auto apply = [&](const at::Tensor& src, int64_t heads) {
      auto t = src.contiguous().reshape({tokens, heads, head_size});
      auto x0 = t.narrow(2, 0, half).to(at::kFloat);
      auto x1 = t.narrow(2, half, rotary_dim - half).to(at::kFloat);
      auto o0 = x0 * cos_sel - x1 * sin_sel;
      auto o1 = x1 * cos_sel + x0 * sin_sel;
      auto result = t.clone();
      result.narrow(2, 0, half).copy_(o0.to(out_dtype));
      result.narrow(2, half, rotary_dim - half).copy_(o1.to(out_dtype));
      return result.reshape({tokens, heads * head_size});
    };

    const int64_t q_heads = static_cast<int64_t>(q.size(1)) / head_size;
    const int64_t k_heads = static_cast<int64_t>(k.size(1)) / head_size;
    auto q_rot = apply(q_at, q_heads);
    auto k_rot = apply(k_at, k_heads);
    qo_at.copy_(q_rot);
    ko_at.copy_(k_rot);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_MROPE_KERNEL_H_
