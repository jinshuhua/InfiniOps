#ifndef INFINI_OPS_ASCEND_NSA_SELECTED_ATTENTION_KERNEL_H_
#define INFINI_OPS_ASCEND_NSA_SELECTED_ATTENTION_KERNEL_H_

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_nsa_selected_attention.h"
#include "base/nsa_selected_attention.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<NsaSelectedAttention, Device::Type::kAscend>
    : public NsaSelectedAttention {
 public:
  Operator(const Tensor out, const Tensor q, const Tensor k, const Tensor v,
           const Tensor topk, const Tensor atten_mask, const Tensor smax,
           const Tensor ssum, const double scale, const int64_t sparse_mode,
           const int64_t block_size, const int64_t select_blocks)
      : NsaSelectedAttention(out, q, k, v, topk, atten_mask, smax, ssum, scale,
                             sparse_mode, block_size, select_blocks),
        q_acl_(q),
        k_acl_(k),
        v_acl_(v),
        topk_acl_(topk),
        mask_acl_(atten_mask),
        smax_acl_(smax),
        ssum_acl_(ssum),
        out_acl_(out) {}

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;

    // Match the other Ascend kernels: the cached descriptors may still be
    // referenced by an aclnn executor, so do not destroy them at shutdown.
    q_acl_.release();
    k_acl_.release();
    v_acl_.release();
    topk_acl_.release();
    mask_acl_.release();
    smax_acl_.release();
    ssum_acl_.release();
    out_acl_.release();
  }

  void operator()(const Tensor out, const Tensor q, const Tensor k,
                  const Tensor v, const Tensor topk, const Tensor atten_mask,
                  const Tensor smax, const Tensor ssum, const double scale,
                  const int64_t sparse_mode, const int64_t block_size,
                  const int64_t select_blocks) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    auto *q_t = q_acl_.get(const_cast<void *>(q.data()));
    auto *k_t = k_acl_.get(const_cast<void *>(k.data()));
    auto *v_t = v_acl_.get(const_cast<void *>(v.data()));
    auto *topk_t = topk_acl_.get(const_cast<void *>(topk.data()));
    auto *mask_t = mask_acl_.get(const_cast<void *>(atten_mask.data()));
    auto *smax_t = smax_acl_.get(const_cast<void *>(smax.data()));
    auto *ssum_t = ssum_acl_.get(const_cast<void *>(ssum.data()));
    auto *out_t = out_acl_.get(const_cast<void *>(out.data()));

    std::vector<int64_t> q_len{static_cast<int64_t>(q.size(0))};
    std::vector<int64_t> kv_len{static_cast<int64_t>(q.size(0))};
    aclIntArray *actual_q = aclCreateIntArray(q_len.data(), 1);
    aclIntArray *actual_kv = aclCreateIntArray(kv_len.data(), 1);
    if (actual_q == nullptr || actual_kv == nullptr) {
      if (actual_q != nullptr) aclDestroyIntArray(actual_q);
      if (actual_kv != nullptr) aclDestroyIntArray(actual_kv);
      throw std::runtime_error(
          "NsaSelectedAttention: failed to create ACL length arrays");
    }

    char layout[4] = {'T', 'N', 'D', 0};
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    auto status = aclnnNsaSelectedAttentionGetWorkspaceSize(
        q_t, k_t, v_t, topk_t, mask_t, actual_q, actual_kv, scale,
        static_cast<int64_t>(q.size(1)), layout, sparse_mode, block_size,
        select_blocks, smax_t, ssum_t, out_t, &workspace_size, &executor);
    if (status != ACL_SUCCESS) {
      aclDestroyIntArray(actual_q);
      aclDestroyIntArray(actual_kv);
      ascend::CheckAcl(status, "aclnnNsaSelectedAttentionGetWorkspaceSize");
    }

    auto &arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size, "nsa_selected_attention_workspace");
    status = aclnnNsaSelectedAttention(
        workspace_size > 0 ? arena.buf : nullptr, workspace_size, executor,
        stream);
    // CANN 9.2.1 consumes the actual-length arrays when the second-stage API
    // launches the kernel.  Keep them alive until after that call.
    aclDestroyIntArray(actual_q);
    aclDestroyIntArray(actual_kv);
    ascend::CheckAcl(status, "aclnnNsaSelectedAttention");
  }

 private:
  mutable ascend::AclTensorCache q_acl_;
  mutable ascend::AclTensorCache k_acl_;
  mutable ascend::AclTensorCache v_acl_;
  mutable ascend::AclTensorCache topk_acl_;
  mutable ascend::AclTensorCache mask_acl_;
  mutable ascend::AclTensorCache smax_acl_;
  mutable ascend::AclTensorCache ssum_acl_;
  mutable ascend::AclTensorCache out_acl_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_NSA_SELECTED_ATTENTION_KERNEL_H_
