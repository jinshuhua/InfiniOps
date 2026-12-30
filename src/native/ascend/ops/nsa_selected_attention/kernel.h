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
  using NsaSelectedAttention::NsaSelectedAttention;

  void operator()(const Tensor out, const Tensor q, const Tensor k,
                  const Tensor v, const Tensor topk, const Tensor atten_mask,
                  const Tensor smax, const Tensor ssum, const double scale,
                  const int64_t sparse_mode, const int64_t block_size,
                  const int64_t select_blocks) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::AclTensorCache q_acl(q);
    ascend::AclTensorCache k_acl(k);
    ascend::AclTensorCache v_acl(v);
    ascend::AclTensorCache topk_acl(topk);
    ascend::AclTensorCache mask_acl(atten_mask);
    ascend::AclTensorCache smax_acl(smax);
    ascend::AclTensorCache ssum_acl(ssum);
    ascend::AclTensorCache out_acl(out);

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
        q_acl.get(const_cast<void *>(q.data())),
        k_acl.get(const_cast<void *>(k.data())),
        v_acl.get(const_cast<void *>(v.data())),
        topk_acl.get(const_cast<void *>(topk.data())),
        mask_acl.get(const_cast<void *>(atten_mask.data())),
        actual_q, actual_kv, scale, static_cast<int64_t>(q.size(1)), layout,
        sparse_mode, block_size, select_blocks,
        smax_acl.get(const_cast<void *>(smax.data())),
        ssum_acl.get(const_cast<void *>(ssum.data())),
        out_acl.get(const_cast<void *>(out.data())), &workspace_size, &executor);
    aclDestroyIntArray(actual_q);
    aclDestroyIntArray(actual_kv);
    ascend::CheckAcl(status, "aclnnNsaSelectedAttentionGetWorkspaceSize");

    auto &arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    status = aclnnNsaSelectedAttention(
        workspace_size > 0 ? arena.buf : nullptr, workspace_size, executor,
        stream);
    ascend::CheckAcl(status, "aclnnNsaSelectedAttention");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_NSA_SELECTED_ATTENTION_KERNEL_H_
