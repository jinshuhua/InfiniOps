#ifndef INFINI_OPS_ASCEND_NSA_PAGED_ATTENTION_KERNEL_H_
#define INFINI_OPS_ASCEND_NSA_PAGED_ATTENTION_KERNEL_H_

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "acl/acl.h"
#include "aclrtlaunch_nsa_paged_attention_kernel_bf16.h"
#include "aclrtlaunch_nsa_paged_attention_kernel_f16.h"
#include "base/nsa_paged_attention.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<NsaPagedAttention, Device::Type::kAscend>
    : public NsaPagedAttention {
 public:
  using NsaPagedAttention::NsaPagedAttention;

  using NsaPagedAttention::operator();

  bool capture_safe() const override { return false; }

  void operator()(const Tensor out, const Tensor q, const Tensor k_cmp,
                  const Tensor v_cmp, const Tensor k_cache,
                  const Tensor v_cache, const Tensor block_tables,
                  const Tensor kv_lens, const Tensor gates,
                  const double scale, const int64_t nsa_block_size,
                  const int64_t window_size,
                  const int64_t select_blocks) const override {
    const auto& m = meta();
    auto stream = static_cast<aclrtStream>(stream_);
    const int nsab = static_cast<int>(nsa_block_size);
    const int win = static_cast<int>(window_size);
    const int sel = static_cast<int>(select_blocks);
    const float sc = static_cast<float>(scale);
    // Parallelize decode over (sequence, head) jobs (default one block per job).
    // NSA_ATTN_BLOCKS=1 restores the original single-core full loop.
    const uint64_t attn_jobs =
        static_cast<uint64_t>(m.num_seqs) * static_cast<uint64_t>(m.num_heads);
    uint32_t nsa_blocks =
        static_cast<uint32_t>(attn_jobs ? attn_jobs : 1);
    if (const char *configured = std::getenv("NSA_ATTN_BLOCKS")) {
      const int value = std::atoi(configured);
      if (value > 0) {
        nsa_blocks = static_cast<uint32_t>(value);
      }
    }

#define LAUNCH_NSA_ATTN(BF)                                                   \
  ascend::CheckAcl(                                                           \
      BF(nsa_blocks, stream, const_cast<void*>(out.data()),                   \
         const_cast<void*>(q.data()), const_cast<void*>(k_cmp.data()),        \
         const_cast<void*>(v_cmp.data()), const_cast<void*>(k_cache.data()),  \
         const_cast<void*>(v_cache.data()),                                   \
         const_cast<void*>(block_tables.data()),                              \
         const_cast<void*>(kv_lens.data()), const_cast<void*>(gates.data()),  \
         m.index_i64, m.gates_f32, sc, nsab, win, sel, m.num_seqs,            \
         m.num_heads, m.num_kv_heads, m.head_size, m.page_block_size,         \
         m.subblocks_per_page, m.max_blocks_per_seq, m.q_stride,              \
         m.q_head_stride, m.k_cmp_bs, m.k_cmp_hs, m.v_cmp_bs, m.v_cmp_hs,     \
         m.k_batch, m.k_head, m.k_row, m.v_batch, m.v_head, m.v_row,          \
         m.o_stride, m.o_head_stride, m.bt_batch, m.cl_stride, m.g_seq,       \
         m.g_branch, m.g_head),                                               \
      "nsa_paged_attention")

    if (m.dtype == DataType::kBFloat16) {
      LAUNCH_NSA_ATTN(aclrtlaunch_nsa_paged_attention_kernel_bf16);
    } else if (m.dtype == DataType::kFloat16) {
      LAUNCH_NSA_ATTN(aclrtlaunch_nsa_paged_attention_kernel_f16);
    } else {
      throw std::invalid_argument(
          "NsaPagedAttention: unsupported dtype on Ascend");
    }
#undef LAUNCH_NSA_ATTN
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_NSA_PAGED_ATTENTION_KERNEL_H_
