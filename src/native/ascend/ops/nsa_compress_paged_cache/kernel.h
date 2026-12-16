#ifndef INFINI_OPS_ASCEND_NSA_COMPRESS_PAGED_CACHE_KERNEL_H_
#define INFINI_OPS_ASCEND_NSA_COMPRESS_PAGED_CACHE_KERNEL_H_

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "acl/acl.h"
#include "aclrtlaunch_nsa_compress_paged_cache_kernel_bf16.h"
#include "aclrtlaunch_nsa_compress_paged_cache_kernel_f16.h"
#include "base/nsa_compress_paged_cache.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<NsaCompressPagedCache, Device::Type::kAscend>
    : public NsaCompressPagedCache {
 public:
  using NsaCompressPagedCache::NsaCompressPagedCache;

  using NsaCompressPagedCache::operator();

  bool capture_safe() const override { return false; }

  void operator()(const Tensor k_cmp, const Tensor v_cmp, const Tensor k_cache,
                  const Tensor v_cache, const Tensor block_tables,
                  const Tensor kv_lens, int64_t nsa_block_size,
                  bool update_last_only) const override {
    const auto& m = meta();
    auto stream = static_cast<aclrtStream>(stream_);
    const bool i64 = m.index_i64;
    const int block = static_cast<int>(nsa_block_size);
    const int last = update_last_only ? 1 : 0;
    // Parallelize compression across sequences (one block per seq by default).
    uint32_t comp_blocks = static_cast<uint32_t>(m.num_seqs ? m.num_seqs : 1);
    if (const char *configured = std::getenv("NSA_COMPRESS_BLOCKS")) {
      const int value = std::atoi(configured);
      if (value > 0) {
        comp_blocks = static_cast<uint32_t>(value);
      }
    }

#define LAUNCH_NSA_COMPRESS(BF)                                              \
  ascend::CheckAcl(                                                          \
      BF(comp_blocks, stream, const_cast<void*>(k_cmp.data()), const_cast<void*>(v_cmp.data()),                 \
         const_cast<void*>(k_cache.data()),                                  \
         const_cast<void*>(v_cache.data()),                                  \
         const_cast<void*>(block_tables.data()),                             \
         const_cast<void*>(kv_lens.data()), i64, block, last, m.num_seqs,    \
         m.num_kv_heads, m.head_size, m.page_block_size, m.subblocks_per_page, \
         m.max_blocks_per_seq, m.k_cmp_bs, m.k_cmp_hs, m.v_cmp_bs,           \
         m.v_cmp_hs, m.k_batch, m.k_head, m.k_row, m.v_batch, m.v_head,      \
         m.v_row, m.bt_batch, m.cl_stride),                                  \
      "nsa_compress_paged_cache")

    if (m.dtype == DataType::kBFloat16) {
      LAUNCH_NSA_COMPRESS(aclrtlaunch_nsa_compress_paged_cache_kernel_bf16);
    } else if (m.dtype == DataType::kFloat16) {
      LAUNCH_NSA_COMPRESS(aclrtlaunch_nsa_compress_paged_cache_kernel_f16);
    } else {
      throw std::invalid_argument(
          "NsaCompressPagedCache: unsupported dtype on Ascend");
    }
#undef LAUNCH_NSA_COMPRESS
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_NSA_COMPRESS_PAGED_CACHE_KERNEL_H_
