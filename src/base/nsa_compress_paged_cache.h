#ifndef INFINI_OPS_BASE_NSA_COMPRESS_PAGED_CACHE_H_
#define INFINI_OPS_BASE_NSA_COMPRESS_PAGED_CACHE_H_

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Native Sparse Attention: compress each NSA block (nsa_block_size tokens) of a
// paged K/V cache into a per-block mean and write it into the compressed cache.
//
// Layout contract (matches the reference kernel):
//   k_cache/v_cache : [num_blocks, num_kv_heads, page_block_size, head_size]
//   k_cmp/v_cmp     : [num_blocks*subblocks_per_page, num_kv_heads, head_size]
//   block_tables    : [num_seqs, max_blocks_per_seq]   (I32 or I64)
//   kv_lens         : [num_seqs]                       (same dtype)
struct NsaCompressMeta {
  size_t num_seqs{};
  size_t num_kv_heads{};
  size_t head_size{};
  size_t page_block_size{};
  size_t subblocks_per_page{};
  size_t max_blocks_per_seq{};
  ptrdiff_t k_cmp_bs{}, k_cmp_hs{}, v_cmp_bs{}, v_cmp_hs{};
  ptrdiff_t k_batch{}, k_head{}, k_row{};
  ptrdiff_t v_batch{}, v_head{}, v_row{};
  ptrdiff_t bt_batch{}, cl_stride{};
  bool index_i64{};
  DataType dtype{DataType::kFloat16};
};

class NsaCompressPagedCache : public Operator<NsaCompressPagedCache> {
 public:
  NsaCompressPagedCache(const Tensor k_cmp, const Tensor v_cmp,
                        const Tensor k_cache, const Tensor v_cache,
                        const Tensor block_tables, const Tensor kv_lens,
                        int64_t nsa_block_size, bool update_last_only)
      : nsa_block_size_{nsa_block_size},
        update_last_only_{update_last_only},
        meta_{Validate(k_cmp, v_cmp, k_cache, v_cache, block_tables, kv_lens,
                       nsa_block_size)} {}

  virtual void operator()(const Tensor k_cmp, const Tensor v_cmp,
                          const Tensor k_cache, const Tensor v_cache,
                          const Tensor block_tables, const Tensor kv_lens,
                          int64_t nsa_block_size,
                          bool update_last_only) const = 0;

  const NsaCompressMeta& meta() const { return meta_; }
  int64_t nsa_block_size() const { return nsa_block_size_; }
  bool update_last_only() const { return update_last_only_; }

 private:
  int64_t nsa_block_size_;
  bool update_last_only_;
  NsaCompressMeta meta_;

  static NsaCompressMeta Validate(const Tensor& k_cmp, const Tensor& v_cmp,
                                  const Tensor& k_cache, const Tensor& v_cache,
                                  const Tensor& block_tables,
                                  const Tensor& kv_lens, int64_t nsa_block_size) {
    if (nsa_block_size <= 0) {
      throw std::invalid_argument("NsaCompressPagedCache: invalid block size");
    }
    const auto dtype = k_cache.dtype();
    if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
      throw std::invalid_argument("NsaCompressPagedCache: F16/BF16 only");
    }
    for (const auto* t : {&k_cmp, &v_cmp, &v_cache}) {
      if (t->dtype() != dtype) {
        throw std::invalid_argument("NsaCompressPagedCache: dtype mismatch");
      }
    }
    if (k_cache.ndim() != 4 || v_cache.ndim() != 4 || k_cmp.ndim() != 3 ||
        v_cmp.ndim() != 3 || block_tables.ndim() != 2 || kv_lens.ndim() != 1) {
      throw std::invalid_argument("NsaCompressPagedCache: bad rank");
    }
    const auto idx_kind = block_tables.dtype();
    if (idx_kind != DataType::kInt32 && idx_kind != DataType::kInt64) {
      throw std::invalid_argument("NsaCompressPagedCache: index must be I32/I64");
    }
    if (kv_lens.dtype() != idx_kind || kv_lens.size(0) != block_tables.size(0)) {
      throw std::invalid_argument("NsaCompressPagedCache: kv_lens mismatch");
    }
    const size_t page = k_cache.size(2);
    if (page % static_cast<size_t>(nsa_block_size) != 0) {
      throw std::invalid_argument(
          "NsaCompressPagedCache: page size not divisible by nsa block size");
    }
    NsaCompressMeta m;
    m.dtype = dtype;
    m.index_i64 = idx_kind == DataType::kInt64;
    m.num_seqs = block_tables.size(0);
    m.num_kv_heads = k_cache.size(1);
    m.head_size = k_cache.size(3);
    m.page_block_size = page;
    m.subblocks_per_page = page / static_cast<size_t>(nsa_block_size);
    m.max_blocks_per_seq = block_tables.size(1);
    m.k_cmp_bs = k_cmp.stride(0);
    m.k_cmp_hs = k_cmp.stride(1);
    m.v_cmp_bs = v_cmp.stride(0);
    m.v_cmp_hs = v_cmp.stride(1);
    m.k_batch = k_cache.stride(0);
    m.k_head = k_cache.stride(1);
    m.k_row = k_cache.stride(2);
    m.v_batch = v_cache.stride(0);
    m.v_head = v_cache.stride(1);
    m.v_row = v_cache.stride(2);
    m.bt_batch = block_tables.stride(0);
    m.cl_stride = kv_lens.stride(0);
    return m;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_NSA_COMPRESS_PAGED_CACHE_H_
