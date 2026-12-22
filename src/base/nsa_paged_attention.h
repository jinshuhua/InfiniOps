#ifndef INFINI_OPS_BASE_NSA_PAGED_ATTENTION_H_
#define INFINI_OPS_BASE_NSA_PAGED_ATTENTION_H_

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Native Sparse Attention decode attention over a paged K/V cache with three
// gated branches: compressed blocks, top-k selected raw blocks, sliding window.
//
// Layout contract (decode, one token per sequence, head_size must be 128):
//   q/out        : [num_seqs, num_heads, 128]
//   k_cmp/v_cmp  : [cmp_blocks, num_kv_heads, 128]
//   k_cache/v_cache : [num_blocks, num_kv_heads, page_block_size, 128]
//   block_tables : [num_seqs, max_blocks_per_seq]  (I32/I64)
//   kv_lens      : [num_seqs]                      (same dtype)
//   gates        : [num_seqs, 3, num_heads]        (F32 or data dtype)
struct NsaPagedAttentionMeta {
  size_t num_seqs{};
  size_t num_heads{};
  size_t num_kv_heads{};
  size_t head_size{};
  size_t page_block_size{};
  size_t subblocks_per_page{};
  size_t max_blocks_per_seq{};
  ptrdiff_t q_stride{}, q_head_stride{};
  ptrdiff_t k_cmp_bs{}, k_cmp_hs{}, v_cmp_bs{}, v_cmp_hs{};
  ptrdiff_t k_batch{}, k_head{}, k_row{};
  ptrdiff_t v_batch{}, v_head{}, v_row{};
  ptrdiff_t o_stride{}, o_head_stride{};
  ptrdiff_t bt_batch{}, cl_stride{};
  ptrdiff_t g_seq{}, g_branch{}, g_head{};
  bool index_i64{};
  bool gates_f32{};
  DataType dtype{DataType::kFloat16};
  DataType gates_dtype{DataType::kFloat32};
};

class NsaPagedAttention : public Operator<NsaPagedAttention> {
 public:
  NsaPagedAttention(const Tensor out, const Tensor q, const Tensor k_cmp,
                    const Tensor v_cmp, const Tensor k_cache,
                    const Tensor v_cache, const Tensor block_tables,
                    const Tensor kv_lens, const Tensor gates, const double scale,
                    int64_t nsa_block_size, int64_t window_size,
                    int64_t select_blocks)
      : scale_{static_cast<float>(scale)},
        nsa_block_size_{nsa_block_size},
        window_size_{window_size},
        select_blocks_{select_blocks},
        meta_{Validate(out, q, k_cmp, v_cmp, k_cache, v_cache, block_tables,
                       kv_lens, gates, nsa_block_size)} {}

  virtual void operator()(const Tensor out, const Tensor q, const Tensor k_cmp,
                          const Tensor v_cmp, const Tensor k_cache,
                          const Tensor v_cache, const Tensor block_tables,
                          const Tensor kv_lens, const Tensor gates,
                          const double scale, const int64_t nsa_block_size,
                          const int64_t window_size,
                          const int64_t select_blocks) const = 0;

  const NsaPagedAttentionMeta& meta() const { return meta_; }
  float scale() const { return scale_; }
  int64_t nsa_block_size() const { return nsa_block_size_; }
  int64_t window_size() const { return window_size_; }
  int64_t select_blocks() const { return select_blocks_; }

 private:
  float scale_;
  int64_t nsa_block_size_;
  int64_t window_size_;
  int64_t select_blocks_;
  NsaPagedAttentionMeta meta_;

  static NsaPagedAttentionMeta Validate(const Tensor& out, const Tensor& q,
                                        const Tensor& k_cmp, const Tensor& v_cmp,
                                        const Tensor& k_cache,
                                        const Tensor& v_cache,
                                        const Tensor& block_tables,
                                        const Tensor& kv_lens,
                                        const Tensor& gates,
                                        int64_t nsa_block_size) {
    if (nsa_block_size <= 0) {
      throw std::invalid_argument("NsaPagedAttention: invalid block size");
    }
    const auto dtype = q.dtype();
    if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
      throw std::invalid_argument("NsaPagedAttention: F16/BF16 only");
    }
    for (const auto* t : {&out, &k_cmp, &v_cmp, &k_cache, &v_cache}) {
      if (t->dtype() != dtype) {
        throw std::invalid_argument("NsaPagedAttention: data dtype mismatch");
      }
    }
    if (q.ndim() != 3 || out.ndim() != 3 || k_cache.ndim() != 4 ||
        v_cache.ndim() != 4 || k_cmp.ndim() != 3 || v_cmp.ndim() != 3 ||
        block_tables.ndim() != 2 || kv_lens.ndim() != 1 || gates.ndim() != 3) {
      throw std::invalid_argument("NsaPagedAttention: bad rank");
    }
    if (q.shape() != out.shape()) {
      throw std::invalid_argument("NsaPagedAttention: q/out shape mismatch");
    }
    if (q.size(2) != 128 || k_cache.size(3) != 128) {
      throw std::invalid_argument(
          "NsaPagedAttention: this kernel requires head_size == 128");
    }
    const auto idx_kind = block_tables.dtype();
    if (idx_kind != DataType::kInt32 && idx_kind != DataType::kInt64) {
      throw std::invalid_argument("NsaPagedAttention: index must be I32/I64");
    }
    if (kv_lens.dtype() != idx_kind) {
      throw std::invalid_argument("NsaPagedAttention: kv_lens dtype mismatch");
    }
    if (gates.dtype() != DataType::kFloat32 &&
        gates.dtype() != DataType::kFloat16 &&
        gates.dtype() != DataType::kBFloat16) {
      throw std::invalid_argument("NsaPagedAttention: bad gates dtype");
    }
    const size_t page = k_cache.size(2);
    if (page % static_cast<size_t>(nsa_block_size) != 0) {
      throw std::invalid_argument(
          "NsaPagedAttention: page not divisible by nsa block size");
    }
    NsaPagedAttentionMeta m;
    m.dtype = dtype;
    m.gates_dtype = gates.dtype();
    m.gates_f32 = gates.dtype() == DataType::kFloat32;
    m.index_i64 = idx_kind == DataType::kInt64;
    m.num_seqs = q.size(0);
    m.num_heads = q.size(1);
    m.num_kv_heads = k_cache.size(1);
    m.head_size = q.size(2);
    m.page_block_size = page;
    m.subblocks_per_page = page / static_cast<size_t>(nsa_block_size);
    m.max_blocks_per_seq = block_tables.size(1);
    m.q_stride = q.stride(0);
    m.q_head_stride = q.stride(1);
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
    m.o_stride = out.stride(0);
    m.o_head_stride = out.stride(1);
    m.bt_batch = block_tables.stride(0);
    m.cl_stride = kv_lens.stride(0);
    m.g_seq = gates.stride(0);
    m.g_branch = gates.stride(1);
    m.g_head = gates.stride(2);
    return m;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_NSA_PAGED_ATTENTION_H_
