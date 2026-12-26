#ifndef INFINI_OPS_BASE_NSA_SELECTED_ATTENTION_H_
#define INFINI_OPS_BASE_NSA_SELECTED_ATTENTION_H_

#include <cstdint>
#include <stdexcept>
#include <optional>

#include "operator.h"

namespace infini::ops {

// NSA selection-branch attention for one prefill sequence:
//
//   q            : [T, H_pad, D_qk]   (official global-64 layout)
//   k            : [T, H_kv,  D_qk]
//   v            : [T, H_kv,  D_v]
//   topk         : [T, H_kv,  K]       I32 selected block indices
//   atten_mask   : [M, N]               U8; enables token-level causal path
//   smax/ssum    : [T, H_pad, 8]       F32 ACLNN scratch/output
//   out          : [T, H_pad, D_v]
//
// The selection kernel consumes the already-computed top-k block indices and
// performs the sparse attention over the selected blocks.  Compression,
// block-topk construction, window attention and gating remain model-level
// composition around this operator.

class NsaSelectedAttention : public Operator<NsaSelectedAttention> {
 public:
  NsaSelectedAttention(const Tensor out, const Tensor q, const Tensor k,
                       const Tensor v, const Tensor topk,
                       const Tensor atten_mask, const Tensor smax,
                       const Tensor ssum, const double scale,
                       const int64_t sparse_mode, const int64_t block_size,
                       const int64_t select_blocks)
      : scale_(static_cast<float>(scale)),
        sparse_mode_(sparse_mode),
        block_size_(block_size),
        select_blocks_(select_blocks) {
    Validate(out, q, k, v, topk, atten_mask, smax, ssum, sparse_mode, block_size,
             select_blocks);
  }

  virtual void operator()(const Tensor out, const Tensor q, const Tensor k,
                          const Tensor v, const Tensor topk,
                          const Tensor atten_mask, const Tensor smax,
                          const Tensor ssum, const double scale,
                          const int64_t sparse_mode, const int64_t block_size,
                          const int64_t select_blocks) const = 0;

  float scale() const { return scale_; }
  int64_t sparse_mode() const { return sparse_mode_; }
  int64_t block_size() const { return block_size_; }
  int64_t select_blocks() const { return select_blocks_; }

 private:
  static void Validate(const Tensor out, const Tensor q, const Tensor k,
                       const Tensor v, const Tensor topk,
                       const Tensor atten_mask, const Tensor smax,
                       const Tensor ssum, int64_t sparse_mode,
                       int64_t block_size, int64_t select_blocks) {
    if (block_size <= 0 || select_blocks <= 0) {
      throw std::invalid_argument(
          "NsaSelectedAttention: block_size and select_blocks must be positive");
    }
    if (sparse_mode < 0 || sparse_mode > 2) {
      throw std::invalid_argument(
          "NsaSelectedAttention: sparse_mode must be 0, 1 or 2");
    }
    const auto dtype = q.dtype();
    if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
      throw std::invalid_argument(
          "NsaSelectedAttention: Q/K/V must be FP16 or BF16");
    }
    if (k.dtype() != dtype || v.dtype() != dtype || out.dtype() != dtype) {
      throw std::invalid_argument(
          "NsaSelectedAttention: Q/K/V/out dtype mismatch");
    }
    if (topk.dtype() != DataType::kInt32) {
      throw std::invalid_argument("NsaSelectedAttention: topk must be I32");
    }
    if (atten_mask.dtype() != DataType::kUInt8) {
      throw std::invalid_argument(
          "NsaSelectedAttention: atten_mask must be U8");
    }
    if (smax.dtype() != DataType::kFloat32 ||
        ssum.dtype() != DataType::kFloat32) {
      throw std::invalid_argument(
          "NsaSelectedAttention: smax/ssum must be F32");
    }
    if (q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3 ||
        out.ndim() != 3 || topk.ndim() != 3 || smax.ndim() != 3 ||
        ssum.ndim() != 3 || atten_mask.ndim() != 2) {
      throw std::invalid_argument("NsaSelectedAttention: bad tensor rank");
    }
    const auto T = q.size(0);
    if (T == 0 || k.size(0) < T || v.size(0) < T || out.size(0) != T ||
        topk.size(0) != T || smax.size(0) != T || ssum.size(0) != T) {
      throw std::invalid_argument(
          "NsaSelectedAttention: sequence dimensions must be compatible");
    }
    if (q.size(2) != k.size(2) || v.size(2) != out.size(2)) {
      throw std::invalid_argument(
          "NsaSelectedAttention: head-dimension mismatch");
    }
    if (q.size(1) != smax.size(1) || q.size(1) != ssum.size(1) ||
        q.size(1) != out.size(1) || smax.size(2) != 8 || ssum.size(2) != 8) {
      throw std::invalid_argument(
          "NsaSelectedAttention: padded-head/scratch shape mismatch");
    }
    if (k.size(1) != v.size(1) || k.size(1) != topk.size(1)) {
      throw std::invalid_argument(
          "NsaSelectedAttention: KV-head dimensions must match");
    }
    if (topk.size(2) != static_cast<size_t>(select_blocks)) {
      throw std::invalid_argument(
          "NsaSelectedAttention: topk last dimension differs from select_blocks");
    }
  }

  float scale_{};
  int64_t sparse_mode_{};
  int64_t block_size_{};
  int64_t select_blocks_{};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_NSA_SELECTED_ATTENTION_H_
