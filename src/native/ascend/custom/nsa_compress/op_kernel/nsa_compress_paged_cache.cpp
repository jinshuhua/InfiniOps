// NSA compressed-cache kernel (ported from the validated qiyuan InfiniCore
// implementation). Computes per-NSABlock mean of K/V inside the paged cache and
// writes it to the compressed cache. Single-block scalar implementation.
#include "kernel_operator.h"
#include <type_traits>

using namespace AscendC;

namespace {

template <typename T>
__aicore__ inline float dataToFloat(T value) {
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        uint32_t bits = static_cast<uint32_t>(*reinterpret_cast<uint16_t *>(&value)) << 16;
        return *reinterpret_cast<float *>(&bits);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T floatToData(float value) {
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        uint32_t bits = *reinterpret_cast<uint32_t *>(&value);
        uint16_t b16 = static_cast<uint16_t>(bits >> 16);
        return *reinterpret_cast<bfloat16_t *>(&b16);
    } else {
        return static_cast<T>(value);
    }
}

template <typename Tidx>
__aicore__ inline int64_t readIndex(GM_ADDR ptr, ptrdiff_t offset) {
    GlobalTensor<Tidx> tensor;
    tensor.SetGlobalBuffer((__gm__ Tidx *)(ptr));
    return static_cast<int64_t>(tensor.GetValue(offset));
}

__aicore__ inline int64_t readIndexAuto(GM_ADDR ptr, bool is_i64, ptrdiff_t offset) {
    if (is_i64) {
        return readIndex<int64_t>(ptr, offset);
    }
    return readIndex<int32_t>(ptr, offset);
}

template <typename T>
class NsaCompressKernel {
public:
    __aicore__ inline NsaCompressKernel() {}

    __aicore__ inline void init(
        GM_ADDR k_cmp, GM_ADDR v_cmp, GM_ADDR k_cache, GM_ADDR v_cache,
        GM_ADDR block_tables, GM_ADDR cache_lens, bool index_i64,
        int nsa_block_size, int update_last_only,
        size_t num_seqs, size_t num_kv_heads, size_t head_size,
        size_t page_block_size, size_t subblocks_per_page, size_t max_num_blocks_per_seq,
        ptrdiff_t k_cmp_bs, ptrdiff_t k_cmp_hs, ptrdiff_t v_cmp_bs, ptrdiff_t v_cmp_hs,
        ptrdiff_t k_batch, ptrdiff_t k_head, ptrdiff_t k_row,
        ptrdiff_t v_batch, ptrdiff_t v_head, ptrdiff_t v_row,
        ptrdiff_t bt_batch, ptrdiff_t cl_stride) {
        _k_cmp.SetGlobalBuffer((__gm__ T *)(k_cmp));
        _v_cmp.SetGlobalBuffer((__gm__ T *)(v_cmp));
        _k_cache.SetGlobalBuffer((__gm__ T *)(k_cache));
        _v_cache.SetGlobalBuffer((__gm__ T *)(v_cache));
        _block_tables = block_tables;
        _cache_lens = cache_lens;
        _index_i64 = index_i64;
        _nsa_block_size = nsa_block_size;
        _update_last_only = update_last_only;
        _num_seqs = num_seqs;
        _num_kv_heads = num_kv_heads;
        _head_size = head_size;
        _page_block_size = page_block_size;
        _subblocks_per_page = subblocks_per_page;
        _max_num_blocks_per_seq = max_num_blocks_per_seq;
        _k_cmp_bs = k_cmp_bs;
        _k_cmp_hs = k_cmp_hs;
        _v_cmp_bs = v_cmp_bs;
        _v_cmp_hs = v_cmp_hs;
        _k_batch = k_batch;
        _k_head = k_head;
        _k_row = k_row;
        _v_batch = v_batch;
        _v_head = v_head;
        _v_row = v_row;
        _bt_batch = bt_batch;
        _cl_stride = cl_stride;
        _pipe.InitBuffer(_rawBuf, 128 * 128 * sizeof(T));
        _pipe.InitBuffer(_f32Buf, 128 * 128 * sizeof(float));
        _pipe.InitBuffer(_sumBuf, 128 * sizeof(float));
        _pipe.InitBuffer(_outBuf, 128 * sizeof(T));
    }

    __aicore__ inline void process() {
        const int64_t nsa = _nsa_block_size;
        // One AI core per (strided) sequence; sequences are independent, so
        // this is race-free. A single launched block reduces to the full loop.
        const size_t bid = static_cast<size_t>(GetBlockIdx());
        const size_t nblk = static_cast<size_t>(GetBlockNum());
        for (size_t seq = bid; seq < _num_seqs; seq += nblk) {
            const int64_t seq_len = readIndexAuto(_cache_lens, _index_i64,
                                                  static_cast<ptrdiff_t>(seq) * _cl_stride);
            if (seq_len <= 0) {
                continue;
            }
            int64_t block_begin = 0;
            int64_t block_end = (seq_len + nsa - 1) / nsa;
            if (_update_last_only) {
                block_begin = (seq_len - 1) / nsa;
                block_end = block_begin + 1;
            }
            for (int64_t nsa_block = block_begin; nsa_block < block_end; ++nsa_block) {
                const int64_t tok_begin = nsa_block * nsa;
                if (tok_begin >= seq_len) {
                    continue;
                }
                const int64_t tok_end = (tok_begin + nsa < seq_len) ? (tok_begin + nsa) : seq_len;
                const size_t logical_page = static_cast<size_t>(tok_begin / static_cast<int64_t>(_page_block_size));
                if (logical_page >= _max_num_blocks_per_seq) {
                    continue;
                }
                const size_t subblock = static_cast<size_t>(
                    (tok_begin % static_cast<int64_t>(_page_block_size)) / nsa);
                const int64_t physical = readIndexAuto(
                    _block_tables, _index_i64,
                    static_cast<ptrdiff_t>(seq) * _bt_batch + static_cast<ptrdiff_t>(logical_page));
                if (physical < 0) {
                    continue;
                }
                const size_t cmp_block = static_cast<size_t>(physical) * _subblocks_per_page + subblock;
                const float inv = 1.0f / static_cast<float>(tok_end - tok_begin);
                const int32_t dimLen = static_cast<int32_t>(_head_size);
                const int32_t cnt = static_cast<int32_t>(tok_end - tok_begin);
                const int32_t total = cnt * dimLen;
                LocalTensor<T> rawL = _rawBuf.Get<T>();
                LocalTensor<float> f32L = _f32Buf.Get<float>();
                LocalTensor<float> sumL = _sumBuf.Get<float>();
                LocalTensor<T> outL = _outBuf.Get<T>();
                const size_t row0 = static_cast<size_t>(tok_begin % static_cast<int64_t>(_page_block_size));
                DataCopyExtParams cpin{static_cast<uint16_t>(cnt),
                                       static_cast<uint32_t>(dimLen * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> cpad{false, 0, 0, static_cast<T>(0)};
                DataCopyExtParams cpout{1, static_cast<uint32_t>(dimLen * sizeof(T)), 0, 0, 0};
                for (size_t kv = 0; kv < _num_kv_heads; ++kv) {
                    // ---- K ----
                    const ptrdiff_t kbase = static_cast<ptrdiff_t>(physical) * _k_batch
                                          + static_cast<ptrdiff_t>(kv) * _k_head
                                          + static_cast<ptrdiff_t>(row0) * _k_row;
                    DataCopyPad(rawL, _k_cache[kbase], cpin, cpad);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f32L, rawL, RoundMode::CAST_NONE, total);
                    PipeBarrier<PIPE_ALL>();
                    Muls(sumL, f32L, 1.0f, dimLen);
                    for (int32_t t = 1; t < cnt; ++t) {
                        Add(sumL, sumL, f32L[t * dimLen], dimLen);
                    }
                    Muls(sumL, sumL, inv, dimLen);
                    PipeBarrier<PIPE_ALL>();
                    Cast(outL, sumL, RoundMode::CAST_RINT, dimLen);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyPad(_k_cmp[cmp_block * _k_cmp_bs
                                      + static_cast<ptrdiff_t>(kv) * _k_cmp_hs], outL, cpout);
                    PipeBarrier<PIPE_ALL>();
                    // ---- V ----
                    const ptrdiff_t vbase = static_cast<ptrdiff_t>(physical) * _v_batch
                                          + static_cast<ptrdiff_t>(kv) * _v_head
                                          + static_cast<ptrdiff_t>(row0) * _v_row;
                    DataCopyPad(rawL, _v_cache[vbase], cpin, cpad);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f32L, rawL, RoundMode::CAST_NONE, total);
                    PipeBarrier<PIPE_ALL>();
                    Muls(sumL, f32L, 1.0f, dimLen);
                    for (int32_t t = 1; t < cnt; ++t) {
                        Add(sumL, sumL, f32L[t * dimLen], dimLen);
                    }
                    Muls(sumL, sumL, inv, dimLen);
                    PipeBarrier<PIPE_ALL>();
                    Cast(outL, sumL, RoundMode::CAST_RINT, dimLen);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyPad(_v_cmp[cmp_block * _v_cmp_bs
                                      + static_cast<ptrdiff_t>(kv) * _v_cmp_hs], outL, cpout);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    GlobalTensor<T> _k_cmp, _v_cmp, _k_cache, _v_cache;
    GM_ADDR _block_tables = nullptr;
    GM_ADDR _cache_lens = nullptr;
    bool _index_i64 = false;
    int _nsa_block_size = 64;
    int _update_last_only = 0;
    size_t _num_seqs = 0, _num_kv_heads = 0, _head_size = 0;
    size_t _page_block_size = 0, _subblocks_per_page = 0, _max_num_blocks_per_seq = 0;
    ptrdiff_t _k_cmp_bs = 0, _k_cmp_hs = 0, _v_cmp_bs = 0, _v_cmp_hs = 0;
    ptrdiff_t _k_batch = 0, _k_head = 0, _k_row = 0;
    ptrdiff_t _v_batch = 0, _v_head = 0, _v_row = 0;
    ptrdiff_t _bt_batch = 0, _cl_stride = 0;
    TPipe _pipe;
    TBuf<TPosition::VECCALC> _rawBuf, _f32Buf, _sumBuf, _outBuf;
};

#define DEFINE_NSA_COMPRESS_KERNEL(NAME, TYPE)                                                            \
    extern "C" __global__ __aicore__ void NAME(                                                           \
        GM_ADDR k_cmp, GM_ADDR v_cmp, GM_ADDR k_cache, GM_ADDR v_cache,                                  \
        GM_ADDR block_tables, GM_ADDR cache_lens, bool index_i64,                                        \
        int nsa_block_size, int update_last_only,                                                        \
        size_t num_seqs, size_t num_kv_heads, size_t head_size,                                          \
        size_t page_block_size, size_t subblocks_per_page, size_t max_num_blocks_per_seq,                \
        ptrdiff_t k_cmp_bs, ptrdiff_t k_cmp_hs, ptrdiff_t v_cmp_bs, ptrdiff_t v_cmp_hs,                  \
        ptrdiff_t k_batch, ptrdiff_t k_head, ptrdiff_t k_row,                                            \
        ptrdiff_t v_batch, ptrdiff_t v_head, ptrdiff_t v_row,                                            \
        ptrdiff_t bt_batch, ptrdiff_t cl_stride) {                                                       \
        NsaCompressKernel<TYPE> op;                                                                      \
        op.init(k_cmp, v_cmp, k_cache, v_cache, block_tables, cache_lens, index_i64,                     \
                nsa_block_size, update_last_only, num_seqs, num_kv_heads, head_size,                     \
                page_block_size, subblocks_per_page, max_num_blocks_per_seq,                             \
                k_cmp_bs, k_cmp_hs, v_cmp_bs, v_cmp_hs, k_batch, k_head, k_row,                          \
                v_batch, v_head, v_row, bt_batch, cl_stride);                                            \
        op.process();                                                                                    \
    }

DEFINE_NSA_COMPRESS_KERNEL(nsa_compress_paged_cache_kernel_f16, half)
DEFINE_NSA_COMPRESS_KERNEL(nsa_compress_paged_cache_kernel_bf16, bfloat16_t)

#undef DEFINE_NSA_COMPRESS_KERNEL

}  // namespace
