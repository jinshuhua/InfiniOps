// NSA paged attention kernel (ported from qiyuan InfiniCore).
#include "kernel_operator.h"
#include <type_traits>

constexpr size_t BYTE_ALIGN = 32;
template <typename T>
__aicore__ inline size_t alignTileLen(size_t tile_len, size_t byte_align) {
    size_t bytes = tile_len * sizeof(T);
    size_t aligned_bytes = (bytes % byte_align == 0)
                             ? bytes
                             : (bytes + (byte_align - bytes % byte_align));
    return aligned_bytes / sizeof(T);
}

using namespace AscendC;

namespace {

constexpr size_t NSA_HEAD_DIM = 128;
constexpr int NSA_MAX_SELECT_BLOCKS = 32;
constexpr float NSA_NEG_INF = -3.4028234663852886e38f;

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
class NsaPagedAttentionKernel {
public:
    __aicore__ inline NsaPagedAttentionKernel() {}

    __aicore__ inline void init(
        GM_ADDR out, GM_ADDR q, GM_ADDR k_cmp, GM_ADDR v_cmp,
        GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR block_tables, GM_ADDR cache_lens,
        GM_ADDR gates, bool index_i64, bool gates_f32, float scale,
        int nsa_block_size, int window_size, int select_blocks,
        size_t num_seqs, size_t num_heads, size_t num_kv_heads, size_t head_size,
        size_t page_block_size, size_t subblocks_per_page, size_t max_num_blocks_per_seq,
        ptrdiff_t q_stride, ptrdiff_t q_head_stride,
        ptrdiff_t k_cmp_bs, ptrdiff_t k_cmp_hs, ptrdiff_t v_cmp_bs, ptrdiff_t v_cmp_hs,
        ptrdiff_t k_batch, ptrdiff_t k_head, ptrdiff_t k_row,
        ptrdiff_t v_batch, ptrdiff_t v_head, ptrdiff_t v_row,
        ptrdiff_t o_stride, ptrdiff_t o_head_stride,
        ptrdiff_t bt_batch, ptrdiff_t cl_stride,
        ptrdiff_t g_seq, ptrdiff_t g_branch, ptrdiff_t g_head) {
        _out.SetGlobalBuffer((__gm__ T *)(out));
        _q.SetGlobalBuffer((__gm__ T *)(q));
        _k_cmp.SetGlobalBuffer((__gm__ T *)(k_cmp));
        _v_cmp.SetGlobalBuffer((__gm__ T *)(v_cmp));
        _k_cache.SetGlobalBuffer((__gm__ T *)(k_cache));
        _v_cache.SetGlobalBuffer((__gm__ T *)(v_cache));
        _block_tables = block_tables;
        _cache_lens = cache_lens;
        _gates = gates;
        _index_i64 = index_i64;
        _gates_f32 = gates_f32;
        _scale = scale;
        _nsa_block_size = nsa_block_size;
        _window_size = window_size;
        _select_blocks = select_blocks;
        _num_seqs = num_seqs;
        _num_heads = num_heads;
        _num_kv_heads = num_kv_heads;
        _head_size = head_size;
        _page_block_size = page_block_size;
        _subblocks_per_page = subblocks_per_page;
        _max_num_blocks_per_seq = max_num_blocks_per_seq;
        _q_stride = q_stride;
        _q_head_stride = q_head_stride;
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
        _o_stride = o_stride;
        _o_head_stride = o_head_stride;
        _bt_batch = bt_batch;
        _cl_stride = cl_stride;
        _g_seq = g_seq;
        _g_branch = g_branch;
        _g_head = g_head;

        const size_t aligned = alignTileLen<float>(NSA_HEAD_DIM, BYTE_ALIGN);
        _pipe.InitBuffer(_q_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_comp_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_sel_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_win_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_scalar_buf, alignTileLen<float>(8, BYTE_ALIGN) * sizeof(float));
        _pipe.InitBuffer(_kraw_buf, NSA_HEAD_DIM * sizeof(T));
        _pipe.InitBuffer(_f_buf, NSA_HEAD_DIM * sizeof(float));
        _pipe.InitBuffer(_tmp_buf, NSA_HEAD_DIM * sizeof(float));
        _pipe.InitBuffer(_dsum_buf, alignTileLen<float>(8, BYTE_ALIGN) * sizeof(float));
        _pipe.InitBuffer(_wk_buf, 512 * sizeof(float));
        _pipe.InitBuffer(_blkraw_buf, 64 * NSA_HEAD_DIM * sizeof(T));
        _pipe.InitBuffer(_kf_buf, 64 * NSA_HEAD_DIM * sizeof(float));
        _pipe.InitBuffer(_vf_buf, 64 * NSA_HEAD_DIM * sizeof(float));
        // Per-tile row scores (stride 8 floats = 32B to keep ReduceSum destinations aligned).
        _pipe.InitBuffer(_score_buf, alignTileLen<float>(64 * 8, BYTE_ALIGN) * sizeof(float));
    }

    __aicore__ inline void process() {
        // Parallelize over (sequence, head) jobs across AI cores. Each job
        // writes a disjoint out[seq, head, :] slice and only reads shared
        // caches, so this is race-free. For a single request this still fans
        // out over every head (instead of one core serializing all heads).
        const size_t bid = static_cast<size_t>(GetBlockIdx());
        const size_t nblk = static_cast<size_t>(GetBlockNum());
        const size_t total = _num_seqs * _num_heads;
        for (size_t job = bid; job < total; job += nblk) {
            process_one(job / _num_heads, job % _num_heads);
        }
    }

private:
    __aicore__ inline void exp2vals(float a, float b, float &ea, float &eb) {
        LocalTensor<float> s = _scalar_buf.Get<float>();
        s.SetValue(0, a);
        s.SetValue(1, b);
        PipeBarrier<PIPE_ALL>();
        Exp(s, s, 2);
        PipeBarrier<PIPE_ALL>();
        ea = s.GetValue(0);
        eb = s.GetValue(1);
    }

    __aicore__ inline float readGateValue(ptrdiff_t offset) {
        if (_gates_f32) {
            GlobalTensor<float> g;
            g.SetGlobalBuffer((__gm__ float *)(_gates));
            return g.GetValue(offset);
        }
        GlobalTensor<T> g;
        g.SetGlobalBuffer((__gm__ T *)(_gates));
        return dataToFloat(g.GetValue(offset));
    }

    __aicore__ inline float dotk(const GlobalTensor<T> &src, ptrdiff_t base) {
        LocalTensor<T> kraw = _kraw_buf.Get<T>();
        LocalTensor<float> f = _f_buf.Get<float>();
        LocalTensor<float> t = _tmp_buf.Get<float>();
        LocalTensor<float> ds = _dsum_buf.Get<float>();
        LocalTensor<float> wk = _wk_buf.Get<float>();
        LocalTensor<float> qv = _q_buf.Get<float>();
        DataCopyExtParams p{1, static_cast<uint32_t>(NSA_HEAD_DIM * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(kraw, src[base], p, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(f, kraw, RoundMode::CAST_NONE, NSA_HEAD_DIM);
        Mul(t, qv, f, NSA_HEAD_DIM);
        ReduceSum(ds, t, wk, NSA_HEAD_DIM);
        // Only the V->S dependency (scalar read of the reduction result) needs a
        // barrier; Cast/Mul/ReduceSum are ordered on the vector pipe.
        PipeBarrier<PIPE_ALL>();
        return ds.GetValue(0);
    }

    __aicore__ inline void accv(LocalTensor<float> &acc, const GlobalTensor<T> &src,
                                ptrdiff_t base, float alpha, float beta) {
        LocalTensor<T> vraw = _kraw_buf.Get<T>();
        LocalTensor<float> f = _f_buf.Get<float>();
        LocalTensor<float> t = _tmp_buf.Get<float>();
        DataCopyExtParams p{1, static_cast<uint32_t>(NSA_HEAD_DIM * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(vraw, src[base], p, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(f, vraw, RoundMode::CAST_NONE, NSA_HEAD_DIM);
        Muls(acc, acc, alpha, NSA_HEAD_DIM);
        Muls(t, f, beta, NSA_HEAD_DIM);
        Add(acc, acc, t, NSA_HEAD_DIM);
    }

    __aicore__ inline LocalTensor<float> loadf(const GlobalTensor<T> &src, ptrdiff_t base,
                                               int32_t cnt, int64_t row_stride,
                                               TBuf<TPosition::VECCALC> &fbuf) {
        LocalTensor<T> raw = _blkraw_buf.Get<T>();
        LocalTensor<float> f = fbuf.Get<float>();
        DataCopyExtParams one{1, static_cast<uint32_t>(NSA_HEAD_DIM * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        for (int32_t t = 0; t < cnt; ++t) {
            DataCopyPad(raw[t * static_cast<int32_t>(NSA_HEAD_DIM)],
                        src[base + static_cast<ptrdiff_t>(t) * row_stride], one, pad);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(f, raw, RoundMode::CAST_NONE, cnt * static_cast<int32_t>(NSA_HEAD_DIM));
        PipeBarrier<PIPE_ALL>();
        return f;
    }

    __aicore__ inline float dotrow(LocalTensor<float> &qv, LocalTensor<float> &f, int32_t t) {
        LocalTensor<float> tmp = _tmp_buf.Get<float>();
        LocalTensor<float> ds = _dsum_buf.Get<float>();
        LocalTensor<float> wk = _wk_buf.Get<float>();
        Mul(tmp, qv, f[t * static_cast<int32_t>(NSA_HEAD_DIM)], NSA_HEAD_DIM);
        ReduceSum(ds, tmp, wk, NSA_HEAD_DIM);
        // V->S sync only (see dotk).
        PipeBarrier<PIPE_ALL>();
        return ds.GetValue(0);
    }

    // Batched variant of dotrow: computes `cnt` row scores into _score_buf with a
    // single V->S sync for the whole tile (one per <=64 rows instead of one per
    // row). Row t's score lands at _score_buf[t * 8] (32B aligned).
    __aicore__ inline void dot_tile(LocalTensor<float> &qv, LocalTensor<float> &f, int32_t cnt) {
        LocalTensor<float> tmp = _tmp_buf.Get<float>();
        LocalTensor<float> wk = _wk_buf.Get<float>();
        LocalTensor<float> ds = _score_buf.Get<float>();
        for (int32_t t = 0; t < cnt; ++t) {
            Mul(tmp, qv, f[t * static_cast<int32_t>(NSA_HEAD_DIM)], NSA_HEAD_DIM);
            ReduceSum(ds[t * 8], tmp, wk, NSA_HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline float dot_tile_at(int32_t t) {
        return _score_buf.Get<float>().GetValue(t * 8);
    }

    __aicore__ inline void accrow(LocalTensor<float> &acc, LocalTensor<float> &f, int32_t t,
                                  float alpha, float beta) {
        LocalTensor<float> tmp = _tmp_buf.Get<float>();
        Muls(acc, acc, alpha, NSA_HEAD_DIM);
        Muls(tmp, f[t * static_cast<int32_t>(NSA_HEAD_DIM)], beta, NSA_HEAD_DIM);
        Add(acc, acc, tmp, NSA_HEAD_DIM);
    }

    __aicore__ inline void process_one(size_t seq, size_t head) {
        const int64_t seq_len = readIndexAuto(_cache_lens, _index_i64,
                                              static_cast<ptrdiff_t>(seq) * _cl_stride);
        if (seq_len <= 0) {
            const ptrdiff_t o_base = static_cast<ptrdiff_t>(seq) * _o_stride
                                   + static_cast<ptrdiff_t>(head) * _o_head_stride;
            for (size_t d = 0; d < NSA_HEAD_DIM; ++d) {
                _out.SetValue(o_base + static_cast<ptrdiff_t>(d), floatToData<T>(0.0f));
            }
            return;
        }
        const size_t kv_head = head / (_num_heads / _num_kv_heads);
        const ptrdiff_t q_base = static_cast<ptrdiff_t>(seq) * _q_stride
                               + static_cast<ptrdiff_t>(head) * _q_head_stride;

        LocalTensor<float> qv = _q_buf.Get<float>();
        for (size_t d = 0; d < NSA_HEAD_DIM; ++d) {
            qv.SetValue(d, dataToFloat(_q.GetValue(q_base + static_cast<ptrdiff_t>(d))));
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> comp = _comp_buf.Get<float>();
        LocalTensor<float> sel = _sel_buf.Get<float>();
        LocalTensor<float> win = _win_buf.Get<float>();
        for (size_t d = 0; d < NSA_HEAD_DIM; ++d) {
            comp.SetValue(d, 0.0f);
            sel.SetValue(d, 0.0f);
            win.SetValue(d, 0.0f);
        }

        const int64_t nsa = _nsa_block_size;
        const int64_t nsa_blocks = (seq_len + nsa - 1) / nsa;
        int active_select = _select_blocks;
        if (active_select > NSA_MAX_SELECT_BLOCKS) {
            active_select = NSA_MAX_SELECT_BLOCKS;
        }
        if (active_select < 1) {
            active_select = 1;
        }

        float top_scores[NSA_MAX_SELECT_BLOCKS];
        int top_blocks[NSA_MAX_SELECT_BLOCKS];
        for (int i = 0; i < active_select; ++i) {
            top_scores[i] = NSA_NEG_INF;
            top_blocks[i] = -1;
        }

        // ---- compressed branch over all nsa blocks + top-k selection ----
        float comp_m = 0.0f;
        float comp_l = 0.0f;
        bool comp_has = false;
        for (int64_t nb = 0; nb < nsa_blocks; ++nb) {
            const int64_t tok_begin = nb * nsa;
            const size_t logical_page = static_cast<size_t>(tok_begin / (int64_t)_page_block_size);
            if (logical_page >= _max_num_blocks_per_seq) {
                continue;
            }
            const size_t subblock = static_cast<size_t>((tok_begin % (int64_t)_page_block_size) / nsa);
            const int64_t physical = readIndexAuto(
                _block_tables, _index_i64,
                static_cast<ptrdiff_t>(seq) * _bt_batch + static_cast<ptrdiff_t>(logical_page));
            if (physical < 0) {
                continue;
            }
            const size_t cmp_block = static_cast<size_t>(physical) * _subblocks_per_page + subblock;
            const ptrdiff_t k_base = static_cast<ptrdiff_t>(cmp_block) * _k_cmp_bs
                                   + static_cast<ptrdiff_t>(kv_head) * _k_cmp_hs;
            const ptrdiff_t v_base = static_cast<ptrdiff_t>(cmp_block) * _v_cmp_bs
                                   + static_cast<ptrdiff_t>(kv_head) * _v_cmp_hs;

            float dot = dotk(_k_cmp, k_base);
            const float score = dot * _scale;

            float alpha = 0.0f;
            float beta = 0.0f;
            if (!comp_has) {
                comp_m = score;
                comp_l = 1.0f;
                comp_has = true;
                alpha = 0.0f;
                beta = 1.0f;
            } else {
                const float new_m = (score > comp_m) ? score : comp_m;
                exp2vals(comp_m - new_m, score - new_m, alpha, beta);
                comp_m = new_m;
            }
            accv(comp, _v_cmp, v_base, alpha, beta);
            comp_l = comp_l * alpha + beta;

            if (score > top_scores[active_select - 1]) {
                int pos = active_select - 1;
                while (pos > 0 && score > top_scores[pos - 1]) {
                    top_scores[pos] = top_scores[pos - 1];
                    top_blocks[pos] = top_blocks[pos - 1];
                    --pos;
                }
                top_scores[pos] = score;
                top_blocks[pos] = static_cast<int>(nb);
            }
        }

        // ---- selected blocks full attention (per-block batched k/v) ----
        float sel_m = 0.0f;
        float sel_l = 0.0f;
        bool sel_has = false;
        for (int i = 0; i < active_select; ++i) {
            const int nb = top_blocks[i];
            if (nb < 0) continue;
            const int64_t tok_begin = static_cast<int64_t>(nb) * nsa;
            const int64_t tok_end = (tok_begin + nsa < seq_len) ? (tok_begin + nsa) : seq_len;
            const int64_t cnt64 = tok_end - tok_begin;
            if (cnt64 <= 0) continue;
            const size_t logical_block = static_cast<size_t>(tok_begin / (int64_t)_page_block_size);
            if (logical_block >= _max_num_blocks_per_seq || cnt64 > 64) {
                continue;  // (block sizes are <=64 in this model)
            }
            const size_t row0 = static_cast<size_t>(tok_begin % (int64_t)_page_block_size);
            const int64_t physical = readIndexAuto(
                _block_tables, _index_i64,
                static_cast<ptrdiff_t>(seq) * _bt_batch + static_cast<ptrdiff_t>(logical_block));
            if (physical < 0) continue;
            const int32_t cnt = static_cast<int32_t>(cnt64);
            const ptrdiff_t kbase = static_cast<ptrdiff_t>(physical) * _k_batch
                                  + static_cast<ptrdiff_t>(kv_head) * _k_head
                                  + static_cast<ptrdiff_t>(row0) * _k_row;
            const ptrdiff_t vbase = static_cast<ptrdiff_t>(physical) * _v_batch
                                  + static_cast<ptrdiff_t>(kv_head) * _v_head
                                  + static_cast<ptrdiff_t>(row0) * _v_row;
            LocalTensor<float> kf = loadf(_k_cache, kbase, cnt, _k_row, _kf_buf);
            LocalTensor<float> vf = loadf(_v_cache, vbase, cnt, _v_row, _vf_buf);
            dot_tile(qv, kf, cnt);
            for (int32_t t = 0; t < cnt; ++t) {
                const float score = dot_tile_at(t) * _scale;
                float alpha = 0.0f, beta = 0.0f;
                if (!sel_has) {
                    sel_m = score; sel_l = 1.0f; sel_has = true; beta = 1.0f;
                } else {
                    const float nm = (score > sel_m) ? score : sel_m;
                    exp2vals(sel_m - nm, score - nm, alpha, beta);
                    sel_m = nm;
                }
                accrow(sel, vf, t, alpha, beta);
                sel_l = sel_l * alpha + beta;
            }
        }

        // ---- sliding window branch (page-segmented batched k/v) ----
        float win_m = 0.0f;
        float win_l = 0.0f;
        bool win_has = false;
        const int64_t win_begin = (_window_size > 0)
                                    ? ((seq_len > _window_size) ? (seq_len - _window_size) : 0)
                                    : seq_len;
        for (int64_t tok = win_begin; tok < seq_len;) {
            const size_t logical_block = static_cast<size_t>(tok / (int64_t)_page_block_size);
            if (logical_block >= _max_num_blocks_per_seq) { ++tok; continue; }
            const size_t row0 = static_cast<size_t>(tok % (int64_t)_page_block_size);
            const int64_t physical = readIndexAuto(
                _block_tables, _index_i64,
                static_cast<ptrdiff_t>(seq) * _bt_batch + static_cast<ptrdiff_t>(logical_block));
            if (physical < 0) { ++tok; continue; }
            const int64_t page_boundary = (static_cast<int64_t>(logical_block) + 1) * (int64_t)_page_block_size;
            int64_t seg_end = (page_boundary < seq_len) ? page_boundary : seq_len;
            if (seg_end - tok > 64) seg_end = tok + 64;
            const int32_t cnt = static_cast<int32_t>(seg_end - tok);
            const ptrdiff_t kbase = static_cast<ptrdiff_t>(physical) * _k_batch
                                  + static_cast<ptrdiff_t>(kv_head) * _k_head
                                  + static_cast<ptrdiff_t>(row0) * _k_row;
            const ptrdiff_t vbase = static_cast<ptrdiff_t>(physical) * _v_batch
                                  + static_cast<ptrdiff_t>(kv_head) * _v_head
                                  + static_cast<ptrdiff_t>(row0) * _v_row;
            LocalTensor<float> kf = loadf(_k_cache, kbase, cnt, _k_row, _kf_buf);
            LocalTensor<float> vf = loadf(_v_cache, vbase, cnt, _v_row, _vf_buf);
            dot_tile(qv, kf, cnt);
            for (int32_t t = 0; t < cnt; ++t) {
                const float score = dot_tile_at(t) * _scale;
                float alpha = 0.0f, beta = 0.0f;
                if (!win_has) {
                    win_m = score; win_l = 1.0f; win_has = true; beta = 1.0f;
                } else {
                    const float nm = (score > win_m) ? score : win_m;
                    exp2vals(win_m - nm, score - nm, alpha, beta);
                    win_m = nm;
                }
                accrow(win, vf, t, alpha, beta);
                win_l = win_l * alpha + beta;
            }
            tok = seg_end;
        }

        const float g_cmp = readGateValue(static_cast<ptrdiff_t>(seq) * _g_seq
                                          + 0 * _g_branch + static_cast<ptrdiff_t>(head) * _g_head);
        const float g_sel = readGateValue(static_cast<ptrdiff_t>(seq) * _g_seq
                                          + 1 * _g_branch + static_cast<ptrdiff_t>(head) * _g_head);
        const float g_swa = readGateValue(static_cast<ptrdiff_t>(seq) * _g_seq
                                          + 2 * _g_branch + static_cast<ptrdiff_t>(head) * _g_head);

        const ptrdiff_t o_base = static_cast<ptrdiff_t>(seq) * _o_stride
                               + static_cast<ptrdiff_t>(head) * _o_head_stride;
        const float inv_comp = comp_l > 0.0f ? 1.0f / comp_l : 0.0f;
        const float inv_sel = sel_l > 0.0f ? 1.0f / sel_l : 0.0f;
        const float inv_win = win_l > 0.0f ? 1.0f / win_l : 0.0f;
        for (size_t d = 0; d < NSA_HEAD_DIM; ++d) {
            const float comp_out = comp.GetValue(d) * inv_comp;
            const float sel_out = sel.GetValue(d) * inv_sel;
            const float win_out = win.GetValue(d) * inv_win;
            const float value = g_cmp * comp_out + g_sel * sel_out + g_swa * win_out;
            _out.SetValue(o_base + static_cast<ptrdiff_t>(d), floatToData<T>(value));
        }
    }

    GlobalTensor<T> _out, _q, _k_cmp, _v_cmp, _k_cache, _v_cache;
    GM_ADDR _block_tables = nullptr;
    GM_ADDR _cache_lens = nullptr;
    GM_ADDR _gates = nullptr;
    bool _index_i64 = false;
    bool _gates_f32 = false;
    float _scale = 1.0f;
    int _nsa_block_size = 64;
    int _window_size = 0;
    int _select_blocks = 1;
    size_t _num_seqs = 0, _num_heads = 0, _num_kv_heads = 0, _head_size = 0;
    size_t _page_block_size = 0, _subblocks_per_page = 0, _max_num_blocks_per_seq = 0;
    ptrdiff_t _q_stride = 0, _q_head_stride = 0;
    ptrdiff_t _k_cmp_bs = 0, _k_cmp_hs = 0, _v_cmp_bs = 0, _v_cmp_hs = 0;
    ptrdiff_t _k_batch = 0, _k_head = 0, _k_row = 0;
    ptrdiff_t _v_batch = 0, _v_head = 0, _v_row = 0;
    ptrdiff_t _o_stride = 0, _o_head_stride = 0;
    ptrdiff_t _bt_batch = 0, _cl_stride = 0;
    ptrdiff_t _g_seq = 0, _g_branch = 0, _g_head = 0;

    TPipe _pipe;
    TBuf<TPosition::VECCALC> _q_buf, _comp_buf, _sel_buf, _win_buf, _scalar_buf;
    TBuf<TPosition::VECCALC> _kraw_buf, _f_buf, _tmp_buf, _dsum_buf, _wk_buf;
    TBuf<TPosition::VECCALC> _blkraw_buf, _kf_buf, _vf_buf, _score_buf;
};

#define DEFINE_NSA_ATTENTION_KERNEL(NAME, TYPE)                                                                       \
    extern "C" __global__ __aicore__ void NAME(                                                                                  \
        GM_ADDR out, GM_ADDR q, GM_ADDR k_cmp, GM_ADDR v_cmp, GM_ADDR k_cache, GM_ADDR v_cache,                       \
        GM_ADDR block_tables, GM_ADDR cache_lens, GM_ADDR gates,                                                      \
        bool index_i64, bool gates_f32, float scale,                                                                  \
        int nsa_block_size, int window_size, int select_blocks,                                                       \
        size_t num_seqs, size_t num_heads, size_t num_kv_heads, size_t head_size,                                     \
        size_t page_block_size, size_t subblocks_per_page, size_t max_num_blocks_per_seq,                             \
        ptrdiff_t q_stride, ptrdiff_t q_head_stride,                                                                  \
        ptrdiff_t k_cmp_bs, ptrdiff_t k_cmp_hs, ptrdiff_t v_cmp_bs, ptrdiff_t v_cmp_hs,                               \
        ptrdiff_t k_batch, ptrdiff_t k_head, ptrdiff_t k_row,                                                         \
        ptrdiff_t v_batch, ptrdiff_t v_head, ptrdiff_t v_row,                                                         \
        ptrdiff_t o_stride, ptrdiff_t o_head_stride,                                                                  \
        ptrdiff_t bt_batch, ptrdiff_t cl_stride,                                                                      \
        ptrdiff_t g_seq, ptrdiff_t g_branch, ptrdiff_t g_head) {                                                      \
        NsaPagedAttentionKernel<TYPE> op;                                                                             \
        op.init(out, q, k_cmp, v_cmp, k_cache, v_cache, block_tables, cache_lens, gates, index_i64, gates_f32, scale, \
                nsa_block_size, window_size, select_blocks, num_seqs, num_heads, num_kv_heads, head_size,             \
                page_block_size, subblocks_per_page, max_num_blocks_per_seq,                                         \
                q_stride, q_head_stride, k_cmp_bs, k_cmp_hs, v_cmp_bs, v_cmp_hs,                                     \
                k_batch, k_head, k_row, v_batch, v_head, v_row, o_stride, o_head_stride,                            \
                bt_batch, cl_stride, g_seq, g_branch, g_head);                                                       \
        op.process();                                                                                                 \
    }

DEFINE_NSA_ATTENTION_KERNEL(nsa_paged_attention_kernel_f16, half)
DEFINE_NSA_ATTENTION_KERNEL(nsa_paged_attention_kernel_bf16, bfloat16_t)

} // namespace
