// Ported kernel: mamba_selective_scan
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

constexpr size_t MAMBA_SCAN_BLOCK_CAP = 48;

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

template <typename T>
class MambaSelectiveScanKernel {
public:
    __aicore__ inline MambaSelectiveScanKernel() {}

    __aicore__ inline void init(
        GM_ADDR out, GM_ADDR x, GM_ADDR dt, GM_ADDR b, GM_ADDR c,
        GM_ADDR a_log, GM_ADDR d, GM_ADDR gate, GM_ADDR dt_bias,
        GM_ADDR state, size_t batch, size_t seq_len,
        size_t intermediate, size_t state_size) {
        _out_gm.SetGlobalBuffer((__gm__ T *)(out));
        _x_gm.SetGlobalBuffer((__gm__ T *)(x));
        _dt_gm.SetGlobalBuffer((__gm__ T *)(dt));
        _b_gm.SetGlobalBuffer((__gm__ T *)(b));
        _c_gm.SetGlobalBuffer((__gm__ T *)(c));
        _a_log_gm.SetGlobalBuffer((__gm__ T *)(a_log));
        _d_gm.SetGlobalBuffer((__gm__ T *)(d));
        _gate_gm.SetGlobalBuffer((__gm__ T *)(gate));
        _dt_bias_gm.SetGlobalBuffer((__gm__ T *)(dt_bias));
        _state_gm.SetGlobalBuffer((__gm__ float *)(state));

        _batch = batch;
        _seq_len = seq_len;
        _intermediate = intermediate;
        _state_size = state_size;

        const size_t aligned = alignTileLen<float>(state_size, BYTE_ALIGN);
        _pipe.InitBuffer(_state_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_decay_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_disc_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_b_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_c_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_tmp_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_work_buf, aligned * sizeof(float));
        _pipe.InitBuffer(_scalar_buf, alignTileLen<float>(16, BYTE_ALIGN) * sizeof(float));
    }

    __aicore__ inline void process() {
        const size_t total = _batch * _intermediate;
        for (size_t item = 0; item < total; ++item) {
            const size_t batch_idx = item / _intermediate;
            const size_t ch = item % _intermediate;
            process_one(batch_idx, ch);
        }
    }

private:
    __aicore__ inline float softplus_stable(float v) {
        if (v > 20.0f) {
            return v;
        }
        LocalTensor<float> s = _scalar_buf.Get<float>();
        s.SetValue(0, v);
        PipeBarrier<PIPE_ALL>();
        Exp(s, s, 1);
        PipeBarrier<PIPE_ALL>();
        Adds(s, s, 1.0f, 1);
        PipeBarrier<PIPE_ALL>();
        Ln(s, s, 1);
        PipeBarrier<PIPE_ALL>();
        return s.GetValue(0);
    }

    __aicore__ inline float exp_scalar(float v) {
        LocalTensor<float> s = _scalar_buf.Get<float>();
        s.SetValue(0, v);
        PipeBarrier<PIPE_ALL>();
        Exp(s, s, 1);
        PipeBarrier<PIPE_ALL>();
        return s.GetValue(0);
    }

    __aicore__ inline void process_one(size_t batch_idx, size_t ch) {
        const size_t ss = _state_size;
        LocalTensor<float> state = _state_buf.Get<float>();
        LocalTensor<float> decay = _decay_buf.Get<float>();
        LocalTensor<float> disc = _disc_buf.Get<float>();
        LocalTensor<float> bbuf = _b_buf.Get<float>();
        LocalTensor<float> cbuf = _c_buf.Get<float>();
        LocalTensor<float> tmp = _tmp_buf.Get<float>();
        LocalTensor<float> work = _work_buf.Get<float>();
        (void)work;

        const ptrdiff_t state_base = static_cast<ptrdiff_t>(batch_idx * _intermediate + ch) * ss;
        const ptrdiff_t a_base = static_cast<ptrdiff_t>(ch) * ss;

        const float dt_bias_val = dataToFloat(_dt_bias_gm.GetValue(static_cast<ptrdiff_t>(ch)));
        const float d_val = dataToFloat(_d_gm.GetValue(static_cast<ptrdiff_t>(ch)));

        for (size_t n = 0; n < ss; ++n) {
            state.SetValue(n, _state_gm.GetValue(state_base + static_cast<ptrdiff_t>(n)));
            decay.SetValue(n, dataToFloat(_a_log_gm.GetValue(a_base + static_cast<ptrdiff_t>(n))));
        }
        PipeBarrier<PIPE_ALL>();
        Exp(decay, decay, static_cast<int32_t>(ss));
        PipeBarrier<PIPE_ALL>();
        Muls(decay, decay, -1.0f, static_cast<int32_t>(ss));
        PipeBarrier<PIPE_ALL>();

        for (size_t t = 0; t < _seq_len; ++t) {
            const ptrdiff_t x_idx = static_cast<ptrdiff_t>(batch_idx * _seq_len + t) * _intermediate + static_cast<ptrdiff_t>(ch);
            const float xt = dataToFloat(_x_gm.GetValue(x_idx));
            const float dt_raw = dataToFloat(_dt_gm.GetValue(x_idx));
            const float gate_val = dataToFloat(_gate_gm.GetValue(x_idx));
            const float dtv = softplus_stable(dt_raw + dt_bias_val);

            const ptrdiff_t bc_base = static_cast<ptrdiff_t>(batch_idx * _seq_len + t) * ss;
            for (size_t n = 0; n < ss; ++n) {
                bbuf.SetValue(n, dataToFloat(_b_gm.GetValue(bc_base + static_cast<ptrdiff_t>(n))));
                cbuf.SetValue(n, dataToFloat(_c_gm.GetValue(bc_base + static_cast<ptrdiff_t>(n))));
            }
            PipeBarrier<PIPE_ALL>();

            Muls(disc, decay, dtv, static_cast<int32_t>(ss));
            PipeBarrier<PIPE_ALL>();
            Exp(disc, disc, static_cast<int32_t>(ss));
            PipeBarrier<PIPE_ALL>();

            Mul(state, state, disc, static_cast<int32_t>(ss));
            PipeBarrier<PIPE_ALL>();
            Muls(tmp, bbuf, dtv * xt, static_cast<int32_t>(ss));
            PipeBarrier<PIPE_ALL>();
            Add(state, state, tmp, static_cast<int32_t>(ss));
            PipeBarrier<PIPE_ALL>();

            float dot = 0.0f;
            for (size_t n = 0; n < ss; ++n) {
                dot += state.GetValue(n) * cbuf.GetValue(n);
            }

            float y = dot + xt * d_val;
            const float gate_exp = exp_scalar(-gate_val);
            y *= gate_val / (1.0f + gate_exp);
            _out_gm.SetValue(x_idx, floatToData<T>(y));
            PipeBarrier<PIPE_ALL>();
        }

        for (size_t n = 0; n < ss; ++n) {
            _state_gm.SetValue(state_base + static_cast<ptrdiff_t>(n), state.GetValue(n));
        }
    }

    GlobalTensor<T> _out_gm, _x_gm, _dt_gm, _b_gm, _c_gm;
    GlobalTensor<T> _a_log_gm, _d_gm, _gate_gm, _dt_bias_gm;
    GlobalTensor<float> _state_gm;

    TPipe _pipe;
    TBuf<TPosition::VECCALC> _state_buf, _decay_buf, _disc_buf, _b_buf, _c_buf, _tmp_buf, _work_buf, _scalar_buf;

    size_t _batch = 0, _seq_len = 0, _intermediate = 0, _state_size = 0;
};

#define DEFINE_MAMBA_SCAN_KERNEL(KERNEL_NAME, TYPE)                                              \
    extern "C" __global__ __aicore__ void KERNEL_NAME(GM_ADDR out, GM_ADDR x, GM_ADDR dt, GM_ADDR b,        \
                                           GM_ADDR c, GM_ADDR a_log, GM_ADDR d, GM_ADDR gate,    \
                                           GM_ADDR dt_bias, GM_ADDR state, size_t batch,         \
                                           size_t seq_len, size_t intermediate,                  \
                                           size_t state_size) {                                   \
        MambaSelectiveScanKernel<TYPE> op;                                                       \
        op.init(out, x, dt, b, c, a_log, d, gate, dt_bias, state,                                \
                batch, seq_len, intermediate, state_size);                                       \
        op.process();                                                                            \
    }

DEFINE_MAMBA_SCAN_KERNEL(mamba_selective_scan_kernel_half, half)
DEFINE_MAMBA_SCAN_KERNEL(mamba_selective_scan_kernel_float, float)
DEFINE_MAMBA_SCAN_KERNEL(mamba_selective_scan_kernel_bf16, bfloat16_t)

} // namespace
