// Mamba-1 selective scan for DECODE (seq_len == 1), float32.
//
// State layout is [B, N, C] and A_T = -exp(A_log).T is [N, C] (both prepared on
// the host). Each AI-core job handles (batch b, channel tile [c0, c0+CTILE)) and
// vectorizes over the channel tile, looping the (small) state dim N. This turns
// the per-step scan from dozens of elementwise/reduction kernels into one fused
// kernel. The output written here is `dot + x*D`; the host applies `* silu(gate)`.
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t CTILE = 1024;  // channel tile (<= CTILE)

class MambaScanDecodeKernel {
 public:
  __aicore__ inline void init(GM_ADDR out, GM_ADDR sp, GM_ADDR x, GM_ADDR bvec,
                              GM_ADDR cvec, GM_ADDR a_t, GM_ADDR d, GM_ADDR gate,
                              GM_ADDR state, size_t batch, size_t channels,
                              size_t states, size_t c_tile, size_t grid, size_t g_b_stride) {
    out_.SetGlobalBuffer((__gm__ float *)out);
    sp_.SetGlobalBuffer((__gm__ float *)sp);
    x_.SetGlobalBuffer((__gm__ float *)x);
    b_.SetGlobalBuffer((__gm__ float *)bvec);
    c_.SetGlobalBuffer((__gm__ float *)cvec);
    a_.SetGlobalBuffer((__gm__ float *)a_t);
    d_.SetGlobalBuffer((__gm__ float *)d);
    g_.SetGlobalBuffer((__gm__ float *)gate);
    st_.SetGlobalBuffer((__gm__ float *)state);
    batch_ = batch;
    channels_ = channels;
    states_ = states;
    c_tile_ = c_tile;
    grid_ = grid;
    g_b_stride_ = g_b_stride;
    pipe_.InitBuffer(aBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(sBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(spBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(decBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(uBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf_, CTILE * sizeof(float));
  }

  __aicore__ inline void process() {
    const size_t ntiles = (channels_ + c_tile_ - 1) / c_tile_;
    const size_t total = batch_ * ntiles;
    const size_t bid = static_cast<size_t>(GetBlockIdx());
    const size_t nblk = static_cast<size_t>(GetBlockNum());
    for (size_t job = bid; job < total; job += nblk) {
      const size_t b = job / ntiles;
      const size_t tile = job % ntiles;
      const size_t c0 = tile * c_tile_;
      const int32_t cur = static_cast<int32_t>(
          (c0 + c_tile_ <= channels_) ? c_tile_ : (channels_ - c0));

      LocalTensor<float> spL = spBuf_.Get<float>();
      LocalTensor<float> xL = xBuf_.Get<float>();
      LocalTensor<float> dL = dBuf_.Get<float>();
      LocalTensor<float> dotL = dotBuf_.Get<float>();
      LocalTensor<float> aL = aBuf_.Get<float>();
      LocalTensor<float> sL = sBuf_.Get<float>();
      LocalTensor<float> decL = decBuf_.Get<float>();
      LocalTensor<float> uL = uBuf_.Get<float>();

      DataCopyExtParams pl{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};

      // sp [B,C], x [B,C], d [C]
      DataCopyPad(spL, sp_[b * channels_ + c0], pl, pad);
      DataCopyPad(xL, x_[b * channels_ + c0], pl, pad);
      DataCopyPad(dL, d_[c0], pl, pad);
      PipeBarrier<PIPE_ALL>();

      // dot = 0
      Muls(dotL, xL, 0.0f, cur);
      PipeBarrier<PIPE_ALL>();

      const int32_t n = static_cast<int32_t>(states_);
      for (int32_t k = 0; k < n; ++k) {
        const size_t row = (b * states_ + static_cast<size_t>(k)) * channels_ + c0;
        DataCopyPad(aL, a_[static_cast<size_t>(k) * channels_ + c0], pl, pad);
        DataCopyPad(sL, st_[row], pl, pad);
        PipeBarrier<PIPE_ALL>();

        // Consecutive V ops are in-order; only MTE<->V boundaries need barriers.
        Mul(decL, aL, spL, cur);
        Exp(decL, decL, cur);
        const float bk = b_.GetValue(b * states_ + static_cast<size_t>(k));
        Mul(uL, spL, xL, cur);
        Muls(uL, uL, bk, cur);
        Mul(sL, sL, decL, cur);
        Add(sL, sL, uL, cur);
        const float ck = c_.GetValue(b * states_ + static_cast<size_t>(k));
        Muls(uL, sL, ck, cur);
        Add(dotL, dotL, uL, cur);
        // V -> MTE3 (store), then barrier before next k overwrites aL/sL.
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams ps{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
        DataCopyPad(st_[row], sL, ps);
        PipeBarrier<PIPE_ALL>();
      }

      // out = dot + x*d
      Mul(uL, xL, dL, cur);
      PipeBarrier<PIPE_ALL>();
      Add(dotL, dotL, uL, cur);
      // out = (dot + x*D) * silu(gate); gate read with row stride.
      LocalTensor<float> gL = gBuf_.Get<float>();
      DataCopyPad(gL, g_[b * g_b_stride_ + c0], pl, pad);
      PipeBarrier<PIPE_ALL>();
      Muls(uL, gL, -1.0f, cur);
      Exp(uL, uL, cur);
      Adds(uL, uL, 1.0f, cur);
      Div(uL, gL, uL, cur);
      Mul(dotL, dotL, uL, cur);
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPad(out_[b * channels_ + c0], dotL, po);
      PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  GlobalTensor<float> out_, sp_, x_, b_, c_, a_, d_, g_, st_;
  size_t batch_ = 0, channels_ = 0, states_ = 0, c_tile_ = 0, grid_ = 1,
         g_b_stride_ = 0;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> aBuf_, sBuf_, spBuf_, xBuf_, dBuf_, decBuf_, uBuf_,
      dotBuf_, gBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void mamba_scan_decode_float(
    GM_ADDR out, GM_ADDR sp, GM_ADDR x, GM_ADDR bvec, GM_ADDR cvec, GM_ADDR a_t,
    GM_ADDR d, GM_ADDR gate, GM_ADDR state, size_t batch, size_t channels,
    size_t states, size_t c_tile, size_t grid, size_t g_b_stride) {
  MambaScanDecodeKernel op;
  op.init(out, sp, x, bvec, cvec, a_t, d, gate, state, batch, channels, states,
          c_tile, grid, g_b_stride);
  op.process();
}
