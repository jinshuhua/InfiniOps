// Mamba-1 selective scan for DECODE (seq_len == 1), float32.
//
// State layout is [B, N, C] and A_T = -exp(A_log).T is [N, C] (both prepared on
// the host). Each AI-core job handles (batch b, channel tile [c0, c0+CTILE)) and
// vectorizes over the channel tile, looping the (small) state dim N. Softplus is
// fused into the kernel (dt + dt_bias), so the host does not launch a separate
// SoftplusV2/Add pair per layer per decode step.
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t CTILE = 1024;  // channel tile (<= CTILE)
// Load/compute/store state rows in groups to share barriers across N rows.
constexpr int32_t KGROUP = 16;

class MambaScanDecodeKernel {
 public:
  __aicore__ inline void init(GM_ADDR out, GM_ADDR dt, GM_ADDR dt_bias,
                              GM_ADDR x, GM_ADDR bvec, GM_ADDR cvec, GM_ADDR a_t,
                              GM_ADDR d, GM_ADDR gate, GM_ADDR state,
                              size_t batch, size_t channels, size_t states,
                              size_t c_tile, size_t grid, size_t g_b_stride,
                              size_t b_b_stride, size_t c_b_stride) {
    out_.SetGlobalBuffer((__gm__ float *)out);
    dt_.SetGlobalBuffer((__gm__ float *)dt);
    bias_.SetGlobalBuffer((__gm__ float *)dt_bias);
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
    b_b_stride_ = b_b_stride;
    c_b_stride_ = c_b_stride;
    pipe_.InitBuffer(aBuf_, KGROUP * CTILE * sizeof(float));
    pipe_.InitBuffer(sBuf_, KGROUP * CTILE * sizeof(float));
    pipe_.InitBuffer(spBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(biasBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(decBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(uBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(sxBuf_, CTILE * sizeof(float));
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
      LocalTensor<float> biasL = biasBuf_.Get<float>();
      LocalTensor<float> xL = xBuf_.Get<float>();
      LocalTensor<float> dL = dBuf_.Get<float>();
      LocalTensor<float> dotL = dotBuf_.Get<float>();
      LocalTensor<float> sxL = sxBuf_.Get<float>();
      LocalTensor<float> aG = aBuf_.Get<float>();
      LocalTensor<float> sG = sBuf_.Get<float>();
      LocalTensor<float> aL = aBuf_.Get<float>();
      LocalTensor<float> sL = sBuf_.Get<float>();
      LocalTensor<float> decL = decBuf_.Get<float>();
      LocalTensor<float> uL = uBuf_.Get<float>();
      LocalTensor<float> gL = gBuf_.Get<float>();

      DataCopyExtParams pl{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};

      // sp = softplus(dt + dt_bias), computed in-kernel.
      // Stable form: max(z,0) + ln(1 + exp(-abs(z))).
      DataCopyPad(spL, dt_[b * channels_ + c0], pl, pad);
      DataCopyPad(biasL, bias_[c0], pl, pad);
      DataCopyPad(xL, x_[b * channels_ + c0], pl, pad);
      DataCopyPad(dL, d_[c0], pl, pad);
      // gate is independent of the scan; fetch it with the other inputs.
      DataCopyPad(gL, g_[b * g_b_stride_ + c0], pl, pad);
      PipeBarrier<PIPE_ALL>();
      Add(spL, spL, biasL, cur);
      Abs(uL, spL, cur);
      Muls(uL, uL, -1.0f, cur);
      Exp(uL, uL, cur);
      Adds(uL, uL, 1.0f, cur);
      Ln(uL, uL, cur);
      Maxs(spL, spL, 0.0f, cur);
      Add(spL, spL, uL, cur);

      // dot = 0; sp*x is shared by every state row.  The first state load's
      // barrier also orders these V ops before the scan loop.
      Muls(dotL, xL, 0.0f, cur);
      Mul(sxL, spL, xL, cur);

      const int32_t n = static_cast<int32_t>(states_);
      DataCopyExtParams ps{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      if (batch_ <= 8) {
        for (int32_t k0 = 0; k0 < n; k0 += KGROUP) {
          const int32_t g = (n - k0 < KGROUP) ? (n - k0) : KGROUP;
          for (int32_t j = 0; j < g; ++j) {
            const int32_t off = j * cur;
            const size_t k = static_cast<size_t>(k0 + j);
            DataCopyPad(aG[off], a_[k * channels_ + c0], pl, pad);
            DataCopyPad(sG[off], st_[(b * states_ + k) * channels_ + c0], pl, pad);
          }
          PipeBarrier<PIPE_ALL>();

          for (int32_t j = 0; j < g; ++j) {
            const int32_t off = j * cur;
            const int32_t k = k0 + j;
            Mul(decL, aG[off], spL, cur);
            Exp(decL, decL, cur);
            Mul(sG[off], sG[off], decL, cur);
            Axpy(sG[off], sxL,
                 b_.GetValue(b * b_b_stride_ + static_cast<size_t>(k)), cur);
            Axpy(dotL, sG[off],
                 c_.GetValue(b * c_b_stride_ + static_cast<size_t>(k)), cur);
          }
          PipeBarrier<PIPE_ALL>();
          for (int32_t j = 0; j < g; ++j) {
            const int32_t off = j * cur;
            const size_t k = static_cast<size_t>(k0 + j);
            DataCopyPad(st_[(b * states_ + k) * channels_ + c0], sG[off], ps);
          }
          // Next group will overwrite sG; the last group can let its state
          // stores overlap the remaining gate/output vector work.
          if (k0 + g < n) {
            PipeBarrier<PIPE_ALL>();
          }
        }
      } else {
        for (int32_t k = 0; k < n; ++k) {
          const size_t row = (b * states_ + static_cast<size_t>(k)) * channels_ + c0;
          DataCopyPad(aL, a_[static_cast<size_t>(k) * channels_ + c0], pl, pad);
          DataCopyPad(sL, st_[row], pl, pad);
          PipeBarrier<PIPE_ALL>();

          Mul(decL, aL, spL, cur);
          Exp(decL, decL, cur);
          Mul(sL, sL, decL, cur);
          Axpy(sL, sxL,
               b_.GetValue(b * b_b_stride_ + static_cast<size_t>(k)), cur);
          Axpy(dotL, sL,
               c_.GetValue(b * c_b_stride_ + static_cast<size_t>(k)), cur);
          PipeBarrier<PIPE_ALL>();
          DataCopyPad(st_[row], sL, ps);
          PipeBarrier<PIPE_ALL>();
        }
      }

      // out = dot + x*d (V ops are in-order)
      Mul(uL, xL, dL, cur);
      Add(dotL, dotL, uL, cur);
      // out = (dot + x*D) * silu(gate); gate was prefetched above.
      Muls(uL, gL, -1.0f, cur);
      Exp(uL, uL, cur);
      Adds(uL, uL, 1.0f, cur);
      Div(uL, gL, uL, cur);
      Mul(dotL, dotL, uL, cur);
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPad(out_[b * channels_ + c0], dotL, po);
      // The next job's initial PIPE_ALL barrier orders this MTE3 store
      // before the next job's dotL write; no tail wait is needed.
    }
  }

 private:
  GlobalTensor<float> out_, dt_, bias_, x_, b_, c_, a_, d_, g_, st_;
  size_t batch_ = 0, channels_ = 0, states_ = 0, c_tile_ = 0, grid_ = 1,
         g_b_stride_ = 0, b_b_stride_ = 0, c_b_stride_ = 0;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> aBuf_, sBuf_, spBuf_, biasBuf_, xBuf_, dBuf_, decBuf_,
      uBuf_, dotBuf_, gBuf_, sxBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void mamba_scan_decode_float(
    GM_ADDR out, GM_ADDR dt, GM_ADDR dt_bias, GM_ADDR x, GM_ADDR bvec,
    GM_ADDR cvec, GM_ADDR a_t, GM_ADDR d, GM_ADDR gate, GM_ADDR state,
    size_t batch, size_t channels, size_t states, size_t c_tile, size_t grid,
    size_t g_b_stride, size_t b_b_stride, size_t c_b_stride) {
  MambaScanDecodeKernel op;
  op.init(out, dt, dt_bias, x, bvec, cvec, a_t, d, gate, state, batch, channels,
          states, c_tile, grid, g_b_stride, b_b_stride, c_b_stride);
  op.process();
}
