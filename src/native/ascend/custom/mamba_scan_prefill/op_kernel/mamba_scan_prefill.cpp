// Mamba-1 selective scan for PREFILL (seq_len > 1), float32.
//
// State layout [B, N, C], A_T = -exp(A_log).T [N, C] (prepared/persistent on
// host). Each AI-core job handles (batch b, channel tile), keeps that tile's
// state [N, cur] in UB across the whole time loop, and streams sp/x per step.
// Output written is `(dot + x*D) * silu(gate)`; the host applies no extra
// activation in this fused path.
//
// Up to four adjacent time steps are staged into separate UB buffers and
// processed back-to-back in the vector pipeline. This reduces full-pipe
// barriers while preserving the exact recurrence order.
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t CTILE = 512;

class MambaScanPrefillKernel {
 public:
  __aicore__ inline void init(GM_ADDR out, GM_ADDR dt, GM_ADDR x, GM_ADDR bvec,
                              GM_ADDR cvec, GM_ADDR a_t, GM_ADDR d,
                              GM_ADDR gate, GM_ADDR state, GM_ADDR dt_bias,
                              size_t batch, size_t channels, size_t states,
                              size_t tokens, size_t c_tile, size_t grid,
                              size_t g_b_stride, size_t g_row_stride,
                              size_t b_b_stride, size_t b_row_stride,
                              size_t c_b_stride, size_t c_row_stride) {
    out_.SetGlobalBuffer((__gm__ float *)out);
    dt_.SetGlobalBuffer((__gm__ float *)dt);
    x_.SetGlobalBuffer((__gm__ float *)x);
    b_.SetGlobalBuffer((__gm__ float *)bvec);
    c_.SetGlobalBuffer((__gm__ float *)cvec);
    a_.SetGlobalBuffer((__gm__ float *)a_t);
    d_.SetGlobalBuffer((__gm__ float *)d);
    g_.SetGlobalBuffer((__gm__ float *)gate);
    st_.SetGlobalBuffer((__gm__ float *)state);
    bias_.SetGlobalBuffer((__gm__ float *)dt_bias);
    batch_ = batch;
    channels_ = channels;
    states_ = states;
    tokens_ = tokens;
    c_tile_ = c_tile;
    grid_ = grid;
    g_b_stride_ = g_b_stride;
    g_row_stride_ = g_row_stride;
    b_b_stride_ = b_b_stride;
    b_row_stride_ = b_row_stride;
    c_b_stride_ = c_b_stride;
    c_row_stride_ = c_row_stride;
    pipe_.InitBuffer(aBuf_, CTILE * 16 * sizeof(float));  // N*CTILE (N<=16)
    pipe_.InitBuffer(sBuf_, CTILE * 16 * sizeof(float));
    pipe_.InitBuffer(spBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(decBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(uBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(sxBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(spBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(sxBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(spBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(sxBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(spBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(sxBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(bNBuf_, 32 * sizeof(float));
    pipe_.InitBuffer(cNBuf_, 32 * sizeof(float));
    pipe_.InitBuffer(bNBuf2_, 32 * sizeof(float));
    pipe_.InitBuffer(cNBuf2_, 32 * sizeof(float));
    pipe_.InitBuffer(bNBuf3_, 32 * sizeof(float));
    pipe_.InitBuffer(cNBuf3_, 32 * sizeof(float));
    pipe_.InitBuffer(bNBuf4_, 32 * sizeof(float));
    pipe_.InitBuffer(cNBuf4_, 32 * sizeof(float));
    pipe_.InitBuffer(biasBuf_, CTILE * sizeof(float));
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
      const int32_t n = static_cast<int32_t>(states_);

      LocalTensor<float> AT = aBuf_.Get<float>();
      LocalTensor<float> ST = sBuf_.Get<float>();
      LocalTensor<float> spL0 = spBuf_.Get<float>();
      LocalTensor<float> xL0 = xBuf_.Get<float>();
      LocalTensor<float> dL = dBuf_.Get<float>();
      LocalTensor<float> decL = decBuf_.Get<float>();
      LocalTensor<float> uL = uBuf_.Get<float>();
      LocalTensor<float> dotL0 = dotBuf_.Get<float>();
      LocalTensor<float> gL0 = gBuf_.Get<float>();
      LocalTensor<float> sxL0 = sxBuf_.Get<float>();
      LocalTensor<float> spL1 = spBuf2_.Get<float>();
      LocalTensor<float> xL1 = xBuf2_.Get<float>();
      LocalTensor<float> dotL1 = dotBuf2_.Get<float>();
      LocalTensor<float> gL1 = gBuf2_.Get<float>();
      LocalTensor<float> sxL1 = sxBuf2_.Get<float>();
      LocalTensor<float> bNL0 = bNBuf_.Get<float>();
      LocalTensor<float> cNL0 = cNBuf_.Get<float>();
      LocalTensor<float> bNL1 = bNBuf2_.Get<float>();
      LocalTensor<float> cNL1 = cNBuf2_.Get<float>();
      LocalTensor<float> spL2 = spBuf3_.Get<float>();
      LocalTensor<float> xL2 = xBuf3_.Get<float>();
      LocalTensor<float> dotL2 = dotBuf3_.Get<float>();
      LocalTensor<float> gL2 = gBuf3_.Get<float>();
      LocalTensor<float> sxL2 = sxBuf3_.Get<float>();
      LocalTensor<float> bNL2 = bNBuf3_.Get<float>();
      LocalTensor<float> cNL2 = cNBuf3_.Get<float>();
      LocalTensor<float> spL3 = spBuf4_.Get<float>();
      LocalTensor<float> xL3 = xBuf4_.Get<float>();
      LocalTensor<float> dotL3 = dotBuf4_.Get<float>();
      LocalTensor<float> gL3 = gBuf4_.Get<float>();
      LocalTensor<float> sxL3 = sxBuf4_.Get<float>();
      LocalTensor<float> bNL3 = bNBuf4_.Get<float>();
      LocalTensor<float> cNL3 = cNBuf4_.Get<float>();
      LocalTensor<float> biasL = biasBuf_.Get<float>();

      DataCopyExtParams pl{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyExtParams pn{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
      DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};

      // Load A_T tile and state tile (N rows each).
      for (int32_t k = 0; k < n; ++k) {
        DataCopyPad(AT[static_cast<int32_t>(k) * cur],
                    a_[static_cast<size_t>(k) * channels_ + c0], pl, pad);
        DataCopyPad(ST[static_cast<int32_t>(k) * cur],
                    st_[(b * states_ + static_cast<size_t>(k)) * channels_ + c0],
                    pl, pad);
      }
      DataCopyPad(dL, d_[c0], pl, pad);
      DataCopyPad(biasL, bias_[c0], pl, pad);
      PipeBarrier<PIPE_ALL>();

      for (size_t t = 0; t < tokens_; t += 4) {
        const bool has_second = (t + 1) < tokens_;
        const bool has_third = (t + 2) < tokens_;
        const bool has_fourth = (t + 3) < tokens_;
        const size_t base0 = (b * tokens_ + t) * channels_ + c0;
        DataCopyPad(spL0, dt_[base0], pl, pad);
        DataCopyPad(xL0, x_[base0], pl, pad);
        DataCopyPad(bNL0,
                    b_[b * b_b_stride_ + t * b_row_stride_], pn, pad);
        DataCopyPad(cNL0,
                    c_[b * c_b_stride_ + t * c_row_stride_], pn, pad);
        DataCopyPad(gL0, g_[b * g_b_stride_ + t * g_row_stride_ + c0], pl, pad);

        size_t base1 = 0;
        size_t base2 = 0;
        size_t base3 = 0;
        if (has_second) {
          base1 = (b * tokens_ + t + 1) * channels_ + c0;
          DataCopyPad(spL1, dt_[base1], pl, pad);
          DataCopyPad(xL1, x_[base1], pl, pad);
          DataCopyPad(bNL1, b_[b * b_b_stride_ + (t + 1) * b_row_stride_],
                      pn, pad);
          DataCopyPad(cNL1, c_[b * c_b_stride_ + (t + 1) * c_row_stride_],
                      pn, pad);
          DataCopyPad(gL1, g_[b * g_b_stride_ + (t + 1) * g_row_stride_ + c0],
                      pl, pad);
        }
        if (has_third) {
          base2 = (b * tokens_ + t + 2) * channels_ + c0;
          DataCopyPad(spL2, dt_[base2], pl, pad);
          DataCopyPad(xL2, x_[base2], pl, pad);
          DataCopyPad(bNL2, b_[b * b_b_stride_ + (t + 2) * b_row_stride_],
                      pn, pad);
          DataCopyPad(cNL2, c_[b * c_b_stride_ + (t + 2) * c_row_stride_],
                      pn, pad);
          DataCopyPad(gL2, g_[b * g_b_stride_ + (t + 2) * g_row_stride_ + c0],
                      pl, pad);
        }
        if (has_fourth) {
          base3 = (b * tokens_ + t + 3) * channels_ + c0;
          DataCopyPad(spL3, dt_[base3], pl, pad);
          DataCopyPad(xL3, x_[base3], pl, pad);
          DataCopyPad(bNL3, b_[b * b_b_stride_ + (t + 3) * b_row_stride_],
                      pn, pad);
          DataCopyPad(cNL3, c_[b * c_b_stride_ + (t + 3) * c_row_stride_],
                      pn, pad);
          DataCopyPad(gL3, g_[b * g_b_stride_ + (t + 3) * g_row_stride_ + c0],
                      pl, pad);
        }
        // Wait for all MTE2 loads of the four-token group before vector ops.
        PipeBarrier<PIPE_ALL>();

        // Token 0.  sp = softplus(dt + bias) is computed here, in UB, rather
        // than materializing a full [B,T,C] softplus tensor on the host.
        Add(uL, spL0, biasL, cur);
        Abs(decL, uL, cur);
        Muls(decL, decL, -1.0f, cur);
        Exp(decL, decL, cur);
        Adds(decL, decL, 1.0f, cur);
        Ln(decL, decL, cur);
        Maxs(uL, uL, 0.0f, cur);
        Add(spL0, uL, decL, cur);
        Muls(dotL0, xL0, 0.0f, cur);
        Mul(sxL0, spL0, xL0, cur);
        for (int32_t k = 0; k < n; ++k) {
          const int32_t off = static_cast<int32_t>(k) * cur;
          const float bk = bNL0.GetValue(k);
          const float ck = cNL0.GetValue(k);
          Mul(decL, AT[off], spL0, cur);
          Exp(decL, decL, cur);
          Mul(ST[off], ST[off], decL, cur);
          Axpy(ST[off], sxL0, bk, cur);
          Axpy(dotL0, ST[off], ck, cur);
        }
        Mul(uL, xL0, dL, cur);
        Add(dotL0, dotL0, uL, cur);
        Muls(uL, gL0, -1.0f, cur);
        Exp(uL, uL, cur);
        Adds(uL, uL, 1.0f, cur);
        Div(uL, gL0, uL, cur);
        Mul(dotL0, dotL0, uL, cur);

        // Token 1, using the state updated by token 0.
        if (has_second) {
          Add(uL, spL1, biasL, cur);
          Abs(decL, uL, cur);
          Muls(decL, decL, -1.0f, cur);
          Exp(decL, decL, cur);
          Adds(decL, decL, 1.0f, cur);
          Ln(decL, decL, cur);
          Maxs(uL, uL, 0.0f, cur);
          Add(spL1, uL, decL, cur);
          Muls(dotL1, xL1, 0.0f, cur);
          Mul(sxL1, spL1, xL1, cur);
          for (int32_t k = 0; k < n; ++k) {
            const int32_t off = static_cast<int32_t>(k) * cur;
            const float bk = bNL1.GetValue(k);
            const float ck = cNL1.GetValue(k);
            Mul(decL, AT[off], spL1, cur);
            Exp(decL, decL, cur);
            Mul(ST[off], ST[off], decL, cur);
            Axpy(ST[off], sxL1, bk, cur);
            Axpy(dotL1, ST[off], ck, cur);
          }
          Mul(uL, xL1, dL, cur);
          Add(dotL1, dotL1, uL, cur);
          Muls(uL, gL1, -1.0f, cur);
          Exp(uL, uL, cur);
          Adds(uL, uL, 1.0f, cur);
          Div(uL, gL1, uL, cur);
          Mul(dotL1, dotL1, uL, cur);
        }

        // Token 2, using the state updated by tokens 0 and 1.
        if (has_third) {
          Add(uL, spL2, biasL, cur);
          Abs(decL, uL, cur);
          Muls(decL, decL, -1.0f, cur);
          Exp(decL, decL, cur);
          Adds(decL, decL, 1.0f, cur);
          Ln(decL, decL, cur);
          Maxs(uL, uL, 0.0f, cur);
          Add(spL2, uL, decL, cur);
          Muls(dotL2, xL2, 0.0f, cur);
          Mul(sxL2, spL2, xL2, cur);
          for (int32_t k = 0; k < n; ++k) {
            const int32_t off = static_cast<int32_t>(k) * cur;
            const float bk = bNL2.GetValue(k);
            const float ck = cNL2.GetValue(k);
            Mul(decL, AT[off], spL2, cur);
            Exp(decL, decL, cur);
            Mul(ST[off], ST[off], decL, cur);
            Axpy(ST[off], sxL2, bk, cur);
            Axpy(dotL2, ST[off], ck, cur);
          }
          Mul(uL, xL2, dL, cur);
          Add(dotL2, dotL2, uL, cur);
          Muls(uL, gL2, -1.0f, cur);
          Exp(uL, uL, cur);
          Adds(uL, uL, 1.0f, cur);
          Div(uL, gL2, uL, cur);
          Mul(dotL2, dotL2, uL, cur);
        }

        // Token 3, using the state updated by tokens 0..2.
        if (has_fourth) {
          Add(uL, spL3, biasL, cur);
          Abs(decL, uL, cur);
          Muls(decL, decL, -1.0f, cur);
          Exp(decL, decL, cur);
          Adds(decL, decL, 1.0f, cur);
          Ln(decL, decL, cur);
          Maxs(uL, uL, 0.0f, cur);
          Add(spL3, uL, decL, cur);
          Muls(dotL3, xL3, 0.0f, cur);
          Mul(sxL3, spL3, xL3, cur);
          for (int32_t k = 0; k < n; ++k) {
            const int32_t off = static_cast<int32_t>(k) * cur;
            const float bk = bNL3.GetValue(k);
            const float ck = cNL3.GetValue(k);
            Mul(decL, AT[off], spL3, cur);
            Exp(decL, decL, cur);
            Mul(ST[off], ST[off], decL, cur);
            Axpy(ST[off], sxL3, bk, cur);
            Axpy(dotL3, ST[off], ck, cur);
          }
          Mul(uL, xL3, dL, cur);
          Add(dotL3, dotL3, uL, cur);
          Muls(uL, gL3, -1.0f, cur);
          Exp(uL, uL, cur);
          Adds(uL, uL, 1.0f, cur);
          Div(uL, gL3, uL, cur);
          Mul(dotL3, dotL3, uL, cur);
        }

        // V -> MTE3, then store all present outputs.
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(out_[base0], dotL0, po);
        if (has_second) {
          DataCopyPad(out_[base1], dotL1, po);
        }
        if (has_third) {
          DataCopyPad(out_[base2], dotL2, po);
        }
        if (has_fourth) {
          DataCopyPad(out_[base3], dotL3, po);
        }
        // The next iteration loads into different UB buffers and its leading
        // PIPE_ALL barrier orders these MTE3 stores before the next compute.
      }

      // Store final state tile rows back.
      for (int32_t k = 0; k < n; ++k) {
        DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
        DataCopyPad(st_[(b * states_ + static_cast<size_t>(k)) * channels_ + c0],
                    ST[static_cast<int32_t>(k) * cur], po);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  GlobalTensor<float> out_, dt_, x_, b_, c_, a_, d_, g_, st_, bias_;
  size_t batch_ = 0, channels_ = 0, states_ = 0, tokens_ = 0, c_tile_ = 0,
         grid_ = 1, g_b_stride_ = 0, g_row_stride_ = 0, b_b_stride_ = 0,
         b_row_stride_ = 0, c_b_stride_ = 0, c_row_stride_ = 0;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> aBuf_, sBuf_, spBuf_, xBuf_, dBuf_, decBuf_, uBuf_,
      dotBuf_, gBuf_, sxBuf_, spBuf2_, xBuf2_, dotBuf2_, gBuf2_, sxBuf2_,
      spBuf3_, xBuf3_, dotBuf3_, gBuf3_, sxBuf3_, spBuf4_, xBuf4_, dotBuf4_,
      gBuf4_, sxBuf4_, bNBuf_, cNBuf_, bNBuf2_, cNBuf2_, bNBuf3_, cNBuf3_,
      bNBuf4_, cNBuf4_, biasBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void mamba_scan_prefill_float(
    GM_ADDR out, GM_ADDR dt, GM_ADDR x, GM_ADDR bvec, GM_ADDR cvec, GM_ADDR a_t,
    GM_ADDR d, GM_ADDR gate, GM_ADDR state, GM_ADDR dt_bias, size_t batch,
    size_t channels, size_t states, size_t tokens, size_t c_tile, size_t grid,
    size_t g_b_stride, size_t g_row_stride, size_t b_b_stride,
    size_t b_row_stride, size_t c_b_stride, size_t c_row_stride) {
  MambaScanPrefillKernel op;
  op.init(out, dt, x, bvec, cvec, a_t, d, gate, state, dt_bias, batch, channels,
          states, tokens, c_tile, grid, g_b_stride, g_row_stride, b_b_stride,
          b_row_stride, c_b_stride, c_row_stride);
  op.process();
}
