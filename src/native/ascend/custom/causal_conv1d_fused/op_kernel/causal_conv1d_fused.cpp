// Fused depthwise causal conv (mamba mixer), float32.
//
// Conv state layout is [B, K-1, C] (time-major, channels inner); weight is
// pre-transposed to [K, C] on the host. Each AI-core job handles (batch b,
// channel tile) and streams time; it writes the activated conv output (the
// Mamba 910C path fuses SiLU here) and updates the state in place.
//
// Up to four adjacent time steps are staged and processed back-to-back in the
// vector pipeline. This reduces full-pipe barriers while preserving the exact
// per-token state transition order.
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t CTILE = 512;
constexpr int32_t KMAX = 8;

class CausalConv1dFusedKernel {
 public:
  __aicore__ inline void init(GM_ADDR out, GM_ADDR x, GM_ADDR wt, GM_ADDR bias,
                              GM_ADDR state, size_t batch, size_t tokens,
                              size_t channels, size_t kernel, size_t c_tile,
                              size_t grid, size_t x_b_stride,
                              size_t x_row_stride) {
    out_.SetGlobalBuffer((__gm__ float *)out);
    x_.SetGlobalBuffer((__gm__ float *)x);
    w_.SetGlobalBuffer((__gm__ float *)wt);
    b_.SetGlobalBuffer((__gm__ float *)bias);
    st_.SetGlobalBuffer((__gm__ float *)state);
    batch_ = batch;
    tokens_ = tokens;
    channels_ = channels;
    kernel_ = kernel;
    c_tile_ = c_tile;
    grid_ = grid;
    x_b_stride_ = x_b_stride;
    x_row_stride_ = x_row_stride;
    pipe_.InitBuffer(wBuf_, KMAX * CTILE * sizeof(float));
    pipe_.InitBuffer(sBuf_, KMAX * CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(bBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(accBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(accBuf2_, CTILE * sizeof(float));
    pipe_.InitBuffer(accBuf3_, CTILE * sizeof(float));
    pipe_.InitBuffer(accBuf4_, CTILE * sizeof(float));
    pipe_.InitBuffer(tBuf_, CTILE * sizeof(float));
  }

  __aicore__ inline void process() {
    const int32_t k = static_cast<int32_t>(kernel_);
    const int32_t hist = k - 1;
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

      LocalTensor<float> WT = wBuf_.Get<float>();
      LocalTensor<float> ST = sBuf_.Get<float>();
      LocalTensor<float> xL = xBuf_.Get<float>();
      LocalTensor<float> xL2 = xBuf2_.Get<float>();
      LocalTensor<float> xL3 = xBuf3_.Get<float>();
      LocalTensor<float> xL4 = xBuf4_.Get<float>();
      LocalTensor<float> bL = bBuf_.Get<float>();
      LocalTensor<float> accL = accBuf_.Get<float>();
      LocalTensor<float> accL2 = accBuf2_.Get<float>();
      LocalTensor<float> accL3 = accBuf3_.Get<float>();
      LocalTensor<float> accL4 = accBuf4_.Get<float>();
      LocalTensor<float> tL = tBuf_.Get<float>();

      DataCopyExtParams pl{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};

      for (int32_t j = 0; j < k; ++j) {
        DataCopyPad(WT[static_cast<int32_t>(j) * cur],
                    w_[static_cast<size_t>(j) * channels_ + c0], pl, pad);
      }
      for (int32_t j = 0; j < hist; ++j) {
        DataCopyPad(ST[static_cast<int32_t>(j) * cur],
                    st_[(b * static_cast<size_t>(hist) + static_cast<size_t>(j)) *
                            channels_ + c0],
                    pl, pad);
      }
      DataCopyPad(bL, b_[c0], pl, pad);
      PipeBarrier<PIPE_ALL>();

      for (size_t t = 0; t < tokens_; t += 4) {
        const bool has_second = (t + 1) < tokens_;
        const bool has_third = (t + 2) < tokens_;
        const bool has_fourth = (t + 3) < tokens_;
        const size_t obase0 = (b * tokens_ + t) * channels_ + c0;
        const size_t xbase0 = b * x_b_stride_ + t * x_row_stride_ + c0;
        DataCopyPad(xL, x_[xbase0], pl, pad);
        size_t obase1 = 0;
        size_t obase2 = 0;
        size_t obase3 = 0;
        if (has_second) {
          obase1 = (b * tokens_ + t + 1) * channels_ + c0;
          const size_t xbase1 =
              b * x_b_stride_ + (t + 1) * x_row_stride_ + c0;
          DataCopyPad(xL2, x_[xbase1], pl, pad);
        }
        if (has_third) {
          obase2 = (b * tokens_ + t + 2) * channels_ + c0;
          const size_t xbase2 =
              b * x_b_stride_ + (t + 2) * x_row_stride_ + c0;
          DataCopyPad(xL3, x_[xbase2], pl, pad);
        }
        if (has_fourth) {
          obase3 = (b * tokens_ + t + 3) * channels_ + c0;
          const size_t xbase3 =
              b * x_b_stride_ + (t + 3) * x_row_stride_ + c0;
          DataCopyPad(xL4, x_[xbase3], pl, pad);
        }
        PipeBarrier<PIPE_ALL>();

        // Token 0: acc = bias + sum WT*state + WT[hist]*x; then SiLU.
        Adds(accL, bL, 0.0f, cur);
        for (int32_t j = 0; j < hist; ++j) {
          Mul(tL, WT[static_cast<int32_t>(j) * cur],
              ST[static_cast<int32_t>(j) * cur], cur);
          Add(accL, accL, tL, cur);
        }
        Mul(tL, WT[static_cast<int32_t>(hist) * cur], xL, cur);
        Add(accL, accL, tL, cur);
        Muls(tL, accL, -1.0f, cur);
        Exp(tL, tL, cur);
        Adds(tL, tL, 1.0f, cur);
        Div(accL, accL, tL, cur);
        for (int32_t j = 0; j + 1 < hist; ++j) {
          Muls(ST[static_cast<int32_t>(j) * cur],
               ST[static_cast<int32_t>(j + 1) * cur], 1.0f, cur);
        }
        if (hist > 0) {
          Muls(ST[static_cast<int32_t>(hist - 1) * cur], xL, 1.0f, cur);
        }

        // Token 1: uses the state shifted by token 0.
        if (has_second) {
          Adds(accL2, bL, 0.0f, cur);
          for (int32_t j = 0; j < hist; ++j) {
            Mul(tL, WT[static_cast<int32_t>(j) * cur],
                ST[static_cast<int32_t>(j) * cur], cur);
            Add(accL2, accL2, tL, cur);
          }
          Mul(tL, WT[static_cast<int32_t>(hist) * cur], xL2, cur);
          Add(accL2, accL2, tL, cur);
          Muls(tL, accL2, -1.0f, cur);
          Exp(tL, tL, cur);
          Adds(tL, tL, 1.0f, cur);
          Div(accL2, accL2, tL, cur);
          for (int32_t j = 0; j + 1 < hist; ++j) {
            Muls(ST[static_cast<int32_t>(j) * cur],
                 ST[static_cast<int32_t>(j + 1) * cur], 1.0f, cur);
          }
          if (hist > 0) {
            Muls(ST[static_cast<int32_t>(hist - 1) * cur], xL2, 1.0f, cur);
          }
        }

        // Token 2, using the state shifted by tokens 0 and 1.
        if (has_third) {
          Adds(accL3, bL, 0.0f, cur);
          for (int32_t j = 0; j < hist; ++j) {
            Mul(tL, WT[static_cast<int32_t>(j) * cur],
                ST[static_cast<int32_t>(j) * cur], cur);
            Add(accL3, accL3, tL, cur);
          }
          Mul(tL, WT[static_cast<int32_t>(hist) * cur], xL3, cur);
          Add(accL3, accL3, tL, cur);
          Muls(tL, accL3, -1.0f, cur);
          Exp(tL, tL, cur);
          Adds(tL, tL, 1.0f, cur);
          Div(accL3, accL3, tL, cur);
          for (int32_t j = 0; j + 1 < hist; ++j) {
            Muls(ST[static_cast<int32_t>(j) * cur],
                 ST[static_cast<int32_t>(j + 1) * cur], 1.0f, cur);
          }
          if (hist > 0) {
            Muls(ST[static_cast<int32_t>(hist - 1) * cur], xL3, 1.0f, cur);
          }
        }

        // Token 3, using the state shifted by tokens 0..2.
        if (has_fourth) {
          Adds(accL4, bL, 0.0f, cur);
          for (int32_t j = 0; j < hist; ++j) {
            Mul(tL, WT[static_cast<int32_t>(j) * cur],
                ST[static_cast<int32_t>(j) * cur], cur);
            Add(accL4, accL4, tL, cur);
          }
          Mul(tL, WT[static_cast<int32_t>(hist) * cur], xL4, cur);
          Add(accL4, accL4, tL, cur);
          Muls(tL, accL4, -1.0f, cur);
          Exp(tL, tL, cur);
          Adds(tL, tL, 1.0f, cur);
          Div(accL4, accL4, tL, cur);
          for (int32_t j = 0; j + 1 < hist; ++j) {
            Muls(ST[static_cast<int32_t>(j) * cur],
                 ST[static_cast<int32_t>(j + 1) * cur], 1.0f, cur);
          }
          if (hist > 0) {
            Muls(ST[static_cast<int32_t>(hist - 1) * cur], xL4, 1.0f, cur);
          }
        }

        PipeBarrier<PIPE_ALL>();
        DataCopyPad(out_[obase0], accL, po);
        if (has_second) {
          DataCopyPad(out_[obase1], accL2, po);
        }
        if (has_third) {
          DataCopyPad(out_[obase2], accL3, po);
        }
        if (has_fourth) {
          DataCopyPad(out_[obase3], accL4, po);
        }
        // The next iteration loads into different UB buffers and its leading
        // PIPE_ALL barrier orders these MTE3 stores before the next compute.
      }

      for (int32_t j = 0; j < hist; ++j) {
        DataCopyPad(st_[(b * static_cast<size_t>(hist) + static_cast<size_t>(j)) *
                            channels_ + c0],
                    ST[static_cast<int32_t>(j) * cur], po);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  GlobalTensor<float> out_, x_, w_, b_, st_;
  size_t batch_ = 0, tokens_ = 0, channels_ = 0, kernel_ = 0, c_tile_ = 0,
         grid_ = 1, x_b_stride_ = 0, x_row_stride_ = 0;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> wBuf_, sBuf_, xBuf_, xBuf2_, xBuf3_, xBuf4_, bBuf_,
      accBuf_, accBuf2_, accBuf3_, accBuf4_, tBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void causal_conv1d_fused_float(
    GM_ADDR out, GM_ADDR x, GM_ADDR wt, GM_ADDR bias, GM_ADDR state,
    size_t batch, size_t tokens, size_t channels, size_t kernel, size_t c_tile,
    size_t grid, size_t x_b_stride, size_t x_row_stride) {
  CausalConv1dFusedKernel op;
  op.init(out, x, wt, bias, state, batch, tokens, channels, kernel, c_tile, grid,
          x_b_stride, x_row_stride);
  op.process();
}
