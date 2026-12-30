// Copyright (c) 2026 InfiniTensor.
//
// CANN 9.1's `AscendCheckSoCVersion` (pulled in from
// `libascendc_runtime.a` by the generated AscendC host stub) constructs a
// `std::string` from `aclrtGetSocName()`, which returns nullptr until ACL is
// initialised.  The host stub registers its kernels from a static
// constructor, so without this bootstrap `dlopen("libinfiniops.so")` aborts
// with `basic_string::_S_construct null not valid` on CANN 9.1.
//
// `aclInit` is idempotent, so running it from the earliest constructor is
// safe even when the host process (torch_npu/InfiniRT) initialises ACL later.

#include <cstdio>
#include <cstdlib>

#if defined(__has_include)
#if __has_include(<acl/acl.h>)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#define INFINI_OPS_HAS_ACL 1
#endif
#endif

#ifdef INFINI_OPS_HAS_ACL
namespace {

__attribute__((constructor(101))) void infini_ops_acl_bootstrap() {
  static const bool initialised = []() {
    const auto ret = aclInit(nullptr);
    if (std::getenv("INFINI_ACL_BOOTSTRAP_DEBUG")) {
      std::fprintf(stderr, "[infiniops] aclInit ret=%d soc=%s\n",
                   static_cast<int>(ret), aclrtGetSocName());
    }
    return ret == ACL_SUCCESS;
  }();
  (void)initialised;
}

}  // namespace
#endif

// Explicit instantiations for operators referenced by InfiniLM that have no
// compiled provider on enabled backends (dispatcher symbols only; invoking
// them throws at runtime).

#include "operator.h"
#include "base/chunk_gated_delta_rule.h"
#include "base/convolution.h"
#include "base/deepseek_moe.h"
#include "base/fused_gated_delta_net_gating.h"
#include "base/fused_qk_norm.h"
#include "base/fused_qk_rms_norm.h"
#include "base/i8_gemm.h"
#include "base/matmul_weight_nz.h"
#include "base/moe_align_block_size.h"
#include "base/moe_fused_dense.h"
#include "base/moe_fused_gate.h"
#include "base/pad.h"
#include "base/per_channel_quant_i8.h"
#include "base/per_tensor_dequant_i8.h"
#include "base/per_tensor_quant_i8.h"
#include "base/quick_gelu.h"
#include "base/recurrent_gated_delta_rule.h"
#include "base/topk_sigmoid.h"
#include "base/topk_softmax.h"
#include "base/trans_matmul_weight_nz.h"
#include "base/w4_marlin_gemm.h"
#include "base/w4_marlin_parameters.h"
#include "base/w4_marlin_repack.h"

namespace infini::ops {
template class Operator<::infini::ops::ChunkGatedDeltaRule>;
template class Operator<::infini::ops::ChunkGatedDeltaRule, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::Convolution>;
template class Operator<::infini::ops::Convolution, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::DeepseekMoe>;
template class Operator<::infini::ops::DeepseekMoe, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::FusedGatedDeltaNetGating>;
template class Operator<::infini::ops::FusedGatedDeltaNetGating, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::FusedQkNorm>;
template class Operator<::infini::ops::FusedQkNorm, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::FusedQkRmsNorm>;
template class Operator<::infini::ops::FusedQkRmsNorm, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::I8Gemm>;
template class Operator<::infini::ops::I8Gemm, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::MatmulWeightNz>;
template class Operator<::infini::ops::MatmulWeightNz, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::MoeAlignBlockSize>;
template class Operator<::infini::ops::MoeAlignBlockSize, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::MoeFusedDense>;
template class Operator<::infini::ops::MoeFusedDense, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::MoeFusedGate>;
template class Operator<::infini::ops::MoeFusedGate, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::Pad>;
template class Operator<::infini::ops::Pad, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::PerChannelQuantI8>;
template class Operator<::infini::ops::PerChannelQuantI8, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::PerTensorDequantI8>;
template class Operator<::infini::ops::PerTensorDequantI8, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::PerTensorQuantI8>;
template class Operator<::infini::ops::PerTensorQuantI8, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::QuickGelu>;
template class Operator<::infini::ops::QuickGelu, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::RecurrentGatedDeltaRule>;
template class Operator<::infini::ops::RecurrentGatedDeltaRule, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::TopkSigmoid>;
template class Operator<::infini::ops::TopkSigmoid, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::TopkSoftmax>;
template class Operator<::infini::ops::TopkSoftmax, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::TransMatmulWeightNz>;
template class Operator<::infini::ops::TransMatmulWeightNz, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::W4MarlinGemm>;
template class Operator<::infini::ops::W4MarlinGemm, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::W4MarlinParameters>;
template class Operator<::infini::ops::W4MarlinParameters, Device::Type::kAscend, 0>;
template class Operator<::infini::ops::W4MarlinRepack>;
template class Operator<::infini::ops::W4MarlinRepack, Device::Type::kAscend, 0>;
}  // namespace infini::ops
