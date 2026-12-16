# Ascend 适配修改说明（InfiniOps）

- 分支：`cici/videonsa-ascend`
- 基线：`a95428f`
- 作者：`cici <2408761464@qq.com>`
- 日期：2026-12-16

## 1. 修改范围

本仓库的修改为 InfiniLM 的 Mamba/VideoNSA Ascend 适配提供算子与 ACLNN/CANN 支持，主要包括：

- Ascend 自定义算子 kernel：
  - `causal_conv1d_fused`
  - `mamba_scan_decode` / `mamba_scan_prefill`
  - `mamba_selective_scan`
  - `nsa_compress`（`nsa_compress_paged_cache`）
  - `nsa_paged_attention`
- 对应 kernel/接口实现：
  - `src/base/causal_conv1d.h`
  - `src/base/flash_attn_varlen_func.h`
  - `src/base/mamba_selective_scan.h`
  - `src/base/nsa_compress_paged_cache.h`
  - `src/base/nsa_paged_attention.h`
  - `src/native/ascend/ops/*/kernel.h`（causal_conv1d、layer_norm、mamba_selective_scan、mrope、nsa_compress_paged_cache、nsa_paged_attention、flash_attn_varlen_func）
  - `src/operator.h`
- ACL 基础设施：
  - `src/ascend_acl_bootstrap.cc`
  - `scripts/generate_wrappers.py`
  - `src/native/ascend/custom/CMakeLists.txt`

## 2. 用途

- Mamba：减少逐 token 的 Python/小算子开销，提供 Ascend 融合 conv/scan 路径。
- VideoNSA/NSA：为 paged cache、压缩和 paged attention 提供 Ascend 侧支持。
- Mamba 的完整适配保留；本轮按用户要求不继续优化 Mamba 性能。

## 3. 测试

- 本仓库作为 InfiniOps 库被 InfiniLM 使用；本轮 VideoNSA 的 InfiniLM 测试通过后即验证了相关构建链路。
- 说明：`third_party/ops-transformer` 子模块指针未包含在本提交中。
