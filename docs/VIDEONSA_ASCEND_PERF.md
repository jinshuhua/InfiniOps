# 测试性能说明（InfiniOps）

- 分支：`cici/videonsa-ascend`
- 测试日期：2026-12-16
- 环境：240 宿主机，容器 `infinilmrc1`，InfiniLM 使用本仓库安装的 InfiniOps 库
- 测试方式：无 profiler、单轮、VideoNSA 真 NSA；详见相邻仓库 `InfiniLM` 的 `VIDEONSA_ASCEND_PERF.md`

## 1. 关联测试结果

以下 InfiniLM 结果使用当前 InfiniOps 构建/安装环境：

| case | 并发 | 输入/输出 | prompts | InfiniLM E2E (ms) | vLLM E2E (ms) | InfiniLM/vLLM |
|---|---:|---|---:|---:|---:|---:|
| case1 | 4 | 1280/1280 | 16 | 23,847.89 | 40,762.40 | 0.5850 |
| case2 | 4 | 4608/4608 | 16 | 99,701.32 | 151,439.62 | 0.6584 |
| case3 | 16 | 192/192 | 64 | 5,297.99 | 6,961.12 | 0.7611 |
| case4 | 16 | 1280/1280 | 16 | 37,135.37 | 51,723.29 | 0.7180 |

InfiniOps 仓库本身不单独产生端到端性能数据；上述结果用于验证本仓库 Ascend 算子与 InfiniLM 适配组合后的性能。

## 2. 结论

- InfiniOps 当前构建可用于 InfiniLM 的 VideoNSA 真 NSA 路径。
- 本轮未执行 5 case × 3 轮中位数验收；上表均为单轮结果。
- Mamba 性能本轮不优化。
