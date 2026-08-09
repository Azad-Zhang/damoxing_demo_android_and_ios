# HarmonyOS Parakeet 阶段 1 repack 验证报告

日期：2026-08-09
设备：CHZ-AL00（ARM64 NEON/dotprod，4 线程，未检测到 i8mm）

## 结论

`CPU_REPACK` 已确认真实生效，并带来约 **1.33×** 的窗口推理加速；但前四窗平均仍为 **4604 ms**，未达到 Gate 1 的 **≤3600 ms**。

因此阶段 1 **未通过**。按执行方案的止损规则，本轮停止扩大改动范围，不运行 689.284 秒完整 WER，也不继续阶段 2/3。

## 验证策略

采用短路验证，不再对每个候选方案执行完整音频：

1. 复用刚完成的 `repack=0, mmap=0` 四窗基线。
2. `repack=1, mmap=0` 只观察模型加载和前四窗。
3. 先验证 repack 直接证据，再按 3600 ms 门槛决定是否跑完整 WER。

## 实现范围

- 环境开关：`CRISPASR_PARAKEET_REPACK=0/1`，默认关闭。
- 只处理 encoder 中通过 `ggml_backend_dev_supports_op()` 探测的严格 2D linear 权重。
- 使用 CPU registry 暴露的 `CPU_REPACK` extra buffer type。
- 从原 GGUF tensor 读取原始量化字节，通过目标 tensor 的 `set_tensor` 触发重排。
- 在绑定 `model.enc` 前更新 `model.tensors` 指针。
- repack context/buffer 由 `parakeet_model` 持有并在 `parakeet_free()` 释放。
- 默认启用 fused QKV 时不重复 repack q/k/v 原始权重：fuse 逻辑需要读取原始 tensor，而 `CPU_REPACK` buffer 是 write-only；且原始 q/k/v 会被 fused tensor 替代。

实际覆盖每层 6 个权重，共 24 层：

- `ff1.linear1.weight`
- `ff1.linear2.weight`
- `ff2.linear1.weight`
- `ff2.linear2.weight`
- `attn.out.weight`
- `attn.pos.weight`

## repack 生效证据

满足执行方案要求的三类证据中的两类。

### 1. ELF 导入符号

新 `libcrispasr.so` 的 ELF 动态符号表包含：

```text
ggml_backend_alloc_ctx_tensors_from_buft
ggml_backend_reg_get_proc_address
ggml_backend_dev_supports_op
ggml_backend_buft_name
```

### 2. 运行时 buffer 统计

设备落盘诊断：

```text
parakeet_repack: buffer=CPU_REPACK tensors=144/725 bytes=254803968/396874800 fused_qkv=1
parakeet_load: model_ms=987.46 mmap=0
```

覆盖率：

- tensor 数：144 / 725 = **19.86%**
- 权重字节：254,803,968 / 396,874,800 = **64.20%**
- buffer 名称：**CPU_REPACK**

## 短探针性能

### repack=0 基线（mmap=0）

窗口耗时：6043、6327、6114、5999 ms

前四窗平均：**6120.75 ms**
模型加载：**597.08 ms**

### repack=1（mmap=0）

两次短探针前四窗：

| 探针 | 窗口 1 | 窗口 2 | 窗口 3 | 窗口 4 | 平均 |
|---|---:|---:|---:|---:|---:|
| run 1 | 4617 | 4749 | 4493 | 4458 | 4579.25 ms |
| run 2 | 4331 | 4842 | 4890 | 4452 | 4628.75 ms |
| 合并 | | | | | **4604.00 ms** |

相对基线：

- 加速：6120.75 / 4604.00 = **1.33×**
- 耗时下降：**24.78%**
- 距离 Gate：仍比 3600 ms 慢约 **1004 ms（27.9%）**

模型加载从 597.08 ms 增至 987.46 ms，增加 **390.38 ms**。短探针 RSS 约 **1.18–1.20 GB**。

## Gate 1 判定

| 判定项 | 结果 | 状态 |
|---|---:|---|
| repack 至少两类直接证据 | ELF 符号 + CPU_REPACK buffer 统计 | 通过 |
| 平均单窗 ≤3600 ms | 4604 ms | **失败** |
| 完整 WER ≤4.6% | 未运行 | 按止损规则跳过 |
| 4 线程 vs 1 线程 | 未继续 | Gate 已失败，不扩大验证成本 |
| 峰值 RSS | 约 1.18–1.20 GB | 已记录 |
| 模型加载耗时 | 987.46 ms | 已记录 |

## 最终判定

阶段 0 的核心假设只被部分验证：未 repack 的 Q4_K 路径确实损失明显，覆盖 64.2% 权重后可获得约 1.33× 加速；但收益不足以达到阶段 1 的 1.6× 门槛。

按方案原文：当 repack 已确认生效但单窗仍大于 3600 ms，应停止并报告覆盖率与阶段 0 算子分解。本报告完成该止损点，不用完整音频重复确认已知失败。

## 原始证据

- `benchmark_comparison/harmony_chz_al00_parakeet_stage1_repack_probe_20260809/parakeet_stage1_repack_diagnostics.log`
- `benchmark_comparison/harmony_chz_al00_parakeet_stage1_repack_probe_20260809/repack_run1_hilog.log`
- `benchmark_comparison/harmony_chz_al00_parakeet_stage1_repack_probe_20260809/repack_run1_hilog_all.log`
