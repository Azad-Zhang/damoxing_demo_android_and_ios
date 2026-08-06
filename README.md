# Parakeet TDT MediaTek Hybrid mobile ASR benchmark

独立 Flutter 基准应用，固定使用：

- `assets/benchmark/input_16k_mono.wav`
- Android：`NVIDIA Parakeet TDT 0.6B v2` + MediaTek Neuron NPU / Mali Vulkan Hybrid INT8
- 当前真机部署模型约 617 MiB（后续目标压缩到 300–450 MiB）
- 固定 20 秒窗口、TDT 原生词级时间戳、跨窗口边界修复和最终上屏分段规则

运行：

```sh
export CRISPASR_SOURCE_ROOT=/absolute/path/to/CrispASR-0.8.25
flutter run
```

Android 默认主链直接调用 Parakeet TDT MediaTek Hybrid 原生流式入口。24 层 encoder 的 FC 走 Neuron NPU，其余算子走 Mali Vulkan，embedding 允许 CPU direct lookup，但禁止整图 CPU fallback。689.284 秒样本拆为 35 个 20 秒窗口，末窗自动补静音，每窗完成后立即增量上屏。

窗口边界合并和最终上屏采用 Fluency 2026-08-05 最新规则，并保留 Parakeet TDT 原生词级时间戳。已有 Hybrid 真机基线 WER 为 3.45%；当前正在验证降低 NPU 常驻层数后的冷启动、完整推理时间和稳定性。

每次测试会显示耗时、WER、实时速度、词数、RSS 和计算后端，并保存原始 ASR JSON 与最终上屏 JSON。
