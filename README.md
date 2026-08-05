# Parakeet INT4 benchmark

独立 Flutter 基准应用，固定使用：

- `assets/benchmark/input_16k_mono.wav`
- `NVIDIA-Parakeet-TDT-0.6B-v2-Q4_K`（INT4）
- Fluency 的 `20s + 2s` 窗口、跨窗口合并和最终上屏分段规则

运行：

```sh
flutter run
```

Android 当前保存为通用 ARM64 Vulkan 测试基线：单独打包 Q3_K 模型，使用 CrispASR 0.8.25 Vulkan backend，并严格请求 Vulkan；没有可用 Vulkan 设备时初始化失败，不静默切换到 CPU。CPU backend 仅以 1 个 helper thread 保留，满足 ggml scheduler 的结构要求，不承担多线程加速。iOS 继续使用原 Q4_K 和 CPU 路径，不参与这次优化。

该基线用于在不同 Android GPU/驱动上验证兼容性，并不表示所有设备已经通过。`using preferred GPU backend: Vulkan...` 和 `parakeet: compute backend: Vulkan...` 只证明 Vulkan 初始化成功；只有首个识别窗口正常输出文本、进程无 `Compute pipeline creation failed`/shader link 错误，才能判定 GPU 推理成功。已知 Xiaomi 13（2211133C、Adreno 740、驱动 0676.67）会在 ggml 量化 matmul pipeline 创建阶段失败。

每次测试会显示耗时、WER、实时速度、词数、RSS 和计算后端，并保存原始 ASR JSON 与最终上屏 JSON。
