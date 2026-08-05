# Parakeet mobile ASR benchmark

独立 Flutter 基准应用，固定使用：

- `assets/benchmark/input_16k_mono.wav`
- Android：QNN mixed FFN-W4 / W8、A16 context，强制 Qualcomm HTP v73
- iOS：保留原 `NVIDIA-Parakeet-TDT-0.6B-v2-Q4_K`（INT4）CPU 路径
- 固定 20 秒窗口、跨窗口边界修复和最终上屏分段规则

运行：

```sh
flutter run
```

Android 不再打包旧 GGUF、CrispASR 或 Vulkan 推理库。APK 只包含 QNN/HTP runtime；约 423MiB 的已转换 context 部署到应用内部 `files/qnn_models/parakeet-tdt-0.6b-v2/`，不进入 APK。没有 context、QNN runtime 或可用 HTP 时直接报错，不允许 CPU/Vulkan 推理回退。iOS 不参与这次修改。

Android context 来自 Hugging Face 公开免登录仓库 `istupakov/parakeet-tdt-0.6b-v2-onnx`。已用 release APK 复测 Xiaomi 2211133C / SM8550：689.284 秒音频 38.814 秒完成，原生 QNN 38.523 秒，RTF 0.0563，WER 4.19%，`htpBackendConfirmed=true` 且 `cpuFallbackExcluded=true`。Flutter 日志中的 Vulkan 仅用于 Impeller 界面渲染。

每次测试会显示耗时、WER、实时速度、词数、RSS 和计算后端，并保存原始 ASR JSON 与最终上屏 JSON。
