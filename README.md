# Parakeet INT4 benchmark

独立 Flutter 基准应用，固定使用：

- `assets/benchmark/input_16k_mono.wav`
- `NVIDIA-Parakeet-TDT-0.6B-v2-Q4_K`（INT4）
- Fluency 的 `20s + 2s` 窗口、跨窗口合并和最终上屏分段规则

运行：

```sh
flutter run
```

每次测试会显示耗时、WER、实时速度、词数、RSS、线程/CPU 指标，并保存原始 ASR JSON 与最终上屏 JSON。
