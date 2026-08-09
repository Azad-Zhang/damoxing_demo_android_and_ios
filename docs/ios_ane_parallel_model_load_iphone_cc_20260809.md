# iOS Core ML 并行冷加载实验（iPhone CC）

## 结论

**不采用并行加载方案。**

在 iPhone 12 Pro（A14）上，将 4-bit Encoder 与其余三个 Core ML 模型分成两条受控加载通道，并没有缩短冷启动。Core ML/ANE 的设备侧加载和特化出现资源争用，模型加载、总提取时间和平均内存压力均发生退化。

已经验证的 4-bit 顺序加载版本继续保留在 `codex/ios-ane-4bit-quantized`；本实验只保存在 `codex/ios-ane-parallel-load`，不应合入量化发布分支。

## 实验设计

为避免四个模型同时加载造成过高峰值，实验只使用两条并发通道：

1. 通道 A：单独加载 298.958 MiB 的 4-bit Encoder。
2. 通道 B：依次加载 Preprocessor、Decoder、Joint。

两条通道完成后再创建 `AsrManager`。模型仍使用：

- Encoder、Decoder、Joint：`cpuAndNeuralEngine`
- Preprocessor：`cpuOnly`
- 20 秒主窗口 + 2 秒左重叠
- iOS 18 grouped-channel 4-bit Encoder，group size 8

## 真机结果

设备与输入：

- iPhone CC / iPhone 12 Pro / A14
- iOS 18.7.8（22H352）
- 音频长度：689.284 秒
- 模型：331,742,865 bytes / 316.375 MiB

| 指标 | 4-bit 顺序加载 | 4-bit 两路并行 | 变化 |
|---|---:|---:|---:|
| 模型加载 | 47.833 s | 48.809 s | +2.04% |
| 首窗出现 | 48.365 s | 49.329 s | +1.99% |
| 平均窗口处理 | 385 ms | 423 ms | +9.87% |
| 总推理时间 | 61.545 s | 63.855 s | +3.75% |
| 总提取时间 | 61.632 s | 63.943 s | +3.75% |
| 峰值 RSS | 471,859,200 B / 450.00 MiB | 474,955,776 B / 452.95 MiB | +0.66% |
| 平均 RSS | 390,893,568 B / 372.78 MiB | 406,394,176 B / 387.57 MiB | +3.97% |
| WER | 4.1430% | 4.1430% | 不变 |

并行加载分项：

| 组件 | 加载耗时 |
|---|---:|
| Preprocessor | 71 ms |
| Encoder | 48,733 ms |
| Decoder | 48,685 ms |
| Joint | 48 ms |
| 两路总墙钟时间 | 48,809 ms |

Encoder 与 Decoder 在并行时几乎同时占满整个 48 秒加载区间。Decoder 文件本身只有约 13.8 MiB，不应独立消耗 48 秒，因此可以判断两条加载任务在 Core ML/ANE 特化阶段发生了锁等待或硬件资源争用，而不是获得真正并行。

## 内存判定

峰值 RSS 仅增加约 2.95 MiB，但平均 RSS 增加约 14.79 MiB。虽然没有出现四路并行可能造成的巨大峰值，但并行方案在没有速度收益的情况下仍增加了内存压力，因此没有保留价值。

## 后续建议

当前 0.6B 4-bit 模型的冷启动主要由 Encoder 单体的 Core ML/ANE 特化决定，加载其他小模型并不是主要瓶颈。要继续真正降低冷启动，应优先测试：

- 更简单的量化图，例如 group size 16，并重新检查 WER、窗口速度和模型体积；
- 6-bit 版本作为冷启动优先通道；
- 更小的 110M 模型，并重新验证 WER 是否仍低于 5%。

单纯增加 Core ML 模型加载并发度不再继续尝试。

原始数据：`benchmark_results/ios_ane_iphone_cc_4bit_parallel_load/`

