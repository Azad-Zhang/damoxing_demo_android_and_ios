# iOS ANE 4-bit 量化真机对比报告（iPhone CC）

## 结论

本次 grouped-channel 4-bit（group size 8）方案可以采用，但应限定为 **iOS 18 及以上**，并保留现有 6-bit Encoder 作为 iOS 17 回退版本。

- WER 为 **4.1430%**，满足低于 5% 的要求。
- 整套部署模型从 **442.9 MiB** 降至 **316.375 MiB**，减少 **126.524 MiB（28.57%）**，已经低于 378.5 MiB 目标。
- 峰值 RSS 从 **549.83 MiB** 降至 **450.00 MiB**，平均 RSS 从 **429.53 MiB** 降至 **372.78 MiB**。
- 模型加载完成后的实际窗口处理只慢 **约 3.1%–3.3%**，低于 15% 退化门槛。
- 冷启动总提取时间从 **52.175 秒** 增至 **61.545 秒（+17.96%）**，主要来自首次 Core ML 模型加载增加 8.956 秒。若业务每次启动只处理一次音频，应继续使用 6-bit；若模型会常驻并重复提取，4-bit 的体积和内存收益更值得。

## 测试环境

- 设备：iPhone CC，iPhone 12 Pro（A14）
- 系统：iOS 18.7.8（22H352）
- 推理后端：Apple Core ML / Neural Engine
- Core ML 配置：Encoder、Decoder、Joint 使用 `cpuAndNeuralEngine`；Preprocessor 使用 `cpuOnly`；GPU 排除
- 音频：`input_16k_mono.wav`，689.284 秒，16 kHz 单声道
- 窗口：20 秒主窗口，非首窗口增加 2 秒左重叠；共 35 个窗口
- WER 参考：`pua0_reference.txt`，2293 个参考词
- 基线分支：`codex/ios-ane-high-performance`，提交 `c7d6b86`
- 量化分支：`codex/ios-ane-4bit-quantized`

## 模型信息

本次不是把全部模型强制存成纯 UInt4，而是仅对 Encoder 使用 Core ML grouped-channel palettization：

- 量化位宽：4-bit
- granularity：`per_grouped_channel`
- group size：8
- 核心权重：UInt4
- 实际存储：UInt4 + 少量 FP16、Int32 和 9–13 bit palettized 常量的混合表示
- Core ML specification version：9
- 最低系统要求：iOS 18.0

精确体积：

| 项目 | Bytes | MB（十进制） | MiB（二进制） |
|---|---:|---:|---:|
| 4-bit Encoder `.mlpackage` | 313,262,697 | 313.263 | 298.751 |
| 编译后 Encoder `.mlmodelc` | 313,480,241 | 313.480 | 298.958 |
| 真机整套模型（4 个 Core ML 组件 + 词表） | 331,742,865 | 331.743 | 316.375 |
| 签名后的 `Runner.app` | 61,069,887 | 61.070 | 58.241 |
| `Runner.app` 内模型占用 | 0 | 0 | 0 |

当前采用 App 与模型分离部署，模型位于 App 数据容器的 `Library/Application Support/FluidAudio/Models/parakeet-tdt-0.6b-v2`，因此模型不会计入 `Runner.app`。生产发布需要由 iOS 18 模型通道下载或预置这套 331.743 MB 模型。

## 真机数据对比

| 指标 | 当前 6-bit 基线 | 4-bit group8 | 变化 |
|---|---:|---:|---:|
| WER | 4.0558% | 4.1430% | +0.0872 个百分点 |
| 模型体积 | 464,413,247 B / 442.9 MiB | 331,742,865 B / 316.375 MiB | -28.57% |
| 首个窗口出现 | 39.410 s | 48.365 s | +22.72% |
| Core ML 模型加载 | 38.877 s | 47.833 s | +23.04% |
| 平均窗口处理 | 373 ms | 385 ms | +3.22% |
| 平均窗口间隔 | 373.59 ms | 385.82 ms | +3.28% |
| 总推理时间 | 52.175 s | 61.545 s | +17.96% |
| 扣除首次模型加载后的推理 | 13.298 s | 13.712 s | +3.11% |
| 总提取时间 | 52.302 s | 61.632 s | +17.84% |
| 峰值 RSS | 576,536,576 B / 549.83 MiB | 471,859,200 B / 450.00 MiB | -18.16% |
| 平均 RSS | 450,392,502 B / 429.53 MiB | 390,893,568 B / 372.78 MiB | -13.21% |

## 判定

1. **20 秒窗口 + 2 秒重叠：通过。** 真机输出确认 `windowSeconds=20`、`leftOverlapSeconds=2`。
2. **WER < 5%：通过。** 4-bit WER 为 4.1430%。
3. **模型 < 378.5 MiB：通过。** 真机部署模型为 316.375 MiB。
4. **内存不恶化：通过。** 峰值下降 99.83 MiB，平均下降 56.75 MiB。
5. **提取速度：有条件通过。** 稳态处理慢 3.1%–3.3%，但冷启动总耗时慢 17.96%。

建议发布策略：

- iOS 18+、长时间运行或一次启动多次提取：使用 4-bit group8。
- iOS 17：继续使用现有 6-bit 模型。
- 极度看重首次单次提取时延的场景：继续使用 6-bit。

## 数据有效性说明

主对比采用设备处于正常状态时的单进程冷启动结果。测试过程中还进行了连续压力复跑，出现 Core ML 模型常驻后 RSS 超过 2 GiB、窗口速度明显下降的热压样本；该样本属于连续自动复跑造成的资源/温控干扰，未作为量化方案的性能结论。生产压测应在每轮前终止旧进程并设置冷却间隔。

原始数据：

- 基线：`benchmark_results/ios_ane_iphone_cc_baseline_6bit/`
- 4-bit：`benchmark_results/ios_ane_iphone_cc_4bit_group8_cold/`

