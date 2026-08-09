# iOS Core ML / Apple Neural Engine 真机测试报告

测试日期：2026-08-09  
代码分支：`codex/ios-ane-high-performance`  
设备：iPhone 16 Pro（iPhone17,1 / D93AP）  
系统：iOS 18.5（22F76）  
测试音频：689.284 秒，16 kHz、单声道、PCM16

## 结论

- 采用固定 20 秒主窗口，每个非首窗口向左读取 2 秒重叠音频。
- 2 秒重叠只作为声学上下文参与 Core ML 推理；提交结果时丢弃主窗口起点以前的 token，避免边界重复。
- WER 为 **4.0122%**，低于 5% 目标。
- Core ML 模型完整落盘大小为 **464,413,247 bytes（464.4 MB / 442.9 MiB）**。
- Release `Runner.app` 本体为 **59,784 KiB（58.4 MiB）**；模型未打入 `.app`，包内模型占用为 **0 MiB**，部署后在 App 数据容器中占 **442.9 MiB**。
- 热模型状态下，首个窗口 302 ms，总提取 7.842 s，平均窗口间隔 218.44 ms。

## 加速路径与算法

模型使用 `FluidInference/parakeet-tdt-0.6b-v2-coreml`，运行时为 FluidAudio 0.15.5：

| 模块 | Core ML compute units |
|---|---|
| Preprocessor | `cpuOnly` |
| Encoder | `cpuAndNeuralEngine` |
| Decoder | `cpuAndNeuralEngine` |
| JointDecision | `cpuAndNeuralEngine` |

GPU 被排除。预处理器固定使用 CPU；Encoder、Decoder 和 JointDecision 允许 Core ML 调度到 Apple Neural Engine，并允许不受 ANE 支持的算子回落到 CPU。因此本报告称为“ANE 主干 + CPU 前处理”，不称为纯 ANE。

窗口处理流程：

1. 将 689.284 秒音频按 20 秒主窗口划分，共 35 个窗口。
2. 第一个窗口读取 0–20 秒；后续窗口读取“主窗口起点前 2 秒”至主窗口终点，例如第二个窗口读取 18–40 秒。
3. 每个窗口独立初始化 TDT decoder state，避免跨窗口状态污染。
4. 2 秒左重叠参与完整声学推理。
5. 除首窗口外，仅提交时间戳大于等于主窗口起点的 token；重叠区结果不重复写入最终字幕。
6. Dart 层重建单词时间线、字幕段和 WER。

## 真机结果

### 冷启动（进程首次加载 Core ML 模型）

| 指标 | 实测值 |
|---|---:|
| Core ML 模型加载 | 15.980 s |
| 首个窗口出现 | 16.345 s |
| 平均窗口解码 | 204 ms |
| 平均窗口间隔 | 204.50 ms |
| 总推理时间 | 23.342 s |
| 总提取时间 | 23.429 s |
| 处理速度 | 约 29.53× 实时 |
| 峰值 RSS | 556,253,184 bytes（530.48 MiB） |
| 平均 RSS | 386,526,412 bytes（368.62 MiB） |
| 相对基线峰值增量 | 497,401,856 bytes（474.36 MiB） |

### 热启动（同一进程复用已加载模型）

| 指标 | 实测值 |
|---|---:|
| 首个窗口出现 | 302 ms |
| 平均窗口解码 | 217 ms |
| 平均窗口间隔 | 218.44 ms |
| 总推理时间 | 7.771 s |
| 总提取时间 | 7.842 s |
| 处理速度 | 约 88.70× 实时 |
| 峰值 RSS | 263,110,656 bytes（250.92 MiB） |
| 平均 RSS | 246,954,260 bytes（235.51 MiB） |
| 相对基线峰值增量 | 52,461,568 bytes（50.03 MiB） |

### 识别质量

| 指标 | 实测值 |
|---|---:|
| WER | **4.0122%** |
| 参考词数 | 2,293 |
| 候选词数 | 2,292 |
| 单词错误数 | 92 |

## 模型与安装占用

| 项目 | 实测占用 |
|---|---:|
| Preprocessor | 329,757 bytes（0.31 MiB） |
| Encoder | 446,150,623 bytes（425.48 MiB） |
| Decoder | 14,447,282 bytes（13.78 MiB） |
| JointDecision | 3,466,823 bytes（3.31 MiB） |
| Vocabulary | 18,762 bytes（0.02 MiB） |
| 模型目录合计 | 464,413,247 bytes（442.9 MiB） |
| Release `Runner.app` | 59,784 KiB（58.4 MiB） |
| `.app` 内模型占用 | 0 MiB |
| App 本体 + 容器模型 | 约 501.3 MiB，不含测试音频和输出文件 |

本分支采用“应用包与模型分离”的部署方式，因此商店包/安装包不会直接增加 442.9 MiB；模型由部署流程放入 App 的 `Library/Application Support/FluidAudio/Models/parakeet-tdt-0.6b-v2`。

## 原始数据

- 冷启动：`benchmark_results/ios_ane_iphone16pro_cold/benchmark_summary.json`
- 热启动：`benchmark_results/ios_ane_iphone16pro_warm/benchmark_summary.json`
- 两个目录均包含完整窗口数据、token 时间戳、字幕、WER、内存采样和最终文本。
