# Core ML / ANE 冷加载耗时调查报告

版本：v1.0  
日期：2026-08-09  
设备重点：iPhone CC / iPhone 12 Pro / A14 / iOS 18.7.8  
目的：汇总当前 Core ML 冷加载问题、已完成尝试和真机证据，供外部同事协助定位与提出优化方案。

## 一、执行结论

当前 iPhone 12 Pro 上首个窗口约 48 秒，并不是 20 秒音频窗口推理慢，也不是网络下载慢。模型已经提前放入 App 数据容器，计时期间没有下载。

- 4-bit 顺序加载的首窗出现时间：48.365 秒。
- 其中 Core ML 模型加载：47.833 秒，占首窗等待的 98.9%。
- 扣除模型加载后，读取 WAV 和完成首窗推理合计约 0.532 秒。
- 后续 34 个窗口平均约 0.385 秒。

因此，问题应定义为：**iOS 18 / A14 上，约 299 MiB 的 grouped-channel 4-bit Core ML Encoder 在 `MLModel(contentsOf:configuration:)` 阶段产生约 48 秒的冷加载和 ANE 特化耗时。**

已尝试两路并行加载，结果没有加速，反而使模型加载增加至 48.809 秒、平均 RSS 增加约 14.79 MiB。该方案已否决。

## 二、测试边界

### 2.1 硬件与系统

| 项目 | iPhone CC | 对照设备 |
|---|---|---|
| 设备 | iPhone 12 Pro | iPhone 16 Pro |
| SoC | A14 | A18 Pro |
| 系统 | iOS 18.7.8（22H352） | iOS 18.5（22F76） |
| 推理配置 | CPU + Neural Engine | CPU + Neural Engine |

### 2.2 模型和推理链路

- 模型：NVIDIA Parakeet TDT 0.6B v2 / FluidAudio 0.15.5。
- Preprocessor：`cpuOnly`。
- Encoder、Decoder、JointDecision：`cpuAndNeuralEngine`。
- GPU 排除；不支持的 ANE 算子可由 Core ML 回落到 CPU。
- 音频：689.284 秒、16 kHz、单声道、PCM16。
- 分窗：20 秒主窗口，非首窗口增加 2 秒左重叠，共 35 个窗口。
- 模型以编译后的 `.mlmodelc` 形式提前放入 App 数据容器。
- App 与模型分离，`.app` 内模型占用为 0。

### 2.3 明确不包含的耗时

本轮测试没有包含网络下载。模型路径为：

`Library/Application Support/FluidAudio/Models/parakeet-tdt-0.6b-v2`

如果生产环境首次使用还需要下载 331.743 MB 模型，则用户实际等待为：

`网络下载时间 + Core ML 冷加载时间 + 首窗推理时间`

## 三、当前加载流程

当前顺序加载流程由 FluidAudio 的 `AsrModels.downloadAndLoad` 完成。在缓存文件完整时，下载步骤会跳过，随后依次执行模型校验和 `MLModel` 加载：

```text
App 启动
  -> 检查本地模型文件
  -> 加载 Preprocessor（CPU）
  -> 加载 Encoder（CPU + ANE）
  -> 加载 Decoder（CPU + ANE）
  -> 加载 JointDecision（CPU + ANE）
  -> 创建 AsrManager
  -> 读取 WAV
  -> 推理第一个 20 秒窗口
```

首窗计时从调用 `loadManagerIfNeeded()` 之前开始，所以“首窗出现”包含完整模型冷加载。模型已在同一进程中加载后，`AsrManager` 会被复用，不再重复加载。

## 四、真机数据

### 4.1 iPhone 12 Pro / A14 主对比

| 指标 | 6-bit 顺序加载 | 4-bit group8 顺序加载 | 4-bit 两路并行 |
|---|---:|---:|---:|
| 模型大小 | 442.9 MiB | 316.375 MiB | 316.375 MiB |
| Core ML 加载 | 38.877 s | 47.833 s | 48.809 s |
| 首窗出现 | 39.410 s | 48.365 s | 49.329 s |
| 扣除加载后的首窗阶段 | 0.533 s | 0.532 s | 0.520 s |
| 平均窗口处理 | 373 ms | 385 ms | 423 ms |
| 总提取时间 | 52.302 s | 61.632 s | 63.943 s |
| 峰值 RSS | 549.83 MiB | 450.00 MiB | 452.95 MiB |
| 平均 RSS | 429.53 MiB | 372.78 MiB | 387.57 MiB |
| WER | 4.0558% | 4.1430% | 4.1430% |

关键观察：

1. 4-bit 模型比 6-bit 小 28.57%，但冷加载反而慢 23.04%。瓶颈不是简单的磁盘读取字节数。
2. 4-bit 的稳态窗口只比 6-bit 慢约 3.2%，说明推理执行本身正常。
3. 4-bit 峰值和平均 RSS 均低于 6-bit，量化对运行内存有效。
4. 并行加载没有收益，且使窗口速度和平均内存继续恶化。

### 4.2 芯片代际对照

同一 6-bit 模型在 iPhone 16 Pro / A18 Pro 上冷加载为 15.980 秒，在 iPhone 12 Pro / A14 上为 38.877 秒：

| 指标 | A14 / iPhone 12 Pro | A18 Pro / iPhone 16 Pro |
|---|---:|---:|
| 6-bit 冷加载 | 38.877 s | 15.980 s |
| 冷启动首窗 | 39.410 s | 16.345 s |
| 热状态首窗 | 未采用压力复跑数据 | 0.302 s |
| 平均窗口处理 | 373 ms | 204 ms（冷）/ 217 ms（热） |

这说明 Core ML 冷加载对 SoC 代际非常敏感；A14 上的设备侧编译、特化或内存准备可能是主要限制。

## 五、量化方案尝试

### 5.1 已采用候选：grouped-channel 4-bit / group size 8

- Encoder `.mlpackage`：313,262,697 bytes。
- 编译后 Encoder `.mlmodelc`：313,480,241 bytes / 298.958 MiB。
- 整套真机模型：331,742,865 bytes / 316.375 MiB。
- Core ML specification version：9，最低 iOS 18。
- 实际存储为 UInt4 + 少量 FP16、Int32 和 9-13 bit palettized 常量的混合表示，不是所有内容均为纯 UInt4。
- 真机 WER：4.1430%，满足低于 5% 的要求。

### 5.2 已淘汰的量化候选

| 候选 | 结果 | 淘汰原因 |
|---|---|---|
| 全张量 4-bit | 归一化 L2 误差约 0.612 | 精度风险明显 |
| grouped-channel 4-bit / group32 | L2 约 0.368 | Mac 侧推理慢约 18% |
| group32 + per-channel scale | 895,768,464 bytes | 体积超过目标 |
| grouped-channel 4-bit / group8 | L2 约 0.369，Mac 速度比约 0.986 | 进入真机验证并通过 WER、体积、内存要求 |

## 六、并行加载尝试

### 6.1 实现方式

考虑到四路同时加载可能造成过高内存峰值，本次只使用两条受控通道：

```text
通道 A：Encoder
通道 B：Preprocessor -> Decoder -> JointDecision
                    两条完成后 -> AsrManager
```

两条通道均使用与顺序版本相同的模型文件和 compute units。

### 6.2 分项耗时

| 组件 | 并行实验加载耗时 |
|---|---:|
| Preprocessor | 71 ms |
| Encoder | 48,733 ms |
| Decoder | 48,685 ms |
| JointDecision | 48 ms |
| 两路墙钟时间 | 48,809 ms |

Decoder 文件约 13.78 MiB，却在与 Encoder 并行时等待约 48.7 秒。这强烈表明 Core ML 的 ANE 模型加载/特化存在全局串行阶段、编译服务锁或共享硬件资源争用，而不是两个模型获得独立并行编译能力。

### 6.3 内存变化

- 峰值 RSS：450.00 MiB -> 452.95 MiB，增加约 2.95 MiB。
- 平均 RSS：372.78 MiB -> 387.57 MiB，增加约 14.79 MiB。
- 没有出现四路并发可能导致的巨大峰值，但在没有速度收益时，任何内存增加都没有保留价值。

结论：**并行加载方案不采用，也不建议继续增加并发度。**

## 七、当前推断

以下属于基于实测现象的工程推断，尚未通过 Apple 内部工具或官方资料确认：

1. **4-bit palettized 图的设备侧特化成本高。** 模型虽然更小，但 group8 引入了更多量化表、常量和解码/反量化图结构，可能增加 ANE 程序生成时间。
2. **`.mlmodelc` 仍不是最终设备专用 ANE 可执行文件。** 即使已经通过 `coremlc` 编译，首次 `MLModel` 加载仍可能生成或特化面向 A14 的执行计划。
3. **ANE 加载可能存在进程级或系统级串行资源。** Encoder 与 Decoder 并发后耗时几乎完全重叠，但没有缩短墙钟时间。
4. **Core ML 缓存复用有限。** 同进程复用已加载 `AsrManager` 可以消除等待，但新进程仍有明显加载成本。
5. **瓶颈不在音频窗口。** 首窗实际推理约 0.53 秒；48 秒几乎全部发生在模型初始化阶段。

## 八、希望协助确认的问题

请重点协助确认以下问题：

1. iOS 18 / A14 上，Core ML specification 9 的 grouped-channel UInt4 模型为何在 `MLModel(contentsOf:)` 阶段需要约 48 秒？
2. Palettized 权重是否会在加载阶段进行大规模展开、重排或重新编译？能否避免？
3. `.mlmodelc` 是否可以进一步生成或缓存设备型号专用的 ANE 特化产物，并在 App 重启后复用？
4. Encoder 和 Decoder 同时加载时，是否会被 Core ML 编译服务强制串行？是否存在推荐的模型加载顺序？
5. `MLModelConfiguration` 或 iOS 18 的 optimization hints 是否有偏向“快速加载”而非“快速预测”的配置？
6. group size 8 是否显著增加编译图复杂度？group16 能否在体积、WER、推理速度和加载时间之间取得更好平衡？
7. 是否有 Apple 推荐的 Instruments 模板或 signpost，可以把耗时进一步拆分为文件映射、模型解析、MIL 优化、ANE 编译和权重准备？

## 九、建议的下一轮实验

### P0：先定位 Encoder 单体耗时

1. 使用手工顺序加载，分别记录四个模型的独立 `MLModel` 加载时间。
2. 在完全冷进程、设备冷却后分别只加载 6-bit Encoder 和 4-bit Encoder。
3. 使用 `os_signpost` 配合 Instruments Core ML、System Trace 和 File Activity。
4. 每轮终止旧进程，并设置固定冷却时间，避免温控和模型常驻干扰。

### P1：测试更简单的量化图

1. 生成 grouped-channel 4-bit / group16。
2. 依次验证模型体积、Mac 数值误差、A14 冷加载、稳态窗口、RSS 和 WER。
3. 只有 WER < 5%、模型 < 378.5 MiB、峰值内存不恶化且稳态速度退化 < 15% 时才保留。

### P2：产品层备选

- 冷启动优先：使用当前 6-bit 模型，A14 冷加载约 38.9 秒。
- 体积和内存优先：使用 4-bit group8，并在 App 启动后后台预热、常驻模型。
- 必须实现 5 秒内真实冷启动：评估 110M 模型，并重新验证 WER。

## 十、代码与数据位置

| 内容 | 分支 / 路径 |
|---|---|
| 6-bit 基线 | `codex/ios-ane-high-performance` / `c7d6b86` |
| 4-bit group8 | `codex/ios-ane-4bit-quantized` / `d7f13b7` |
| 两路并行实验 | `codex/ios-ane-parallel-load` / `b897d65` |
| 6-bit A14 原始数据 | `benchmark_results/ios_ane_iphone_cc_baseline_6bit/` |
| 4-bit 顺序原始数据 | `benchmark_results/ios_ane_iphone_cc_4bit_group8_cold/` |
| 4-bit 并行原始数据 | `benchmark_results/ios_ane_iphone_cc_4bit_parallel_load/` |

当前发布建议仍为：iOS 18+ 可采用 4-bit group8，但通过后台预热降低用户感知等待；并行加载实验不合入发布分支。

