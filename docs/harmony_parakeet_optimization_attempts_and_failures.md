# HarmonyOS Parakeet 端侧推理优化尝试与失败复盘

更新时间：2026-08-06  
目标设备：HarmonyOS `CHZ-AL00`  
核心模型：`NVIDIA-Parakeet-TDT-0.6B-v2-Q4_K`，约 396.9 MB，INT4 Q4_K  
固定测试：689.284 秒、16 kHz 单声道英语音频，20 秒主窗口 + 2 秒左重叠

## 1. 当前结论

当前可用且质量合格的实现仍是 HarmonyOS ARM64 CPU 上运行 CrispASR/ggml Parakeet：

- 最终配置：4 线程、20 秒主窗口 + 2 秒左重叠、ARM64 NEON/dotprod、HarmonyOS QoS。
- 平均单窗口推理：`5.756 秒`。
- 首条字幕出现：`5.742 秒`。
- 全音频推理：`201.879 秒`，RTF `0.293`。
- 严格 WER：`4.49%`。
- 峰值 RSS：约 `1.02 GB`，相对基线增加约 `884.6 MB`。

这套实现的识别质量已经接近小米 Qualcomm QNN HTP 基线的 `4.19% WER`，但窗口延迟约为小米方案 `0.998 秒` 的 `5.8 倍`。若目标是单窗口低于 2 秒，当前还需要约 `65%` 的延迟下降，继续只调线程数、窗口重叠或 Dart 层逻辑基本不可能达到。

## 2. 实测结果总表

| 时间/方案 | 计算后端 | 窗口设置 | 平均窗口 | 首条出现 | WER | 判断 |
|---|---|---:|---:|---:|---:|---|
| Harmony FastConformer CTC | ARM64 CPU | 20s + 2s | 1.507s | — | 16.01% | 速度达标，质量被打回 |
| Parakeet 初始 Harmony 版 | CPU 1 线程 | 20s + 2s | 5.560s | 7.050s | 11.69% | 合并/记分逻辑有误，结果不可作为最终质量基线 |
| Parakeet 正确性修复版 | CPU 1 线程 | 20s + 2s | 5.669s | 5.761s | 4.49% | 质量合格，性能不合格 |
| Parakeet 时间优化试验 | CPU 4 线程 | 20s + 1s | 5.415s | 5.740s | 8.50% | 速度只改善约 6%，质量回退，被打回 |
| Parakeet 1 秒重叠修复版 | CPU 4 线程 | 20s + 1s | 5.571s | 5.817s | 4.40% | 质量合格，但不符合固定 2 秒左重叠口径，且性能仍不合格 |
| Parakeet 最终口径 | CPU 4 线程 | 20s + 2s | 5.756s | 5.742s | 4.49% | 当前最终结果；质量可用，交互延迟不行 |
| 小米 Parakeet 基线 | Qualcomm QNN HTP | 20s + 2s | 0.998s | — | 4.19% | 速度、质量双达标，是应追赶的硬件加速基线 |

注意：`11.69%` 和 `8.50%` 两个 WER 包含窗口提交、重复文本和词元处理问题，不能直接解释为模型本体精度下降；它们的意义是对应实现没有通过最终字幕验收。

## 3. 已尝试的方案

### 3.1 先换更小模型：FastConformer CTC Q4_K

尝试内容：

- 在 HarmonyOS ARM64 CPU 上换用约 70.3 MB 的 FastConformer CTC 114M Q4_K。
- 达到平均 `1.507 秒/窗口`，满足低于 2 秒的速度目标。

被打回原因：

- 严格 WER `16.01%`，明显差于 Parakeet/QNN 的 `4.19%` 基线。
- 输出全部小写、没有标点，最终字幕可读性明显不足。
- 虽然有 CTC 词级时间戳，但存在结尾越过音频长度的问题。
- 后处理只能修复标点、大小写和边界，无法把 16% WER 补到约 4% WER。

结论：这条路线证明“小模型 + CPU”可以达到速度，但不能满足当前质量要求。

### 3.2 保留 Parakeet，在 ARM64 CPU 上做底层优化

已实施内容：

- 使用 ARMv8.2/NEON/dotprod 编译 CrispASR/ggml。
- 将调用层配置的线程数真正传入 ggml CPU backend。
- 对 HarmonyOS 计算线程设置 `QOS_USER_INTERACTIVE`。
- 在 HarmonyOS 默认启用 Parakeet 支持的局部注意力：左上下文 32 帧、右上下文 0，构建带状注意力图，避免完整 `O(T²)` 注意力。
- 保留 GPU backend 不支持算子的 CPU fallback 能力。
- 将模型加载、窗口耗时、累计耗时、RSS、线程数和 provider 写入 benchmark 输出。

结果与失败原因：

- 1 线程正确性版本为 `5.669 秒/窗口`。
- 4 线程最终版本为 `5.756 秒/窗口`，反而慢约 `1.5%`。
- 说明当前主要算子没有从通用多线程获得有效扩展，线程同步、内存带宽、缓存压力或小任务调度开销抵消了并行收益。
- 即使局部注意力、dotprod 和 QoS 都生效，仍没有改变 5.5 秒左右的量级。
- 峰值 RSS 约 1 GB，也表明当前 encoder 图和中间张量对内存系统压力较大。

结论：通用 CPU 调参已经接近收益上限。除非继续写针对 Parakeet 核心算子的专用 NEON/汇编内核，单靠线程数、优先级和编译参数无法接近 2 秒。

### 3.3 调整窗口重叠和提交策略

已尝试内容：

- 将左重叠由 2 秒缩短到 1 秒。
- 修复非首窗口只提交主区域词元的规则，避免重复提交左重叠内容。
- 拆分 `plus25`、`a50-point` 一类黏连的字母数字词元。
- 增加窗口边界去重、标点边界和最终上屏合并测试。

结果与被打回原因：

- 未修复的“时间优化版”达到 `5.415 秒/窗口`，但 WER 上升到 `8.50%`，不能验收。
- 修复提交逻辑后，1 秒重叠版 WER 恢复到 `4.40%`，平均窗口回到 `5.571 秒`。
- 相比最终 2 秒重叠版只快约 `3.2%`，仍远高于 2 秒。
- 项目固定复现口径是“20 秒主窗口 + 2 秒左重叠”，1 秒版本不能直接替代最终基线。

结论：窗口工程可以修边界质量和节省几个百分点，但不能解决模型主干推理瓶颈。

### 3.4 只把 decoder/joint 转到 MindSpore Lite/NNRT

已留下的工程证据：

- 曾生成 `decoder_joint_fp32.ms`，大小约 35.8 MB。
- App 中加入 NNRT 设备枚举和原生探针入口。
- 当前该模型资产已从工作树删除，启动文案也明确写过“NNRT/NPU 仅完成设备枚举，未计入本轮性能结果”。

没有形成结果的原因：

- 5.5 秒瓶颈主要在 24 层 Conformer encoder；只迁移 decoder/joint 无法获得数量级收益。
- 没有保存 decoder/joint NNRT 端到端 benchmark，无法证明对总窗口耗时有实际改善。
- 当前最终 benchmark 的 provider 全部仍是 CPU，而不是 NNRT/NPU。

结论：只迁移小尾部不是正确的主攻方向，必须让 encoder 的大矩阵、卷积和注意力主体进入 NPU，或者进行有效的异构切分。

### 3.5 尝试把完整 Parakeet encoder 转到 CANN / MindSpore Lite / NNRT

已完成的技术探索：

- 将 encoder 固定为 20 秒输入：`audio_signal [1,128,2001]`、`length [1]`。
- 针对 OMG 6.0.1 修复动态整数宽度不一致的 `Less`。
- 针对 MindSpore Lite 2.10 修复 `Where` 条件广播。
- 针对设备侧 MindSpore Lite 2.3 改写 INT32→BOOL Cast，并移除 BOOL→BOOL 冗余 Cast。
- 针对 NNRT 不支持的 `LayerNormalization` 和 `Pad` 做等价静态图改写。
- 将 FP16 Conv、Sigmoid，以及实验性的常量权重 MatMul 改写为 FP32 路径。
- 将相对注意力的 Pad/Reshape/Slice shift 改成静态 `Gather`。
- 写了真实音频的 35 个 20 秒窗口校准集生成器，用于 DOPT INT8 校准。
- 写了 4-bit weight quant 配置、真实 FFN 投影量化探针和按连续 Conformer 层切块的模型提取工具。
- 写了 HarmonyOS 原生 `libparakeet_nnrt.so` 探针，覆盖 NPU 枚举、MINDIR/离线 OM 构建、输入输出张量、同步执行、CPU/NPU 混合构建和错误状态回传。

当前未跑通/被工具链打回的关键点：

1. **算子兼容性不闭合**：公开 NNRT 栈直接拒绝导出的 `LayerNormalization`、`Pad`，后续又暴露出 Cast、Where 广播、FP16 Conv/Sigmoid、相对位置 shift 等兼容问题。
2. **工具版本割裂**：转换侧同时涉及 OMG/DOPT 6.0.1、MindSpore Lite 2.10，而目标设备运行时又表现为 MindSpore Lite 2.3 约束；同一张图在不同阶段的支持集合不一致。
3. **量化路径不闭合**：Kirin full quantizer 接受 `FullConnection`，但 Parakeet 导出的是 rank-3 `MatMul`；因此才写了 MatMul→Reshape/Gemm/Reshape 探针。尚未形成全模型可验证的 INT8/INT4 NPU 产物。
4. **被迫 FP32 化会吞掉收益**：现有改写最多会触及 120 个 LayerNorm、77 个 Conv、96 个 Sigmoid、217 个常量权重 MatMul。若大范围回退到 FP32，模型大小、带宽和耗时可能失去 INT4 的优势。
5. **没有最终 encoder 加速模型**：当前工作树没有可交付的 `encoder*.ms` 或 `.om`，只有桥接库和转换/探针脚本。
6. **没有端到端 NPU 数据**：现存所有 Harmony Parakeet benchmark 都明确记录 `useGpu=false`、CPU provider，没有 NPU 平均窗口、P95、峰值内存或 WER 数据。
7. **集成仍停留在 probe**：Dart 侧尝试打开固定路径的 `encoder_fp16.ms`，但该文件不存在；这只能返回探针失败，尚未替换 CrispASR encoder 主路径。

结论：这不是“再改一个 ONNX 节点”就能解决的问题，而是完整的模型编译器、算子支持、混合精度量化和 HarmonyOS NPU runtime 集成问题。

### 3.6 Vulkan/GPU 路线

项目历史中有通用 Vulkan benchmark 和 GPU backend 开关，也保留了“不支持算子落回 CPU”的处理，但当前没有一份 HarmonyOS Parakeet GPU 实测结果。

因此这条路线的准确状态是“具备入口但未验证”，不能声称成功，也不能把它当成当前 5.5 秒结果的一部分。若继续尝试，必须先证明 encoder 的主要 MatMul/Conv 真正在 GPU 执行，而不是大部分回退 CPU。

### 3.7 Android/QNN/MediaTek 旁路线与对标结论

Git 历史还保留了通用 Vulkan、Qualcomm QNN HTP、Snapdragon 窗口流式化和 MediaTek hybrid backend 等分支。这些工作不属于当前 Harmony CPU 最终实现，但提供了两个重要参照：

- Qualcomm QNN HTP 最终版本做到 `0.998 秒/窗口`、`4.19% WER`，证明同一 Parakeet 模型在合适的 NPU 后端上可以同时保住速度和质量。
- 早期 QNN HTP 和窗口流式提交各出现过 revert，后来又有 `preserve Parakeet HTP quantization quality` 修复。仓库没有保存早期 revert 的详细日志，因此只能确认曾被回退以及后续重点修复了量化质量，不能虚构更具体原因。
- MediaTek Moonshine Tiny 做到 `0.753 秒/窗口`，但严格 WER `22.63%`，与 Harmony FastConformer 一样证明“小模型很快”不等于能通过字幕质量验收。

结论：项目已经同时验证了两件事——硬件 NPU 路线有机会达到目标，小模型替换路线在现有候选上无法达到质量目标。Harmony 后续应优先补齐真正的 encoder NPU 后端，而不是继续围绕更小但明显不准的模型做外围修补。

## 4. 为什么最终仍停在 5.5 秒

当前优化大多发生在外围：窗口规划、线程设置、QoS、注意力范围、词元提交和输出合并。它们能修质量、减少重复计算或带来个位数百分比收益，但没有改变主要计算载体。

Parakeet 0.6B 的主要成本仍由 24 层 Conformer encoder 承担。当前 encoder 仍以通用 ggml CPU 算子运行；4 线程不扩展，峰值内存又高，表明瓶颈更接近以下组合：

- 大型量化矩阵乘的内核效率和反量化开销；
- 内存带宽与缓存复用；
- Conformer 卷积、注意力和 LayerNorm 之间频繁的中间张量读写；
- ggml 图级并行粒度不适合目标 Kirin CPU；
- encoder 没有进入 NPU/GPU，硬件加速路线尚未闭合。

所以，下一阶段若仍要求保留 Parakeet 约 4% WER，应停止把主要精力放在 Dart、窗口重叠和普通线程调参上，转向：

1. 完整 encoder 的 NNRT/NPU 编译与异构切分；或
2. 面向 Kirin 的专用 INT4/INT8 CPU kernel；或
3. 重新训练/蒸馏一个能在 HarmonyOS 支持算子集合内运行、同时接近 4% WER 的模型。

## 5. 已验证事实与推断边界

直接由 benchmark 和代码确认的事实：

- 最终 CPU 结果为 5.756 秒/窗口、4.49% WER。
- 4 线程没有比 1 线程更快。
- FastConformer 达到 1.507 秒，但 WER 为 16.01%。
- 1 秒重叠只带来约 3% 改善，最终仍超过 5.5 秒。
- 当前没有 NPU provider 的端到端 benchmark，也没有完整 encoder NPU 模型产物。
- 工具脚本明确记录了多个被 OMG、MindSpore Lite、NNRT 拒绝或错误处理的算子模式。

无法从仓库单独确认的事项：

- 每一次转换命令的完整 stderr、具体错误码和设备 hilog 没有归档。
- Android QNN 早期两次 revert 的提交正文只写了 revert，没有保存详细打回原因；后续 `preserve Parakeet HTP quantization quality` 表明至少存在量化质量问题，但不应凭提交名扩写为确定事实。
- 没有完整 CPU profiler trace，因此“内存带宽/同步开销”属于基于线程扩展失败和 RSS 的高概率判断，外援仍需用 profiler 验证。

## 6. 不建议继续重复的低收益工作

- 继续在 1、2、4、6、8 线程之间盲测，而没有算子级 profile。
- 只减少 1 秒重叠或调整字幕合并，希望从 5.5 秒降到 2 秒。
- 只迁移 decoder/joint，而 encoder 保持 CPU。
- 大范围把不支持算子改成 FP32，却不同时测模型大小、带宽、数值误差和真实 NPU执行比例。
- 只交一个“能 build”的 `.ms/.om`，不验证 35 个窗口的数值一致性、WER 和真实 provider。
- 再换极小 ASR 模型而不先定义最低 WER、标点、时间戳和字幕可读性要求。

## 7. 证据索引

- 最终 Harmony Parakeet：`benchmark_comparison/harmony_chz_al00_parakeet_final_threads4_overlap2_20260806_141543/20260806_141543/benchmark_summary.json`
- 1 线程正确性版：`benchmark_comparison/harmony_chz_al00_parakeet_fixed_20260806_121738/20260806_121738/benchmark_summary.json`
- 1 秒重叠版：`benchmark_comparison/harmony_chz_al00_parakeet_overlap1_20260806_140305/20260806_140305/benchmark_summary.json`
- 时间优化但质量回退版：`benchmark_comparison/harmony_chz_al00_parakeet_timeopt_20260806_135711/20260806_135711/benchmark_summary.json`
- 三端质量对比：`benchmark_comparison/three_way_quality_comparison_20260806.md`
- Harmony CPU patch：`tool/crispasr_harmony_threads.patch`
- CANN 兼容改图：`tool/patch_parakeet_onnx_for_cann.py`
- NNRT encoder 改图：`tool/rewrite_parakeet_encoder_for_nnrt.py`
- NNRT 分层切块：`tool/extract_parakeet_nnrt_chunk.py`
- 真实音频校准：`tool/prepare_cann_encoder_calibration.py`
- 量化探针：`tool/build_parakeet_nnrt_quant_probe.py`
- NNRT 原生桥：`ohos/entry/src/main/cpp/parakeet_nnrt_bridge.cpp`
- 当前 Flutter 集成：`lib/services/parakeet_asr_service.dart`
