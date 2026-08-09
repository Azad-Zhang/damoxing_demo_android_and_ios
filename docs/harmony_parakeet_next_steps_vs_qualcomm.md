# HarmonyOS Parakeet 后续优化方向（对标高通 QNN HTP 主方案）

更新时间：2026-08-09
当前分支：`codex/harmony-int4`（HEAD `ba9cffc`）
对标方案：`damoxing_demo` @ `codex/android-snapdragon-high-performance`（HEAD `13ffaa7`）
对标专项：`damoxing_demo/.worktrees/qnn_htp` @ `codex/android-qnn-htp`（HEAD `1018f47`）

---

## 1. 一句话结论

高通方案的性能几乎全部来自**离线整图编译器**，而不是运行时调优。它的运行时只用了 QNN 最小 API 面：没有功耗模式、没有图优先级、没有零拷贝、没有 warmup、没有异步执行，窗口甚至不做重叠，就拿到了 RTF 0.0563 / WER 4.19%。

鸿蒙这边卡住的根因不是「少调了某个参数」，而是**走错了编译路径**：现有尝试全部经由 `MindSpore Lite 转换器 → NNRT delegate`，这是华为技术栈里算子支持最窄的一条路，于是在 LayerNorm、rank-3 MatMul、depthwise Conv、相对位置 shift、Where/Cast 上逐个撞墙。而高通侧这些算子**一个都不需要改图**，QAIRT 直接吞下了公开 ONNX encoder。

所以后续主攻方向明确：**换成离线整图编译产物 + `OH_NNCompilation_ConstructWithOfflineModelFile` 加载**，绕开 MSLite 转换器的算子瓶颈；量化策略照抄高通已验证的两遍混合精度法。现有 `ohos/entry/src/main/cpp/parakeet_nnrt_bridge.cpp` 里已经调用了这个离线模型 API，说明路径本身是通的，缺的是产物。

---

## 2. 硬指标换算：目标到底有多紧

测试音频 689.284 秒（即 11 分 29.3 秒，与「11 分 30 秒」口径一致），35 个 20 秒窗口。

| 维度 | 你的硬要求 | 当前鸿蒙 CPU | 高通 QNN HTP | 换算后的工程目标 |
|---|---:|---:|---:|---|
| 总提取耗时 | **< 40 s** | 201.879 s | 38.814 s | RTF ≤ 0.058 |
| 单窗推理（35 窗均摊） | 由总耗时推出 | 5.756 s | 0.998 s | **≤ 1.14 s** |
| 上屏延迟（首条字幕） | **< 2 s** | 5.742 s | **2.116 s ← 未达标** | 需独立设计，见 §5 P0-D |
| 峰值内存 | **< 800 MB** | 1.024 GB | 未实测归档 | 目标 ≤ 700 MB 留余量 |
| 严格 WER | **≤ 5%** | 4.49% ✅ | 4.19% ✅ | 已达标，不能被量化吃掉 |

三个必须记住的换算结果：

**第一，需要 5.05× 的整体加速**（201.879 → 40 秒以内）。这个量级不可能靠线程数、窗口重叠或 Dart 逻辑拿到，必须换计算载体。

**第二，40 秒预算对应每窗 1.14 秒，而高通实测 0.998 秒——只有 14% 余量。** 这意味着鸿蒙 NPU 侧不能只是「跑起来」，必须跑到和 HTP 同一量级。任何一项额外开销（NPU 启动延迟、CPU↔NPU 拷贝、decoder 逐步执行）都可能直接吃掉这 14%。

**第三，「上屏 < 2 秒」是高通方案没有解决的问题。** 高通首窗 2116 ms，超了。原因是结构性的：固定 20 秒窗口下，首条字幕最早也要等一个完整窗口算完。这一项必须靠窗口调度单独解决，而且它和吞吐是**解耦**的——可以先做、独立验证，甚至能在当前 CPU 版本上就先拿到部分收益。

---

## 3. 高通方案赢在哪：可复用清单

按对鸿蒙的可移植性排序。

### 3.1 离线整图编译（最核心，也最不可替代）

产物是单个 SoC 特化的 context binary：`parakeet_mixed_ffn_w4_decoder_explicit_w8a16.bin.SM8550.bin`，443,494,400 字节（422.9 MiB），SHA-256 `d9313cd9fa36c6f8992eb6e34028cb39346c373ef56b394688a752018f66e031`。里面装着 `encoder` 和 `decoder_joint` 两张图。

编译配置 `htp_graph_config.json`（两张图配置相同）：

```json
{ "graph_names": ["encoder"], "vtcm_mb": 0, "hvx_threads": 4,
  "O": 3, "dlbc": 1, "weights_packing": true }
```

`vtcm_mb: 0` 是「让后端取最大可用 VTCM」而非禁用；`O: 3` 是最高优化档；`dlbc: 1` 开启深度学习带宽压缩。加上 `devices` 块指定 `soc_model: 43`（SM8550）、`dsp_arch: "v73"`、`pd_session: "unsigned"`。

关键点：**整图融合、内存规划、算子特化全部发生在离线阶段**。24 层 FastConformer encoder 是**一张完整的图，不切分、不做任何拓扑改造、没有任何 CPU fallback**——运行时只有 `graphRetrieve` + `graphExecute`。

### 3.2 两遍混合精度量化配方（质量的全部保障）

这是整份材料里最有价值的可复用资产。做法：

1. **第一遍**：以 W8/A16 转换，加 `--dump_encoding_json`，拿到一份完整校准过的 encodings JSON（含激活 + 权重）。
2. **第二遍**：用 `make_ffn_w4_overrides.py` 处理这份 JSON，生成 override 文件——保留**所有非 FFN 权重的已校准 W8 encodings**，**故意剔除 96 个 FFN MatMul 权重**；然后带着 override 重新转换，加 `--weights_bitwidth 4 --use_per_row_quantization`。只有被剔除的那 96 个权重落到 W4。

最终精度布局：FFN 权重 W4（per-row/逐输出通道）+ 其余权重校准 W8 + 全部激活 A16（`QNN_DATATYPE_UFIXED_POINT_16`，per-tensor scale/offset）。得到 4.19% WER。

FFN 权重的识别是结构化的，96 = 24 层 × 2 个 macaron FFN 半 × 2 个 linear：

```python
node.op_type == "MatMul" and "/feed_forward" in node.name \
    and "/linear" in node.name and node.name.endswith("/MatMul")
```

脚本对这个不变量是硬校验的：数量必须恰好 96，保留的每个 tensor 必须 `bitwidth == 8`，否则直接抛异常。

**两条用血换来的负面结论，必须原样继承：**

> 不要从原始权重张量手工构造 FFN 的 min/max encodings：那样在测试机上得到了更快的 context，但 **WER 从约 4.19% 劣化到 17.79%**。

也就是说，抄近路省掉校准会带来 4.2× 的质量崩塌，而且劣化版本反而更快——这是个会骗人的陷阱，光看速度指标发现不了。根因是：脱离激活分布单看权重取值域，FFN 的 scale 会和推理时真实流过的数值范围错配。

> HTP v73 上不要用转换器的 `--pack_4_bit_weights`。把 W4 数值留在兼容的 8-bit 容器里，改为在 `htp_graph_config.json` 开 `weights_packing`，由 HTP 在 finalize SM8550 context 时自己打包。预打包的 `QNN_DATATYPE_SFIXED_POINT_4` 模型会被 v73 后端拒绝。

### 3.3 校准数据的产生方式

**Encoder**：35 个**不重叠的真实音频 20 秒窗口**，顺序取自基准 WAV。特征由**公开 NeMo ONNX 预处理器在 onnxruntime CPU 上跑出**，目的明确写在脚本里——让离线量化器看到的输入分布与 App 实际产生的一致。断言 `features.shape == (1,128,2001)`。

有个容易漏的细节：ONNX 的 `length` 输入是 INT64，但 QAIRT 会把它降级成外部 INT32 张量，所以校准数据要写 `<i4`。运行时侧也对应用 `setInt32`。

**Decoder**：不是灌随机张量，而是**真的把 encoder + decoder 跑一遍完整 TDT 贪心解码循环**，采集 128 组模型自己产生的状态值。捕获 `encoder_outputs`、`targets`、`target_length`、`input_states_1/2`。连 TDT 的推进规则（`duration > 0` 按 duration 推进；blank 或「同一帧已发射 ≥10 次」按 1 推进）都和 C++ 运行时逐行一致。

这一点很重要：LSTM 递归状态的取值域如果用随机数校准，量化范围会完全错。

### 3.4 唯一的改图工作：decoder LSTM 展开

高通侧**只做了一处 ONNX 改图**，而且是针对 decoder 不是 encoder。脚本 `rewrite_decoder_lstm.py`（167 行），把单步 ONNX `LSTM` 节点展开成显式 IOFC 门。两个独立原因：

1. QAIRT 2.47 无法展开 Parakeet 的 LSTM，因为初始状态 Slice 张量会带上内部 `.nontrivial` 后缀（转换器 bug）；
2. HTP 自己的融合 LSTM 内核产生的递归状态与 ONNX 模型**数值上不一致**。

展开后是 17 个原语节点：`MatMul(x,Wᵀ)` + `MatMul(h0,Rᵀ)` + `Add(bias)` → `Split(axis=-1)` 成 i/o/f/c 四门（ONNX 的 IOFC 顺序）→ `Sigmoid`×3 / `Tanh` → `Mul`/`Add`/`Tanh`/`Mul` → `Unsqueeze` + `Identity`×2。偏置按 `B[:4H] + B[4H:]` 折叠成一个。

**这个脚本是纯 ONNX 操作，不依赖任何 QNN 头文件，可以原样拿来用。** 第 2 条原因（厂商融合 LSTM 内核数值发散）是跨 NPU 厂商反复出现的问题，鸿蒙侧很可能同样需要。

### 3.5 全静态形状

端到端一个固定形状：20 s / 320,000 采样 → mel `{1,128,2001}` → encoder 输出 `{1,1024,251}`（8× 时间下采样，每帧 80 ms）。变长音频靠**尾部零填充**处理，真实长度用一个 INT32 标量传进去，从不使用动态 shape。

运行时对形状是硬断言的，不做协商。另外一个防御性细节值得抄：**图自己输出的 `encoded_lengths` 被读出来但只用于打日志，实际使用的是主机侧算的 `clamp((featureLength-1)/8 + 1, 1, 251)`**。理由合理——长度值经过 A16 量化回来可能差一帧。

### 3.6 窗口策略：直接放弃重叠

固定 20 秒**严格不重叠**，`sampleStart = windowIndex * 320000`，decoder 状态每窗重置。边界质量**完全靠 Dart 文本层修复**：精确词尾/词首重叠匹配（最多 12 词）→ Levenshtein 模糊重叠（相似度 ≥0.80，≤5 词 / ≥5 字符）→ 重复尾句移除 → 边界字幕合并（±3 s 容差）→ 词级时间线单调化修复。

**这样仍然拿到 4.19% WER，而且质量指标全面领先**：252 条最终字幕、372 个标点字符、73.8% 字幕以句末标点结尾、74.6% 首字母大写、2279 个词级时间戳无逆序，最后一个结束时间**精确落在 689.284 s**。

对鸿蒙的直接含义：当前 2 秒左重叠意味着每个 20 秒窗口实际要算 22 秒音频，**白付 10% 算力**。改成零重叠是一笔可以立刻拿到的收益，且高通已证明质量不受损。

### 3.7 运行时：极简，且留了大量余量

这一节的价值在于**告诉你哪些事不必做**。以下全部经过 grep 确认在高通实现里**不存在**：

- 没有 `QnnHtpPerfInfrastructure`、没有 `setPowerConfigs`、没有 DCVS / burst / 持续高性能模式；
- 没有图优先级配置；
- 没有内存句柄、`memRegister`、ION/DMA-BUF、RpcMem——**没有零拷贝**。所有张量都是 `QNN_TENSORMEMTYPE_RAW` + 指向 `std::vector<uint8_t>` 的普通 client buffer；
- 没有 profiling handle，计时就是 `steady_clock` 包在 `graphExecute` 外面；
- 没有 warmup。首窗（851 ms）实际上是 35 个窗口里**最快**的，证明 `graphExecute` 没有明显冷启动代价；
- 没有异步执行，没有特征提取与推理的流水线重叠；
- 原生侧**单线程**，HVX 并行完全在 HTP 内部（`hvx_threads: 4`）。

context 用 `mmap(PROT_READ, MAP_PRIVATE)` 映射，`loadContext` 返回后立刻 `munmap`——423 MiB 文件从不 `read()` 进堆。

结论：RTF 0.0563 是在**完全没有这些优化**的前提下拿到的。这既说明离线编译器的作用有多大，也说明如果鸿蒙侧首轮结果差一点，还有明确的后续手段。

### 3.8 CPU 侧的 mel 前端

高通用 C++ 从头重写了一份与 NeMo 对齐的 mel 前端（约 500 行，无框架依赖）。参数必须逐项对齐：pre-emphasis 0.97、Hann 窗、`win_length=400`（25 ms）、`hop=160`（10 ms）、`n_fft=512`、257 bins、128 mel、两端 reflect padding 256、窗在 FFT 帧内居中（offset 56）、**双精度 `std::complex<double>` 基-2 FFT**、`log(x + 5.960464477539063e-08)`（FP16 epsilon）、逐 mel bin 逐窗均值方差归一化（用 `n-1` 样本方差、`1/(std + 1e-5)`）、Slaney mel 刻度（1000 Hz 线性/对数分界、`logstep = 27/ln(6.4)`、三角形 `2/(right-left)` 归一化）。

注意一个隐含约束：**校准走的是 ONNX 预处理器，App 走的是这份 C++**。两者任何漂移都会表现为「莫名的精度损失」——这大概就是 mel 参数被抄得如此一丝不苟的原因。

### 3.9 跨图量化参数衔接

两张图在同一 context 里，但 encoder 输出和 decoder 输入的 scale/offset 不同，所以每个时间步要做**反量化再重量化**：

```cpp
uint16_t quantizeU16(float v, Qnn_ScaleOffset_t e) {
  return clamp(lround(v / e.scale - e.offset), 0, 65535);
}
float dequantizeU16(uint16_t v, Qnn_ScaleOffset_t e) {
  return (int32_t(v) + e.offset) * e.scale;
}
```

**注意符号约定：量化时减 offset，反量化时加 offset**，和某些框架相反。搞反了是典型的「静默输出垃圾」bug。

每个 decode step 要做 1024 次（encoder 帧）+ 每次非 blank 发射 2560 次（LSTM h/c 状态）标量转换。CPU 上的实际成本，也是如果鸿蒙侧能让两张图共享 encoding 就能省掉的部分。

另外 argmax 是**直接在 uint16 量化 logits 上做的**，不反量化——单调变换下等价，每步省 1030 次反量化。

---

## 4. 为什么鸿蒙这条路走窄了

对照下来根因非常清楚：**编译路径选错了，不是模型或参数问题。**

现有全部尝试都经由 `ONNX → MindSpore Lite 转换器 → NNRT delegate`。这条路的算子支持集是华为技术栈里最窄的，于是撞出一长串墙（详见 `docs/harmony_parakeet_optimization_attempts_and_failures.md` §3.5）：

| 撞墙点 | 鸿蒙侧现状 | 高通侧 |
|---|---|---|
| `LayerNormalization` | NNRT 直接拒绝，被迫改写成 FP32 ReduceSum/Mul/Pow | 原生支持，无需改图 |
| rank-3 `MatMul` | Kirin full quantizer 只接受 `FullConnection` | 原生支持，且直接是量化主体 |
| depthwise Conv 的 `Pad` | 被拒绝，需折进 Conv `pads` 属性 | 原生支持 |
| 相对位置注意力 shift | Pad/Reshape/Slice 需改成静态 `Gather` | 原生支持 |
| `Where` 条件广播 | MSLite 2.10 CPU 内核不广播，需显式 expand | 不涉及 |
| INT32→BOOL `Cast` | MSLite 2.3 拒绝，冗余 BOOL→BOOL 需删除 | 不涉及 |
| FP16 Conv / Sigmoid | 需退回 FP32 + cast | 不涉及 |

**FP32 化的爆炸半径**：120 个 LayerNorm、77 个 Conv、96 个 Sigmoid、217 个常量权重 MatMul。大范围退回 FP32 会把 INT4 的体积和带宽优势全部吃掉——这是当前路径的死结。

（顺带一个有用的交叉验证：鸿蒙侧数到的 96 个 Sigmoid 和高通侧的 96 个 FFN MatMul 权重都对应「24 层 × 4」，两边的层结构认知是一致的。）

还有三个次生问题：

1. **工具链三向版本割裂**：转换期涉及 OMG/DOPT 6.0.1 与 MindSpore Lite 2.10，而设备侧运行时表现为 MindSpore Lite 2.3 的约束。同一张图在三个阶段的支持集合不一致。
2. **量化路径不闭合**：至今没有全模型可验证的 INT8/INT4 NPU 产物。
3. **集成停在 probe**：Dart 侧尝试打开固定路径的 `encoder_fp16.ms`，而该文件不存在。所有归档 benchmark 都记录 `useGpu=false` + CPU provider。

另外，CPU 路线本身也已经证明触顶：**4 线程（5.756 s）比 1 线程（5.669 s）还慢约 1.5%**，说明当前算子没有从通用多线程获得有效扩展；峰值 RSS 1.02 GB 说明内存系统压力已经很大。

---

## 5. 可尝试的方向（按优先级与风险排序）

### 方向 A（主攻）：换成 CANN 离线整图编译 + NNRT 离线模型加载

**这是唯一有把握达到 5× 加速的路线，也是与高通方案结构等价的路线。**

核心判断：高通的收益来自 `qnn-context-binary-generator` 产出 SoC 特化的整图 context。鸿蒙侧的**结构对等物是 CANN ATC/OMG 产出的离线 `.om` 模型**，而不是 MindSpore Lite 的 `.ms`。两者的差别是决定性的：

- `.ms` + NNRT delegate：算子逐个过 delegate 的支持表，不支持就 fallback 或拒绝 → 就是现在撞墙的路径；
- `.om` 离线模型：由 CANN 图编译器整图编译、融合、内存规划，为具体 NPU 型号特化 → 与 HTP context binary 同构。

**关键有利证据**：`ohos/entry/src/main/cpp/parakeet_nnrt_bridge.cpp` 已经在调用 `OH_NNCompilation_ConstructWithOfflineModelFile`、`OH_NNCompilation_SetPerformanceMode`、`OH_NNCompilation_SetPriority`、`OH_NNDevice_GetAllDevicesID`。**加载离线模型的运行时通道已经写好了，缺的只是喂给它的 `.om` 产物。**

执行步骤：

1. **确认设备 CANN / NPU 版本矩阵**。先把 `OH_NNDevice_GetAllDevicesID` + `OH_AI_GetNameFromNNRTDeviceDesc` 的实际枚举结果、设备型号、CANN 版本记录归档。这一步现在是空白，而它决定后面所有工具版本选择。
2. **用未经改写的原始 FP16 encoder ONNX 直接过 ATC**，不带任何 workaround。这一步的目的是**测量 CANN 图编译器的真实算子支持边界**——很可能比 NNRT delegate 宽得多，之前的一大堆改图或许根本不必要。把完整 stderr 和错误码归档。
3. **只对 ATC 真正拒绝的算子做改图**。现有 `tool/rewrite_parakeet_encoder_for_nnrt.py`（626 行）里的改写是针对 NNRT delegate 的，**不要无条件复用**——每一处 FP32 化都在削 INT4 收益。按 ATC 的实际反馈逐项启用。
4. **先编一个真实 Conformer block 验证数值对齐**，用现有 `tool/extract_parakeet_nnrt_chunk.py` 提取，不要玩具网络。定义 FP16/INT8/INT4 各自的逐层误差阈值。
5. **整图编译 + 端到端跑通**，用 `OH_NNCompilation_ConstructWithOfflineModelFile` 加载，性能模式 `OH_AI_PERFORMANCE_EXTREME`、优先级 `OH_AI_PRIORITY_HIGH`（桥接层已具备）。
6. **证明 provider**：必须有 NNRT profile / hilog / 设备计数器证据。绝不能因为「指定了 NPU device」就认为已加速——高通侧的 `QnnHtpProbe.kt` 对此很诚实：*"Loading the shared objects is not proof that a graph executed on HTP."*

预期收益：这是唯一能达到 ≤1.14 s/窗 的路线。
主要风险：CANN 在消费级鸿蒙设备上的可用性与授权状态需要先验证；如果 ATC 的算子支持也不够宽，退化到方向 B。

### 方向 B（并行探索）：把量化配方先在现有路径上闭合

即便方向 A 的编译路径还没打通，**量化配方可以先独立做完并验证**，因为它不依赖具体后端。

现有 `tool/mindspore_weight_quant_4bit.cfg` 是全模型统一 4-bit `MAX_MIN` 权重量化：

```ini
[common_quant_param]
quant_type=WEIGHT_QUANT
bit_num=4
min_quant_weight_size=0
min_quant_weight_channel=0
enable_encode=true
[weight_quant_param]
dequant_strategy=ON_THE_FLY
quant_strategy=MAX_MIN
```

**这正是高通踩过的坑**：`MAX_MIN` 就是从权重取值域直接取 min/max，脱离激活分布——高通侧同样做法把 WER 从 4.19% 打到 17.79%。而且 `min_quant_weight_size=0` + `min_quant_weight_channel=0` 意味着**所有权重无差别 4-bit**，没有敏感层保护。

要改成高通已验证的分层策略：

| 张量类别 | 数量 | 目标精度 | 依据 |
|---|---:|---|---|
| FFN MatMul 权重 | 96 | W4，per-channel/per-row | 高通验证过对量化最不敏感 |
| 其余全部权重 | — | W8，**校准得出**而非 MAX_MIN | 高通的 override 保留项 |
| 全部激活 | — | A16 | 高通全程 UFIXED_POINT_16 |

必须补的两件事：

1. **校准集**。`tool/prepare_cann_encoder_calibration.py` 已有（194 行，35 个真实 20 秒窗口），需核对特征生成器与设备侧 C++ 前端逐参数一致。
2. **Decoder 状态校准**。目前完全没有。必须照高通做法，**跑真实 TDT 贪心循环采集 128 组状态**，不能用随机张量——LSTM 递归状态的取值域用随机数校准会完全错位。

同时 `rewrite_decoder_lstm.py`（纯 ONNX，无厂商依赖）应当直接移植过来，理由是它修的第二个问题（厂商融合 LSTM 内核数值发散）跨厂商复现概率高。

预期收益：不直接提速，但是**保住 WER ≤ 5% 的唯一保障**。可以与方向 A 完全并行。

### 方向 C（立即可做，低风险）：窗口零重叠

把当前 20 s + 2 s 左重叠改成高通的严格 20 s 零重叠，边界质量交给 Dart 文本层修复。

- **收益**：每窗少算 2 秒音频，约 10% 算力，且省掉重叠区的重复 decode。
- **质量风险低**：高通零重叠 + 纯文本修复拿到 4.19% WER 和全面领先的字幕质量指标。
- **需要的工作**：`lib/services/parakeet_asr_service.dart` 的合并逻辑需对齐高通的四步流程（精确重叠 → 模糊重叠 → 重复尾句移除 → 边界合并 → 时间线修复）。`test/parakeet_window_merge_test.dart` 已有测试基础。
- **注意口径变更**：项目当前固定复现口径是「20 s + 2 s 左重叠」，改动需同步更新基线定义，否则历史数据不可比。

**这一项现在就能在 CPU 版本上验证质量是否守住**，不必等 NPU 打通。建议先做，用它把「零重叠是否伤 WER」这个问题提前关掉。

### 方向 D（独立必做）：上屏延迟 < 2 秒

**这是高通方案没解决的问题（首窗 2116 ms），必须自己设计。**

结构性原因：固定 20 秒窗口下，首条字幕最早也要等一整个窗口算完。即便单窗降到 1.0 秒，加上模型加载 + 特征提取 + 首窗解码，2 秒也很紧。

可行做法是**首窗特殊化**：第一个窗口用更短的长度（例如 4–5 秒）先出字幕，后续窗口恢复 20 秒。代价是首窗要用不同的静态 shape，也就是**需要第二份 encoder 编译产物**（例如 `{1,128,501}`），会增加包体和编译工作量；收益是首条字幕可以压到 1 秒以内。

配套还需要：

1. **流式提交**。高通侧有一个 `13ffaa7` "stream Parakeet windows on Snapdragon HTP" 提交（JNI 进度回调 + `EventChannel`，每窗发一条 `window_completed` JSON），但**没有合进 `codex/android-qnn-htp`**。鸿蒙侧需要等价的逐窗回调，否则 Dart 侧要等整段跑完，首屏延迟等于总时长。
2. **模型加载不能阻塞首屏**。423 MiB 级别的产物即使 mmap 也有成本，`modelLoadUs` 需要单独测量并排除在首屏路径外（预加载 / 后台 warmup）。

这一项与方向 A 解耦，可以并行设计。

### 方向 E（备选，仅在 A 失败后启用）

按可行性排序：

1. **异构切分**。若 CANN 整图编译不过，设计低拷贝切分——但**绝不接受每层 NPU↔CPU 来回拷贝**。predictor/joint 可暂留 CPU，前提是证明 encoder 加速足以达到总窗口目标（encoder 是 5.5 秒瓶颈的主体，理论上可行）。
2. **专用 CPU kernel**。为热点 Q4/INT8 MatMul、depthwise Conv 或 fused block 写 NEON/dotprod 内核。但要先有算子级 profile 证明热点分布——目前**没有 CPU profiler trace**，「内存带宽/同步开销」只是基于线程扩展失败和高 RSS 的推断。风险：5× 加速靠手写内核拿到的概率不高。
3. **Vulkan/GPU**。当前状态准确说是「有入口但未验证」，没有任何鸿蒙 Parakeet GPU 实测。若尝试，必须先证明主要 MatMul/Conv 真在 GPU 执行而非大量 fallback CPU。
4. **换模型（最后手段）**。你的要求是优先量化压缩原模型，且换模型必须 WER ≤ 5%。现有候选**全部不合格**：FastConformer CTC 114M Q4_K 达到 1.507 s/窗但 WER 16.01%（且无标点、全小写）；MediaTek Moonshine Tiny 27M 达到 0.753 s/窗但 WER 22.63%。若要走这条路，只能是**蒸馏/裁层**并在目标设备上实测 WER，不能只看论文指标。

### 明确不要再重复的低收益工作

- 在 1/2/4/6/8 线程之间盲测，而没有算子级 profile（4 线程已证明比 1 线程慢）；
- 只调重叠或字幕合并，期待从 5.5 秒降到 1.14 秒；
- 只迁移 decoder/joint 而 encoder 留在 CPU（瓶颈在 24 层 encoder）；
- 大范围 FP32 化而不同时测体积、带宽、数值误差和真实 NPU 执行比例；
- 只交一个「能 build」的 `.ms`/`.om`，不验证 35 窗数值一致性、WER 和真实 provider。

---

## 6. 建议的执行顺序

并行三条线，互不阻塞：

| 优先级 | 任务 | 依赖 | 产出 |
|---|---|---|---|
| P0 | 方向 A 步骤 1–2：设备版本矩阵 + 原始 ONNX 过 ATC | 无 | **CANN 算子支持边界**（决定后续全部工作量） |
| P0 | 方向 C：零重叠 + Dart 合并对齐 | 无 | ~10% 算力回收 + 质量结论 |
| P1 | 方向 B：两遍混合精度配方 + decoder 状态校准 | 无 | WER ≤ 5% 保障 |
| P1 | 方向 D：首窗短窗设计 + 逐窗流式回调 | 无 | 上屏 < 2 s |
| P2 | 方向 A 步骤 3–6：改图收敛 + 整图编译 + provider 证明 | P0 结果 | ≤ 1.14 s/窗 |
| P3 | 方向 E | A 失败 | 备选路线 |

第一个必须回答的问题是 P0 的那一条：**CANN ATC 能不能整图吃下原始 Parakeet encoder。** 这个答案决定这个项目是「补一条编译链」还是「重写整套算子适配」，量级差一个数量级。在拿到它之前，其他改图工作都可能是白做的。

---

## 7. 验收口径（对齐硬要求）

| 维度 | 硬指标 | 说明 |
|---|---:|---|
| 总提取耗时 | **< 40 s** | 689.284 s 音频，至少 3 次完整运行 |
| 平均单窗推理 | **< 1.14 s** | 35 窗均摊 |
| P95 单窗推理 | < 1.30 s | 防止只优化平均值（高通 P95 = 1108 ms） |
| 最大单窗推理 | < 1.45 s | 高通 max = 1120 ms |
| 首条字幕上屏 | **< 2.0 s** | 冷启动与 warm run 分开报告 |
| 严格 WER | **≤ 5.0%** | 2293 词参考文本，与现有口径一致 |
| 峰值 RSS | **< 800 MB** | 建议争取 < 700 MB 留余量 |
| 稳定性 | 连续 3 次无崩溃、无 NaN、无漂移 | 记录同设备同温度条件 |
| Provider 证明 | 必须 | NNRT profile / hilog / 设备计数器 |

内存需特别注意：高通 context 是 423 MiB，反序列化期间**二进制页与活的 HTP context 同时驻留**，峰值 RSS 会短时冲高。高通侧从未实测归档这个数字，所以 800 MB 这条线在鸿蒙侧**必须尽早实测**，不能假定。如果 INT4 产物本身接近 400 MB，反序列化峰值就可能直接顶到上限——这可能反过来影响量化和加载策略的选择（例如是否需要分图加载）。

---

## 8. 两处高通侧也缺失的资料（不要假定能抄到）

诚实标注，避免后续走错：

1. **转换器与 context 生成器的实际命令行没有归档。** 两个仓库里都没有 `qairt-converter` / `qnn-onnx-converter` / `qnn-context-binary-generator` 的调用记录、shell 脚本或 Makefile。只有量化 flag 的名字被文档记下来了。`.SM8550.bin` 后缀和 `htp_backend_extensions.json` 的形状暗示是 `qnn-context-binary-generator --backend libQnnHtp.so --config_file htp_backend_extensions.json`，但这是**推断，非验证**。
2. **高通侧的实测内存数字不存在。** JNI 会上报 `rssBeforeBytes` / `rssModelBytes` / `rssFinalBytes` / `peakRssBytes`，但归档的 QNN 运行结果里**没有任何一个值**——`xiaomi_2211133c_qnn_*` 目录只有 `raw_asr.json` 和 `screen.json`，没有 `benchmark_summary.json`。同样 P95/max 也没被代码算过（`grep p95` 零命中），本文档里的 P95=1108 ms / max=1120 ms 是我从 35 条 `elapsedMs` 序列现算的。

这两项鸿蒙侧都得自己重新测。

---

## 9. 证据索引

**高通侧**（`damoxing_demo`）：
- 运行时：`android/native/qnn/parakeet_qnn_jni.cpp`（1102 行）
- 量化 override：`android/native/qnn/make_ffn_w4_overrides.py`（`codex/android-qnn-htp`）
- Encoder 校准：`android/native/qnn/prepare_encoder_calibration.py`
- Decoder 校准：`android/native/qnn/prepare_decoder_calibration.py`
- LSTM 展开：`android/native/qnn/rewrite_decoder_lstm.py`
- 编译配置：`android/native/qnn/htp_graph_config.json`、`htp_backend_extensions.json`
- 技术文档：`android/native/README.md`（`codex/android-qnn-htp` 版本最全，含量化配方与两条负面结论）
- 流式提交（未合入 qnn-htp）：commit `13ffaa7`
- 质量修复：commit `1018f47`

**鸿蒙侧**（本仓库）：
- 失败复盘：`docs/harmony_parakeet_optimization_attempts_and_failures.md`
- 外援需求：`docs/external_support_requirements_harmony_parakeet.md`
- 最终 CPU 基线：`benchmark_comparison/harmony_chz_al00_parakeet_final_threads4_overlap2_20260806_141543/20260806_141543/benchmark_summary.json`
- 高通逐窗数据：`benchmark_comparison/xiaomi_2211133c_qnn_20260806_101915/input_16k_mono.raw_asr.json`
- 三端质量对比：`benchmark_comparison/three_way_quality_comparison_20260806.md`
- NNRT 桥接（已含离线模型 API）：`ohos/entry/src/main/cpp/parakeet_nnrt_bridge.cpp`（556 行）
- Encoder 改图：`tool/rewrite_parakeet_encoder_for_nnrt.py`（626 行）
- CANN 改图：`tool/patch_parakeet_onnx_for_cann.py`（274 行）
- 分层切块：`tool/extract_parakeet_nnrt_chunk.py`（55 行）
- 校准生成：`tool/prepare_cann_encoder_calibration.py`（194 行）
- 量化探针：`tool/build_parakeet_nnrt_quant_probe.py`（117 行）
- 4-bit 量化配置（需改造）：`tool/mindspore_weight_quant_4bit.cfg`


