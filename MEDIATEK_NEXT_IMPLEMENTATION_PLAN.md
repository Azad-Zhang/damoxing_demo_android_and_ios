# 联发科 MT6878 Parakeet 优化 — 可执行验证计划

面向执行者（Codex）的操作手册。
更新时间：2026-08-09
分支：`codex/android-mediatek-neuropilot-high-performance`
工作树：`.worktrees/mediatek_npu`
稳定回退提交：`a73bce0`

---

## 2026-08-09 收口状态（当前主线）

本计划原先的 MediaTek Neuron / TFLite / Vulkan 混合路线不再作为产品主线，
仅保留为对照和探针代码。当前 Android 主线已经改为复用鸿蒙麒麟 8000 上验证过的
CrispASR ARM64 CPU 优化路径：

- 原始 Q4_K GGUF：396,937,984 B（378.55 MiB），SHA-256 与鸿蒙端一致；
- 4 个 CPU 线程，ARMv8.2-A dotprod；
- `CPU_REPACK` 直接装载，避免保留重复原始权重；
- FFN / QKV 在加载期从 Q4_K 转为 Q4_0；
- FastConformer 前置 depthwise convolution 走 direct kernel；
- TDT decode 走 ggml CPU 实现；
- 固定 20 秒主区间 + 2 秒左侧上下文，共 35 个窗口；重叠区只提供上下文，
  不重复提交识别词；
- 边界合并逻辑与鸿蒙验收版本对齐。

RMX5002 / MT6878 完整 689.284 秒固定样本实测
（输出目录 `20260809_194224`）：

| 指标 | 实测 |
|---|---:|
| 首段出现 | 4.265 s |
| 平均窗口间隔 | 2.296 s |
| 总推理时间 | 82.335 s |
| 总提取时间 | 82.434 s |
| 严格 WER | 4.7536% |
| 峰值当前 RSS | 832.5 MiB |
| 采样平均当前 RSS | 778.5 MiB |
| 模型大小 | 378.55 MiB |

用户已按“首段 5 秒内、总推理 90 秒内、平均窗口约 2.3 秒、WER 5% 以下、
内存约 800MB”确认验收并要求停止继续优化。完整跑之后又将边界合并器精确对齐到
鸿蒙实现，并通过 `flutter analyze` 与 31 项测试；按用户要求未再启动一次完整长测。

后文记录的是旧路线的假设、Gate 和失败史，除非用户明确要求重新研究 NPU，
否则不要继续执行阶段 0–4。

---

## 阅读顺序与本文档的定位

背景与失败史在 `MEDIATEK_MODEL_OPTIMIZATION_EXTERNAL_SUPPORT_BRIEF.md`。
本文档只讲**怎么做、怎么判断做成了没有**。

离线编译线、备选模型、高通参照数据在附录，**不是主线**。

---

## 核心假设（待验证，不是已知结论）

先看这笔算术。

**端到端实测**：真流式约 5.5 s/窗 ÷ 24 层 = 约 **229 ms/层**，
与前置文档 §4.9 单层实测 **238.2 ms** 吻合。所以时间确实全在这 24 层里，
没有别处的隐藏开销在主导。

**算子级实测之和**（前置文档 §4.3）：

| 算子 | 实测 |
|---|---:|
| 动态注意力 | 46.8 ms |
| FFN（Neuron） | 10.7 ms |
| 单投影 | 3.2 ms |
| 跨后端传输 | 2.35 ms |
| **合计** | **约 63 ms** |

**缺口 = 238.2 − 63 ≈ 175 ms/层，占单层耗时的 73%。**

前置文档 §4.3 自己记录了这个矛盾：「早期按算子线性估算约 2 秒/窗口，
后来被完整端到端结果证伪」。24 × 63 ms = 1.5 s，正是那个被证伪的估算。
**但缺口去哪了，至今没有人定位过。**

> ### 假设
>
> 这 175 ms/层的缺口，主体是**每层 6–9 次同步提交的边界成本**——
> 驱动 submit+fence 往返、NNAPI partition 切换、以及提交前的宿主标量重排——
> 而**不是** Mali-G615 的 GPU 算力不足。

这个假设为什么值得先验证，而不是直接相信"Mali 没余量"：

**现有埋点在结构上无法区分两者。** `:1839-1841`：

```cpp
g_hybrid_stats.compute_ms += compute_ms +
    std::chrono::duration<double, std::milli>(completed - upload_started).count()
    - upload_ms - compute_ms - download_ms;
```

化简后是 `compute_ms += 总墙钟 − upload_ms − download_ms`。
而 `upload_started` 在 `:1766` 取值，**在 `:1773` 的 scatter 循环之前**。

所以 `vulkanComputeMs` 这个桶里装的是**真 GPU 计算 + 全部宿主标量重排 + 全部提交等待**。
它只会被读成"GPU 慢"。前置文档 §4.5 得出「Mali-G615 上理论更先进的融合实现
没有兑现速度收益」的结论时，用的就是这个被污染的数字。

**如果假设成立**，收益路径是明确的：提交次数降一个数量级、宿主重排消除，
编码器进入 1 s 量级。**如果假设不成立**（缺口确实在 GPU 计算内部），
那么公开路线确实到顶，应立即转附录 A 的离线编译线，不要在这条路上继续投入。

**阶段 0 的唯一任务就是判定这个假设。它不改任何计算代码。**

---

## 三条硬规则

1. **每阶段独立提交**，不合并。每个提交必须附带该阶段的实测数字。
2. **Gate 不达标就停。** 把实测数据写进报告等决策，
   不要自行加大改动范围去"救"一个不达标的阶段。
3. **不要为了让数字好看而改测量口径。** 全程固定
   `assets/benchmark/input_16k_mono.wav`、689.284375 秒、20 秒窗 / 18 秒 hop、
   严格 WER 口径与现有基线一致。

**第四条，本项目特有：**

4. **禁止首窗特殊化。** 用户会 seek 到任意位置，任何窗口都可能是"第一窗"。
   一切"首窗用短窗抢延迟""靠预热让第一窗好看"的做法都不接受。
   **所有 Gate 里的"单窗延迟"一律指空流水线冷启动下的完整串行路径**
   （重启 session 后只跑一窗），不允许用稳态流水线的窗间隔代替。

---

## 基线（所有对比的分母）

来自前置文档 §4.8 稳定吞吐版真机结果：

| 指标 | 基线值 |
|---|---:|
| 真实流式单窗 | 约 5.5 s（区间 5–7.6 s） |
| 单层 invoke（INT8/W8 Layer 1） | 238.2 ms |
| 吞吐版总耗时 | 98.82–99.20 s |
| 吞吐版首窗 | 约 91 s（按层批处理，非流式） |
| 严格 WER | 3.45%–3.71% |
| 峰值 RSS | 930–943 MB |
| 模型体积 | 646.8 MB |
| 窗口 | 20 s，零重叠，35 窗 |
| 设备 | realme RMX5002 / MT6878 / Mali-G615 |

---

## 硬指标换算：目标有多紧

用户 2026-08-09 明确要求：总耗时 ≤ 40 s、上屏延迟 ≤ 2 s（容忍 2.5–3 s，
**每一窗都要成立**）、峰值内存 ≤ 800 MB、WER ≤ 5%。

**窗口配置本轮变更**：零重叠 → **20 秒窗 / 18 秒 hop / 2 秒左重叠**。
窗长不变（这一点很重要，见阶段 4）。

```
689.284375 秒，20 秒窗，18 秒 hop  →  39 窗
40 秒 ÷ 39 窗 = 1.026 秒/窗
```

因为要求每一窗都 ≤2 秒且不许靠流水线凑，两个目标合并为一条硬线：

> **单窗冷启动串行路径 ≤ 1.026 秒。**

达到它，39 窗串行自然进 40 秒，上屏同时满足且有近 2 倍余量。
相对当前 5.5 s/窗需要 **5.4× 加速**。

对标参照：高通 SM8550 逐窗实测均值 **997.7 ms/窗**（附录 C），
与我们的预算几乎相同——目标是"跑到与 HTP 同一量级"，不是"跑起来"。

---

## 阶段 0：定位那 175 ms（零代码改动，约半天）

**本阶段不改任何计算代码，只加埋点和开关。目标是把 238 ms/层拆解到能对账。**

不要跳过，也不要用推测代替。当前"缺口在哪"这个问题一个数据都没有。

### 0.1 修正被污染的统计（这一项可能直接给出答案）

`:1839-1841` 现在把宿主重排和提交等待全部记进 `compute_ms`。改为四桶独立计时：

| 桶 | 应包含 | 测量点 |
|---|---|---|
| `hostShuffleMs` | `:1773-1789` scatter、`:1803-1816` 相加、`:1827-1835` 拷贝 | 三段循环各自包一次 steady_clock |
| `uploadMs` | `ggml_backend_tensor_set` | 已有 |
| `computeMs` | `ggml_backend_graph_compute` **仅此** | 已有，但要停止把残差塞进来 |
| `downloadMs` | `ggml_backend_tensor_get` | 已有 |

三段宿主循环的规模（`kFrames=251`、`kHeads=8`、`kHeadDimension=128`，`:1741-1745`）：

| 位置 | 迭代次数 | 访存特征 |
|---|---:|---|
| `:1773-1789` | 251×8×128 = 257,024，每次 4 次写 | **每次写跨 cache line**：`key_major` 内层步长 251×4 = 1004 B，`head_major` 换 head 跳 128 KB |
| `:1803-1816` | 8×251×251 = 504,008 | 大致顺序，但扫过约 2 MB 缓冲 |
| `:1827-1835` | 2008 次 `copy_n(128)` | memcpy 友好 |

第一段是重点嫌疑：257 K 次跨 cache line 的标量写，缓冲 1.03 MB 已超 L1。

### 0.2 数提交次数

每个自定义算子一次 `ggml_backend_graph_compute` 即一次完整 submit+fence 停顿。
加计数器，报告**每层**和**每窗**的提交次数。

预期量级（待实测确认）：

| 产物形态 | 每层提交 | 每窗（24 层） |
|---|---:|---:|
| RelativeAttention 基线（内部 4 次 + 2 个 BatchMatMul） | 约 6 | 约 144 |
| 含 5 个 LayerNorm + layer0 投影 | 约 9 | 约 216 |

`MTKEXT_VULKAN_RELATIVE_ATTENTION` 单算子内部就有 4 次提交（`:1795-1822`）：
`relative_matmul`、`content_matmul`、`softmax`、`value_matmul`。

### 0.3 测单次提交的固定成本 ← 本阶段最关键的一个数

**这是把"提交边界成本"与"GPU 算力不足"分开的决定性探针。**

做法：对一个**极小**的 ggml 图（例如 16 元素的 add）反复 `graph_compute` 100 次，
取中位数。这个数就是 Mali 上一次 submit+fence 往返的**固定开销下界**，
与计算量无关。

然后对账：

```
预测提交开销 = 单次提交固定成本 × 每层提交次数
```

如果单次提交是 3 ms、每层 9 次，那就是 27 ms/层，占缺口 175 ms 的 15%。
如果单次提交是 15 ms，那就是 135 ms/层，**缺口基本被解释**。

### 0.4 打开 CPU 禁止开关

`:3001` 当前是 `nnapi.disallow_nnapi_cpu = 0`，即 NNAPI 被允许把算子放到
`nnapi-reference`（自带 CPU 参考实现）上。这类算子**会被计入 delegate 分区，
从外部看与真跑在 Neuron 上完全一样**。

改为 `1`，重跑。

| 结果 | 结论 |
|---|---|
| 报错或明显变慢 | 此前确有算子在 NNAPI CPU 上跑，被误记为"NPU 时间"。逐个定位并记录 |
| 无变化 | 排除该嫌疑 |

**两种结果都有价值，都要记录。不要因为"变慢了"就改回去。**

### 0.5 数 NNAPI partition

`audit_hybrid_execution_plan`（`:818`）已完整实现但**从未被调用**
（grep 确认唯一出现处是定义本身），所以 `delegate_nodes`、`custom_nodes`、
`plan_confirmed` 恒为 0/false。

在 `StrictHybridGraph` 创建后调用它，报告**每层的 partition 数**。
每个 Vulkan 自定义算子都会切断 NNAPI 图，一层 8 个自定义算子意味着约 9 个 partition，
每个都有独立的驱动分派和边界张量拷贝。

同时删掉 `:4066-4067` 的硬编码：

```cpp
"{\"status\":\"completed\",\"cpuFallbackExcluded\":true,"
"\"npuBackendConfirmed\":true,\"vulkanBackendConfirmed\":true,"
```

改为从实测统计派生。Dart 侧 `parakeet_asr_service.dart:1673-1678` 的严格校验
届时才有意义（它现在校验的是常量）。

### 0.6 对账表 ← 本阶段的交付物

把 0.1–0.5 的数字填进这张表，看能否解释 238 ms：

| 项 | 实测 ms | 占比 |
|---|---:|---:|
| 真 GPU 计算（`computeMs`，仅 graph_compute） | | |
| 宿主标量重排（`hostShuffleMs`） | | |
| 提交固定开销（0.3 × 0.2） | | |
| upload + download | | |
| Neuron 委托执行 | | |
| NNAPI partition 边界 / 其它残差 | | |
| **合计** | | **应接近 238** |

顺带修两处会误导内存判断的统计：
`MediaTekMultiProcessPipeline.kt:360-362` 把 `rssBefore`/`rssModel`/`rssFinal`
赋成同一次实时采样（内存增长曲线目前无意义）；
`peakRssBytes` 只在窗口边界采样（`:315`），漏掉建图峰值——改为 ≥1 Hz 独立采样线程。

### Gate 0（判定核心假设，决定后续全部路线）

看对账表里**真 GPU 计算**占 238 ms 的比例：

| 真 GPU 计算占比 | 判定 | 动作 |
|---|---|---|
| **≤ 30%** | 假设成立 | 按阶段 1 → 2 → 3 执行 |
| 30%–55% | 部分成立 | 按 Amdahl 折算阶段 1 收益上限，报告后决定是否继续 |
| **> 55%** | **假设不成立** | **停止阶段 1。** GPU 算力确实是瓶颈，转附录 A（离线编译）或附录 B（备选模型） |
| 对账表合计与 238 ms 差 > 25% | 埋点本身不可信 | 先修埋点，不要往下走 |

**另外无论上表结果如何**：若 0.4 显示大量算子实际在 NNAPI CPU 上，
**优先处理这个**——先把它们迁到 Neuron 或 Vulkan，再谈其它优化。

---

## 阶段 1：消除提交边界成本（主线核心）

**前置：Gate 0 判定假设成立。**

### 1.1 先做单层 PoC，不要直接全量改

**前置文档 §4.5 记录过一次失败**：完整 689 秒从 180.58 s 只降到 158.17 s，
后续单层融合版本 395–877 ms，**明显慢于**原稳定单层路径 238 ms。

那次失败的原因是**在保留每步宿主往返的前提下做融合**——
减少了分区数，却增加了格式转换和同步，收益被吃掉。
本阶段的前提不同：**先消灭往返和宿主重排，再谈融合**。

正因为有这段历史，必须先用单层验证，Gate 1 不过就停。

### 1.2 改动（按性价比排序，逐项独立提交）

**1.2.a 把 `:1803-1816` 的相加并进 ggml 图**

504,008 次宿主标量运算 + 一次往返，直接消掉。
`relative_scores` 与 `content_scores` 都已在设备端（`:1795-1800` 的两次 matmul 输出），
不需要下载回宿主再相加再上传。注意 `:1810-1811` 的索引是相对位置的斜向切片
（`(kFrames-1) + row*(kRelativePositions-1) + column`），
在 ggml 里用 view/stride 表达，不要展开成 gather。

**1.2.b 一层内多次 `graph_compute` 合并为一次提交**

`relative_matmul → content_matmul → (相加) → softmax → value_matmul`
（`:1795-1822`）本就是一条依赖链，构成一张 ggml 图一次提交即可。
按 0.2 的计数，这一项把每层 6–9 次提交降到 1–2 次。

**1.2.c 消除 `:1773-1789` 的 scatter**

Q/K/V 的 layout 转换改为 ggml 的 permute/view，在 GPU 上完成。
若一时做不到，至少把内层循环改成按 `head_major` 连续写、
`key` 的转置单独做一次分块（tile）转置，避免 257 K 次跨 cache line 标量写。
`position_bias_u/v` 的加法也应进图（它是 per-channel 广播加）。

**1.2.d 中间张量常驻设备端**

`logits`、`probabilities`、`context` 不再下载回宿主。
与阶段 2 的共享工作区天然配套。

**1.2.e 输出 layout `:1827-1835`**

2008 次 `copy_n(128)` 已经是 memcpy 友好，优先级最低。
若前四项做完仍差，再考虑并进图。

### 1.3 验证（不能只看速度）

| 必须给出 | 方法 |
|---|---|
| 每层提交次数下降 | 0.2 的计数器，改前 vs 改后 |
| `hostShuffleMs` 下降 | 0.1 的四桶 |
| 数值一致 | 单层输出张量 SHA-256 与阶段 0 基线一致 |

### Gate 1（整条路线的闸门）

单层 invoke 基线 238.2 ms：

| 单层 invoke | 动作 |
|---|---|
| **≤ 120 ms** | 通过，全量推进后进阶段 2 |
| 120–180 ms | 按实测折算 39 窗总耗时，报告后再决定 |
| **> 180 ms** | **停。** §4.5 的历史重演，转附录 A 或 B。不要继续投入 |
| SHA-256 不一致 | **立即停**，这是 bug 不是性能问题 |

**Gate 1 不通过就不要做阶段 3 和 6。** 那两个阶段只提升吞吐，
在单窗延迟不达标时毫无意义——而单窗延迟是本轮的硬线。

---

## 阶段 2：共享 attention 工作区（预期省 250–300 MB）

### 2.1 问题

`vulkan_relative_attention_prepare`（`:1716-1727`）为**每个** attention 节点
分配 8 个常驻宿主缓冲：

```
query_v / query_u / key / value / output_heads : 5 × (8×251×128)  = 5 × 257,024
content_scores / probabilities                 : 2 × (8×251×251)  = 2 × 504,008
relative_scores                                :     (8×251×501)  =     1,006,008
合计 3,299,144 float ≈ 12.6 MiB / 节点
```

24 层全常驻 = **约 302 MiB 宿主内存**，加上 3 个 `FixedVulkanBatchMatMul`
与 softmax 的设备端缓冲（量级相当）。这足以解释前置文档 §4.11 的
1.16 GB PSS 与 508 MB Swap PSS。

**关键事实**：`kFrames`、`kHeads`、`kHeadDimension` 都是 `constexpr`（`:1741-1745`），
**24 层形状完全相同**，共享是安全的。

前置文档 §4.12 做过 workspace 共享（RSS 725→531 MB），
但只覆盖了 BatchMatMul 和 LayerNorm，**没有覆盖 attention 节点**——这是剩下的那一块。

### 2.2 改动

照抄 LayerNorm 已有做法（`:2104-2109`）：

```cpp
static std::array<VulkanLayerNormNode, kVulkanPipelineLaneCount> shared_kernels;
```

把 attention 的 8 个宿主缓冲和 3 个 matmul/softmax 设备缓冲改为按 lane 共享的
static 实例。每层 invoke 时只上传自己的 `position_bias_u`/`position_bias_v`/`scale`
（这三个是 per-layer 参数，不能共享）。

BatchMatMul 的按形状 kernel cache（`g_vulkan_batch_matmul_kernels`，`:900`）
是同类做法的参考实现。

注意：若阶段 1.2.d 已让中间张量常驻设备端，本阶段的宿主缓冲需求会自然减少，
两者要一起设计，不要各做一遍。

### 2.3 验证

| 必须给出 | 方法 |
|---|---|
| 内存真的降了 | `dumpsys meminfo` 的 PSS + GL mtrack 前后对比，不能只看总 RSS |
| 没有层间串味 | **39 窗逐窗**输出 SHA-256 与基线一致 |

共享缓冲最容易出的 bug 是层间数据串味，而它可能只在某几层表现出来，
**只看最终 WER 会漏掉**。

### Gate 2

| 峰值 RSS | 动作 |
|---|---|
| **≤ 800 MB** 且 24 层可全常驻 | 通过 |
| 800–900 MB | 报告数据等决策，可能需配合阶段 7 |
| **> 900 MB** 或无法 24 层常驻 | 停。内存瓶颈不止 attention 工作区，报告实际构成 |

---

## 阶段 3：修复 lane 隔离

**前置：Gate 1 通过。**

### 3.1 问题：不是驱动限制，是一个全局互斥量

前置文档 §4.13 把"同进程双线程 Stage 变成 6–7 秒"归因于驱动串行化。
**代码显示不是。**

双 lane 机制本身建好了：`kVulkanPipelineLaneCount = 2`（`:796`）、
per-lane backend 与 mutex（`:798-799`）、`VulkanPipelineLaneScope`（`:805-816`）。
但只有 BatchMatMul 和 LayerNorm 是 lane-aware。**其余三个算子用单一全局锁**：

| 算子 | 加锁位置 |
|---|---|
| `MTKEXT_VULKAN_RELATIVE_ATTENTION` | `:1765` `g_vulkan_compute_mutex` |
| `MTKEXT_VULKAN_ATTENTION_LOGITS` | `:1431` 同上 |
| `MTKEXT_VULKAN_FULLY_CONNECTED` | `:2052` 同上 |

attention 正是每层最重的算子，锁的持有范围覆盖整个 upload + compute + download。
两个 Stage 线程跑到 attention 时必然互相阻塞。

跨进程之所以"表现出并行"，正是因为进程间不共享这个锁——
代价是复制整套 runtime、Vulkan context 和三份 PCM。

### 3.2 改动

把上表三处的 `g_vulkan_compute_mutex` / `g_hybrid_vulkan_backend` 改为按
`current_vulkan_lane()` 取 `g_vulkan_pipeline_mutexes[lane]` /
`g_vulkan_pipeline_backends[lane]`，与 BatchMatMul、LayerNorm 一致。

### Gate 3

| 观察 | 动作 |
|---|---|
| Perfetto trace 上两 Stage 的 attention **时间重叠**，且单 Stage 耗时不因并发增加 > 20% | 通过 |
| 仍然串行 | 报告 trace。此时才可以说"驱动层面串行化"，并需重新评估阶段 6 |

只看 Stage 耗时不够——串行化的表现是"每 Stage 耗时翻倍"，可能与其它开销混淆。

---

## 阶段 4：窗口改为 20s 窗 / 18s hop

### 4.1 关键：窗长不变，静态 shape 全部不用改

`_planDecodeWindows`（`parakeet_asr_service.dart:507`）的语义是：

```dart
final stepSamples = math.max(1, chunkSamples - bufferSamples);   // 20 - 2 = 18
```

即 **hop = 18 秒，窗长仍是 20 秒**。因此：

| 保持不变 | 位置 |
|---|---|
| `kHybridWindowSamples = 20 * kHybridSampleRate` | `:2793` |
| `kHybridFeatureFrames = 2001` | `:2800` |
| `kHybridEncoderFrames = 251` | `:2802` |
| 5 处 `constexpr int64_t kFrames = 251` | `:1251`、`:1400`、`:1630`、`:1741`、`:2613` |
| 24 张 TFLite 图的 `[1,251,4096]`/`[1,251,1024]`/`[1,1024,251]` 契约 | `:3554-3559` |

**不需要重新生成任何模型产物。**
若误解成"窗长变 22 秒"，就要重生成全部 24 张图并改 5 处 `constexpr`，
工程量差一个数量级。

### 4.2 改动

- 新增 `kHybridHopSamples = 18 * kHybridSampleRate`，
  把 `sample_start = window_index * kHybridWindowSamples`
  （`:3976`、`:4107`、`:4251`、`:4374`）改为乘 hop。
- 窗数 35 → 39，所有循环上界与进度分母同步更新
  （含 `lib/main.dart:112` 的文案）。
- 每窗只输出 primary 区间（第 0 窗 0–20 s，其后 `windowStart+2s` 到 `windowEnd`），
  重叠区文本交给现有 `FluencyBoundaryMerger` 去重。

### Gate 4（含可回退判据）

| 观察 | 动作 |
|---|---|
| WER ≤ 5% 且每窗 ≤ 1.026 s | 通过 |
| 单窗只能做到 1.03–1.14 s | **报告并申请退回零重叠**（35 窗、每窗 1.143 s 即达标）。<br>零重叠是高通 4.19% WER 的配置，而联发科零重叠下 WER 3.45%–3.71% 已优于高通，<br>重叠要解决的跨窗断词在现有数据上看不出存在 |
| WER 反而变差 | 停。重叠去重逻辑有 bug |

**口径变更须报备**：39 窗与 35 窗总耗时不可直接比较，报告必须写明窗数。

---

## 阶段 5：前端与解码器（预期每窗省 200–400 ms）

### 5.1 Mel 前端

`HybridMelPreprocessor::extract`（`:3260-3320`）现状：
每窗 **2001 次** 512 点 `std::complex<double>` 基 2 FFT（`:3227`，调用点 `:3287`），
双精度、无实数输入优化、无旋转因子预计算、无 plan 复用，
且不论尾窗多短都按满 20 秒处理（`:3261`）。

改为单精度**实数** FFT（rfft，复杂度减半以上）、预计算旋转因子、
按 `valid_samples` 裁剪尾窗。

高通侧有同样的低效实现（`parakeet_qnn_jni.cpp:572-593`），
**这里是我们可以领先对标方案的地方。**

### 5.2 Decoder

`decode_hybrid_window`（`:3802-3889`）每窗约 60–250 次 NNAPI invoke，
每次 4 次 `set_input` + 3 次 `get_output` 拷贝。

1. `[1,1024,251]` 是 channel-major，帧切片是跨步 gather（`:3827-3829`）。
   改为一次性转置成 frame-major 后顺序读取。
2. 复用输入/输出 buffer，避免每步重拷 LSTM 状态（`:3876-3877`）。
3. **白拿的便宜**：高通因 encoder/decoder 两图 A16 encoding 独立校准，
   每个解码步都要反量化+重量化（`:825-828`、`:855-860`）。
   我们若让两侧共享 encoding 就能省掉——高通做不到，我们能。

### Gate 5

| 指标 | 门槛 |
|---|---|
| `featureUs` | ≤ 50 ms/窗 |
| `decoderUs` | ≤ 150 ms/窗（基线约 349 ms） |
| WER | 不变（FFT 精度变化的扰动超过 0.1 个百分点要查） |

---

## 阶段 6：同进程双 Stage 流水线（安全垫，不是达标手段）

**前置：Gate 1 与 Gate 3 都已通过。**

**只用于给总耗时留余量，不允许用来凑 40 秒。**
单窗延迟必须在阶段 1–5 之后就已达标——用户 seek 后流水线是空的，
此时延迟等于单窗完整串行路径。

### 6.1 启用已写好但接不通的同进程实现

`run_mediatek_hybrid_streaming_benchmark`（`:5130`）+ `MediaTekPipelinedSession`
+ `MediaTekPipelineQueue` 已完整实现，通过 `std::vector<float>` 在 Stage 间传张量，
零文件 I/O。Dart 目前调的是 Kotlin 多进程版（`parakeet_asr_service.dart:1660`），
所以这条路径不可达。

### 6.2 废弃多进程链路（净损失）

| 成本 | 证据 |
|---|---|
| 每 Stage 边界 1.03 MB 写 + 1.03 MB 读，两边界 ≈ 4 MB/窗，全程 ≈ 160 MB 文件 I/O | `:3891-3911`、`MediaTekMultiProcessPipeline.kt:203,223-224` |
| 690 秒 PCM ≈ 44 MB **常驻三份** | `read_hybrid_wave` 三个进程各调一次（`:4220`、`:4350`） |
| worker 是 `app_process` 裸子进程，非 Service，无 LMK 保护、被杀不重启 | `MediaTekMultiProcessPipeline.kt:392-419` |
| 拓扑与自我描述不符：`pipelineMode` 写 `three-process-12-plus-12-plus-decoder`，实际只 spawn 两个 encoder worker，decoder 在主进程 | `:115-119`、`:253-256`、`:302` |

这正是"App 被系统回收"的直接原因。

### Gate 6

| 指标 | 门槛 |
|---|---|
| 39 窗总耗时 | ≤ 40 s |
| **空流水线冷启动单窗** | 仍 ≤ 1.026 s（**必须单独测**：重启 session 后只跑一窗） |
| 进程数 | 1 |
| 峰值 RSS | ≤ 800 MB |

**冷启动单窗必须单独测量。** 这是本轮最容易自欺的地方——
稳态流水线的窗间隔会比冷启动单窗短得多，用前者代替后者就是重演
99 秒/91 秒那版"吞吐合格、交互不合格"的错误。

---

## 阶段 7：清理死代码，固化唯一执行路径

当前文件里有**三条完整执行路径，其中两条不可达**：

| 死代码 | 位置 | 说明 |
|---|---|---|
| `run_mediatek_hybrid_streaming_benchmark_legacy` | `:4896` | **无任何调用点** |
| `encode_one_streaming` + `streaming_layers_` + `kHybridResidentLayerCount = 20` | `:3601`、`:3753`、`:2794` | 仅从上者可达 |
| worker 的 `decoder` / `streaming` 模式 | `MediaTekPipelineWorker.kt:70-109` | 从未被 spawn |
| `MTKEXT_VULKAN_ATTENTION_LOGITS` | `:1248`、`:1397` | 已被 RelativeAttention 取代，仍注册且参与计数抵扣（`:2884-2888`） |
| `DirectEmbedding::upload_us_` / `download_us_` | `:3161`、`:3163` | 恒为 0，GPU embedding 残留 |

**一个必须记录的事实**：前置文档 §4.10 那组"真流式 5–7 s/窗"很可能量自
`..._legacy` 路径，而它**每窗重建 preencode 图**（`:3612` 创建、`:3635` 销毁），
尾部 4 层也每窗重建（`:3661-3671`）。
**那组数字不能代表修好后的流式性能，不要拿它当基线对比。**

同时收紧校验：`hybrid_layer_custom_invocations`（`:3428-3436`）对所有层一律返回 3
且用 `>=` 比较，实际跑 3 个 Vulkan 算子而产物含 8 个也能通过。
改为按产物实际内容逐层校验。

另外 `MainActivity.kt:345-349` 三个候选模型目录与 Dart 期待的第四个路径
（`parakeet_asr_service.dart:31`）不一致，需统一。

### Gate 7

单一执行路径；`grep` 确认无未调用的 benchmark 函数；自定义算子计数为逐层精确值。

---

## 收益推算与止损点

以前置文档 §4.8 的"平均有效窗口工作 2.7–2.9 s"为起点（已排除建图开销）：

| 环节 | 当前 | 阶段 1–5 后预期 | 依据 |
|---|---:|---:|---|
| Mel 特征 | 200–400 ms | ≤ 50 ms | 阶段 5 |
| 每窗建图 | 摊薄后仍存在 | 0 | 24 层常驻，阶段 2 |
| 编码器 24 层 | 2.0–2.2 s | 1.1–1.4 s | 阶段 1 |
| Decoder | 349 ms | ≤ 150 ms | 阶段 5 |
| **单窗串行合计** | **约 2.8 s** | **约 1.3–1.6 s** | |

**诚实结论：阶段 1–5 做完，单窗预期 1.3–1.6 s，仍超硬线 1.026 s 约 30–55%。**

补齐最后一截需要以下之一：

1. 阶段 1 收益超预期（编码器进 0.8 s 量级）——需 Gate 1 实测支持；
2. 阶段 4 退回零重叠（35 窗、1.143 s/窗），要求放宽 10%；
3. **附录 A 的离线整图编译落地——最有可能一次性解决**；
4. 附录 B 换模型（承担标点/大小写/时间戳的全部代价）。

**止损点：**

| 触发条件 | 动作 |
|---|---|
| Gate 0 显示真 GPU 计算 > 55% | 核心假设不成立，直接转附录 A |
| Gate 1 单层 > 180 ms | 停止阶段 1/3/6，转附录 A 或 B。不要重复 §4.5 的消耗 |
| Gate 2 峰值 RSS > 900 MB | 停，内存瓶颈不止 attention 工作区 |

不要因为"已经投入了"而继续推进 Gate 未通过的阶段。

---

## 最终验收（全阶段完成后）

1. **完整 689.284375 秒音频**（`assets/benchmark/input_16k_mono.wav`），
   20 秒窗 / 18 秒 hop / 39 窗。不接受单层探针或缩短窗口。
2. **逐窗记录** `elapsedMs`、`completedAtMs`、`featureUs`、`encoderUs`、`decoderUs`、
   `decoderSteps`，给出均值、P95、最大值、抖动。
3. **空流水线冷启动单窗**单独测量，**不允许用稳态窗间隔代替**。
4. **WER** 对 `assets/benchmark/*_reference.txt` 全文计算，保留大小写与标点。
5. **内存** 报告 PSS / RSS / SwapPSS / GL mtrack 四项，采样 ≥1 Hz，
   单独标出建图峰值。
6. **算子落点证明**来自实测统计，不来自硬编码常量。
7. **连续 3 次**完整运行，差异 ≤5%，无崩溃、无 NaN、无输出漂移，
   记录设备温度以排除降频掩盖。

| 维度 | 门槛 |
|---|---|
| 39 窗总耗时 | ≤ 40 s |
| 冷启动单窗 | ≤ 1.026 s（容忍 2.0 s，超 2.5 s 不接受） |
| 峰值 RSS | ≤ 800 MB |
| 严格 WER | ≤ 5% |
| CPU fallback | 实测证明为 0（非硬编码） |
| 进程数 | 1 |

---

## 每阶段报告模板

```
## 阶段 N 报告

改动：<文件:行号，一句话说明>
提交：<sha>
开关：<环境变量或编译参数>

生效证据：
  <计数器 / trace / SHA-256 / meminfo，具体数字>

实测（3 次取中位数）：
  单层 invoke：      ____ ms（上阶段 ____ ms，提升 ____×）
  冷启动单窗：       ____ ms
  稳态窗间隔：       ____ ms
  39 窗总耗时：      ____ ms
  严格 WER：         ____%
  峰值 RSS：         ____ B
  每层提交次数：     ____
  hostShuffleMs：    ____

Gate 判定：通过 / 不通过
  <逐项对照门槛>

对账表（复跑 0.6）：
  <表格>

意外发现 / 风险：
  <没有就写"无">
```

---

## 执行者常见误区（这些都是真实存在的坑）

1. **相信 `vulkanComputeMs` 是 GPU 时间** — 阶段 0 之前它是
   `总墙钟 − upload − download`（`:1839-1841`），装着全部宿主重排和提交等待。
   §4.5「Mali 没有兑现速度收益」的结论就是从这个数字得出的。
2. **相信 `cpuFallbackExcluded:true`** — 阶段 0 之前它是硬编码常量（`:4066`），
   且 `disallow_nnapi_cpu = 0` 允许算子落在 NNAPI CPU 参考实现上。
3. **用稳态流水线窗间隔代替冷启动单窗** — 本轮最大的陷阱，
   也是 99 秒/91 秒那版失败的原因。用户 seek 后流水线是空的。
4. **拿 §4.10 的"5–7 s/窗"当流式基线** — 那是 `..._legacy` 死代码路径，
   每窗重建 preencode 图和尾部 4 层。
5. **把 20s+2s 重叠理解成窗长变 22 秒** — 实际是 hop 变 18 秒，窗长不变，
   静态 shape 和 24 张 TFLite 图都不用改。
6. **只看速度变快就认为提交合并/共享工作区生效** — 必须有计数器、trace 或
   meminfo 的直接证据。
7. **只看最终 WER 验证阶段 2** — 共享缓冲的层间串味可能只在某几层出现，
   必须逐窗 SHA-256 对比。
8. **先做阶段 3/6 再做阶段 1** — 流水线只提升吞吐，单窗延迟不达标时毫无意义。
9. **为了减少 partition 数而合并图** — §4.11 已验证：减少 partition 会增加
   Neuron 常驻资源，反而触发换页。
10. **在 Gate 未通过时加大改动范围去"救"它** — 报告数据，等决策。
11. **一次性改完多个阶段** — 无法归因。§4.6 的"预取"就是典型：
    总耗时表面改善 24 s，纯推理反而变慢、内存增加 180 MB。
12. **切换模型目录后不重启进程** — `:3637-3639` 记录了 MT6878 驱动的
    APU buffer 泄漏，`:3765-3767`、`:4525-4528` 的重启守卫是必需的。
13. **改测量口径让数字好看** — 音频、窗口设置、WER 口径全程固定。

---

# 附录

## 附录 A：NeuroPilot 离线整图编译（上位替代，可并行推进）

**这条线不阻塞主线，但如果 Gate 0 或 Gate 1 不通过，它就是唯一路径。**

### A.1 为什么它是上位替代

读完高通实现后有一个反直觉的事实：**它 997.7 ms/窗是在完全没有流水线、
单线程、串行处理 35 窗的情况下达到的。**

| 高通实现事实 | 位置 |
|---|---|
| 单线程 `for` 循环，全文无 `thread`/`async`/`mutex` | `parakeet_qnn_jni.cpp:960-1000` |
| `graphExecuteAsync` 从未调用 | — |
| 编码器是**一整张图**（硬断言 `graphCount == 2`） | `:488` |
| 加载离线预编译 context binary，443,494,400 字节 | `:495-496` |
| mel 前端同样是未优化标量双精度 FFT | `:572-593` |
| IO tensor 全 `QNN_TENSORMEMTYPE_RAW`，无 DMA/零拷贝 | — |

**它的性能完全来自"一张离线编译的整图 + 规范的混合精度量化"，
调度上比我们现在朴素得多。** 拿到等价能力，阶段 1/3/6 的精细工作大部分可省。

### A.2 必须回答的问题（Go/No-Go）

1. 能否获得 MT6878 对应的 `ncc-tflite` / Neuron 离线编译器、device config、算子包。
2. 能否生成 1 张完整 Encoder 图（或最多 2–3 个 Stage），替代当前 24 张 TFLite 图。
3. 零售 RMX5002 ROM 是否允许加载该产物；若不允许，需要哪级 OEM/BSP 支持。
4. 动态 BatchMatMul / relative-position attention 在离线编译下能否全落 APU——
   这是公开 NNAPI 路径最大的能力缺口。

外援画像、筛选问题、交付物要求见
`docs/external_support_requirements_mediatek_parakeet.md`。

### A.3 量化配方（若要复制高通的工作点，照抄不要发明）

| 部位 | 精度 |
|---|---|
| 激活 | 全程 A16（UFIXED_POINT_16，per-tensor） |
| 编码器 96 个 FFN MatMul 权重 | W4 |
| 其余全部（attention QKV/out、卷积、LayerNorm、subsampling、**整个 decoder**） | W8 |

W4 的手法是**删除 encoding 让其回落到转换器默认 W4**，
`make_ffn_w4_overrides.py` 精确筛选并断言数量为 96。
**不要自己造 min/max**——高通 README 记录的代价是
**WER 从 4.19% 恶化到 17.79%**。

校准用真实音频：编码器 35 个 20 秒窗口；解码器跑完整 TDT 贪心循环
采集 128 组 `(encoder_frame, target, state_h, state_c)`，保证递归状态范围来自模型自身。

注意 HTP 的 `weights_packing`（W4 以 8-bit 容器发布、由后端 finalize 时打包）
**在 MediaTek 侧没有对应物**，这是复制其体积工作点最大的结构性障碍。
所幸本轮不要求体积，可以绕开。

---

## 附录 B：备选模型（仅在主线与附录 A 都失败后启用）

工作树已暫存三个候选（都未被 `lib/` 引用）。ggml 运行时已就绪
（`libcrispasr.so` 16.5 MB + `libggml-vulkan.so` 53.3 MB 已在
`android/app/src/main/jniLibs/arm64-v8a/`），**无需重编 native**。

### B.1 `assets/fastconformer_ctc_q4/`（73.7 MB，`general.architecture = canary-ctc`）

| | Parakeet TDT | fastconformer CTC |
|---|---:|---:|
| d_model | 1024 | 512 |
| 层数 | 24 | 18 |
| ff_dim | 4096 | 2048 |
| n_mels | 128 | 80 |
| 解码 | TDT 自回归（2×640 LSTM） | **单次前向 CTC** |

编码器计算量约小 4 倍，无自回归解码阶段。上游 PERFORMANCE.md 记录同 CPU 下
比 Parakeet TDT 快约 3 倍（33× vs 10.7× 实时）。

**硬伤**：该模型 1024 个 token 的完整字符集是

```
' < > a-z ▁
```

**0 个大写字母、0 个标点、0 个数字。** 输出是全小写、无标点、无数字的连续文本。

- 对字幕产品是**功能性倒退**。
- 与 `assets/benchmark/*_reference.txt`（含大小写标点）比较时 WER 必然远超 5%。
  上游那些"WER 0.0%"是**小写归一化后**的分数，**不可与 3.45%/4.19% 直接比较**。
- 恢复大小写和标点需另接 truecase + punctuation 模型，
  增加延迟、体积和新的错误源。
- 词级时间戳只能靠 `canary_ctc_align_words` 帧对齐（`frame_dur_cs=8`，即 80 ms 粒度）。

**另外**：`assets/parakeet_tdt_q4/parakeet-tdt-0.6b-v2-q4_k.gguf` 元数据是
`has_ctc = False`，**不能**在现有 Parakeet 上挂 CTC 头绕过 TDT 解码。

### B.2 `assets/moonshine_base_q4/`（46.9 MB）与 `moonshine_tiny_q4/`（21.2 MB）

encoder/decoder 各 8 层、embedding 416、ff 1664、vocab 32768。
**自回归**编码器-解码器，解码图每步重建；无 mel 前端（原始波形卷积）；
**无原生词级时间戳**。tiny 版是当前 iOS 路径在用的模型
（`parakeet_asr_service.dart:1970` 硬编码 `moonshine`，CPU 执行）。
自回归解码是 decode-bound，上游 Metal 数据显示 GPU 对这类负载几乎无增益。

### B.3 若要做 PoC，最小成本做法

`libcrispasr.so` 已导出完整 `canary_ctc_*` ABI，Dart 侧建一个
`backend: 'canary-ctc'` 的 session 即可。

**一个已存在的 bug 要注意**：`gpu_backend_pref.h:85` 用
`ci_starts_with(dev_name, pref)`，设备名是 `Vulkan0`，
所以偏好字符串**必须是 `'vulkan'`**。现在
`parakeet_asr_service.dart:48` 写的是 `'Mali Vulkan'`，**永远匹配不上**
（目前潜伏未暴露，因为 Android 不走 crispasr 路径）。
而 `gpu_backend_pref.h:117-121` 在偏好设置了但没找到时**拒绝隐式回退 CPU**，
返回 `nullptr`。

### Gate B

启用前必须同时交付：标点/大小写恢复方案、词级时间戳对齐方案，
并用**同一份** `assets/benchmark/*_reference.txt` 重测 WER（不做小写归一化）。
WER > 5% 即淘汰。

---

## 附录 C：高通参照数据（对标基准）

逐窗真机数据在
`damoxing_demo_harmony_int4/benchmark_comparison/xiaomi_2211133c_qnn_20260806_101915/input_16k_mono.raw_asr.json`
（35 窗完整记录）。**注意它在 harmony worktree，不在本仓或主仓。**

| 指标 | 高通 SM8550 实测 |
|---|---:|
| 单窗 `elapsedMs` | 均值 **997.7 ms**，区间 826–1120 ms |
| 首窗 `elapsedMs` | 851 ms（是 35 窗里最快的，说明无冷启动代价） |
| 首条字幕上屏 | **2116 ms** |
| 全程完成 | 36510 ms |
| 严格 WER | 4.19% |
| context 体积 | 443,494,400 B |

**两点必须知道：**

1. **997.7 ms/窗 与我们 1.026 s 的预算几乎相同**——目标是跑到与 HTP 同一量级。
2. **高通上屏 2116 ms 本身没达到 2 秒。** 它是单线程零流水，
   1 秒的单窗加上加载与首次执行开销就超了。
   **这一项不能靠"对标高通"解决**，只能靠单窗本身足够快
   加上把加载开销挪出关键路径。

---

## 模型策略（主线不动量化）

保持 **Parakeet TDT + per-tensor INT8（W8A8）**，本轮不改量化配置。

- WER 3.45%–3.71%，相对 5% 上限有 1.3 个百分点余量，是**唯一已验证达标**的配置。
- 646.8 MB 体积在本轮不是硬指标（用户未提体积要求），
  这把 W4 从"必须"降为"可选"。
- per-tensor signed INT8 是 MT6878 NNAPI 唯一稳定接受的形态：
  per-channel 被设备明确拒绝，weight-only W8 + `Dequantize` 触发厂商编译器崩溃。
- 保留 TDT 的标点、大小写、原生词级时间戳。

**本轮明确不做 W4**：公开 Neuron 无原生 INT4 FullyConnected 表示，
W4 只能交给 Mali Vulkan，而 §4.9 实测单层慢 3 倍（238 → 705 ms）、误差约 13.2%。
体积已不是硬指标，做 W4 是纯负收益。若将来体积重新成为要求，见附录 A.3。

**可选增益**：高通全程用 A16 激活而非 A8。若 MT6878 NNAPI 支持
UFIXED_POINT_16 激活，这是不动体积换取精度余量的手段，
可为阶段 1 的激进优化腾出 WER 预算。需先做能力探测。
