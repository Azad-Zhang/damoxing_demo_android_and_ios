# HarmonyOS Parakeet 阶段 0 报告

日期：2026-08-09

设备：华为 CHZ-AL00，HarmonyOS，8 逻辑核

固定输入：`assets/benchmark/input_16k_mono.wav`

窗口口径：20 秒主窗口 + 2 秒左重叠

## 改动

- CrispASR `src/parakeet.cpp`：新增 `CRISPASR_PARAKEET_PROFILE=1` 的首窗逐节点算子聚合。
- CrispASR `src/parakeet.cpp`：新增 `CRISPASR_PARAKEET_DEVICE_FACTS=1` 的 HWCAP、亲和性和 CPU 最高频率采集。
- App `lib/services/native_benchmark_environment.dart`：将明确列出的 Dart build define 注入 native 进程环境；空值不改变生产默认值。
- 诊断输出：`CRISPASR_PARAKEET_DIAGNOSTICS_OUT=/data/storage/el2/base/files/parakeet_stage0_diagnostics.log`。

逐节点 callback 会强制节点间同步，绝对时间包含调度开销；本阶段仅使用算子占比和相同 callback 下的 1/4 线程对照。

## 设备事实

| 项目 | 实测 |
|---|---|
| 逻辑核 | 8 |
| CPU 0–3 最大频率 | 1,844,000 kHz |
| CPU 4–6 最大频率 | 2,189,000 kHz |
| CPU 7 最大频率 | 2,400,000 kHz |
| 进程允许 CPU | 4,5,6,7 |
| `asimddp` / dotprod | 有（HWCAP bit 20） |
| `i8mm` | 无（HWCAP2=0） |
| scaling governor | 应用与 hdc shell 均无读取权限（errno 13） |

结论：CPU 4–7 是大核集合，当前进程已经被系统限制在这四个大核上。设备不支持阶段 3 所需的 i8mm，因此阶段 3 应跳过。

## 4 线程算子分解

| op 类型 | 耗时 ms | 占比 | 节点数 |
|---|---:|---:|---:|
| MUL_MAT | 3514.85 | 83.30% | 246 |
| CONV / IM2COL | 200.44 | 4.75% | 29 |
| NORM / RMS_NORM | 33.09 | 0.78% | 120 |
| SOFT_MAX | 0.00 | 0.00% | 0 |
| 逐元素 | 174.60 | 4.14% | 321 |
| 其它 | 296.39 | 7.02% | 763 |
| 合计 | 4219.38 | 100.00% | 1479 |

## 1 线程算子分解

| op 类型 | 耗时 ms | 占比 | 节点数 |
|---|---:|---:|---:|
| MUL_MAT | 3635.07 | 83.69% | 246 |
| CONV / IM2COL | 215.68 | 4.97% | 29 |
| NORM / RMS_NORM | 34.35 | 0.79% | 120 |
| SOFT_MAX | 0.00 | 0.00% | 0 |
| 逐元素 | 163.20 | 3.76% | 321 |
| 其它 | 295.25 | 6.80% | 763 |
| 合计 | 4343.55 | 100.00% | 1479 |

## 线程扩展性

- MUL_MAT：3635.07 ms → 3514.85 ms，仅提升 **1.034×**。
- 全图 measured sum：4343.55 ms → 4219.38 ms，仅提升 **1.029×**。
- 4 线程没有获得接近计算型 GEMM 应有的扩展，且 MUL_MAT 占 83% 以上，符合内存带宽/当前 Q4_K 内核路径受限的特征。

## Gate 0

**通过。** MUL_MAT 占比 83.30%，高于 60% 门槛，按方案进入阶段 1。

附带决策：

- 阶段 2 前置事实已显示进程亲和性为大核 4–7；阶段 1 通过后仍需采集计算线程实际运行 CPU，若同样稳定落在 4–7，则按方案跳过阶段 2。
- 阶段 3因 `i8mm=0` 跳过，不算失败。

## 原始证据

- `benchmark_comparison/harmony_chz_al00_parakeet_stage0_profile_20260809/threads4.log`
- `benchmark_comparison/harmony_chz_al00_parakeet_stage0_profile_20260809/threads1.log`

## 风险与限制

- governor 无权限读取，不能报告具体 governor 名称；不影响 HWCAP、频率拓扑和 Gate 0 判定。
- profile 模式改变调度粒度，因此本报告没有把 profile 整段运行时间与 201879 ms 基线作性能对比。
