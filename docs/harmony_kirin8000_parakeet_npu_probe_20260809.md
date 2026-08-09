# HarmonyOS Kirin 8000 / Parakeet NPU 探针报告

测试日期：2026-08-09  
独立 worktree：`/Volumes/T7Res/flutter_project/damoxing_demo_harmony_kirin8000_npu`  
分支：`codex/harmony-kirin8000-npu`

## 1. 模型与验收边界

- 交付模型固定为现有 **Parakeet TDT 0.6B v2**，不切换到 CTC、Moonshine 或其他小模型。
- 允许对同一 Parakeet 模型做 FP16、INT8、INT4、混合精度、算子改写和 NPU 离线编译。
- 性能短测最多先跑 5 个 20 秒窗口；若单窗明显超过 5 秒或无法稳定接近 2 秒，立即停止，不执行全文 35 窗。
- 真正目标仍应低于 2 秒；考虑 689.284 秒全文 40 秒预算，最终平均单窗还需进一步达到约 1.14 秒。

## 2. 设备与运行时

| 项目 | 实测值 |
|---|---|
| 设备 | 华为畅享 90 Pro Max，`CHZ-AL00` |
| HarmonyOS | 6.0.0 / API 6.0.2 |
| NNRT NPU | `NPU_ohos.boot.hardware.Kirin8000_v2_0` |
| 备用设备描述 | `HIAI_F` |
| CANN runtime | `101.531.120.010` |
| App 选择设备 | Kirin 8000 NPU 成功，`setDeviceStatus=0` |
| 性能模式 / 优先级 | 设置成功，状态均为 `0` |

这证明设备具备可枚举、可选择的独立 NPU；鸿蒙端并非只有 CPU 路径。

## 3. 两个完整 Parakeet Encoder OM 的真机结果

测试使用同一 Parakeet Encoder 的两个历史 FP16 离线产物，文件均为 `1,239,129,075` bytes。

### 3.1 `encoder_fp16_kirinx90.om`

```json
{
  "modelBytes": 1239129075,
  "cannCompatibility": 1,
  "accelerator": "NPU_ohos.boot.hardware.Kirin8000_v2_0",
  "setDeviceStatus": 0,
  "performanceStatus": 0,
  "priorityStatus": 0,
  "buildStatus": 1,
  "buildMs": 0.261,
  "status": "om_build_failed"
}
```

### 3.2 `encoder_fp16.om`

```json
{
  "modelBytes": 1239129075,
  "cannCompatibility": 1,
  "accelerator": "NPU_ohos.boot.hardware.Kirin8000_v2_0",
  "setDeviceStatus": 0,
  "performanceStatus": 0,
  "priorityStatus": 0,
  "buildStatus": 1,
  "buildMs": 0.229,
  "status": "om_build_failed"
}
```

关键 hilog：

```text
BuiltModelRestore failed
return HIAI_COMPATIBILITY_INCOMPATIBLE
CreateCompiler failed, only support build NN model and NN model cache
OH_NNCompilation_Build failed
```

两个产物都在约 0.2 毫秒内被 runtime 拒绝，未进入一次 NPU 推理。因此不存在“窗口超过 5 秒”的问题，本轮应在模型 Build gate 直接判停，不能把加载库或枚举设备误报成 NPU 加速成功。

## 4. 失败原因

本机已有 CANNKit 6.0.1.0 工具，但 platform plugin 只有 `kirinx90`。华为公开下载页当前列出的手机平台插件主要为 `kirin9020`、`kirin9030` 和 HarmonyOS 的 `kirinx90`，没有公开的 `kirin8000` plugin。

`kirinx90` OM 在 Kirin 8000 runtime 上实测不兼容；未指定平台生成的通用 OM 同样不兼容。结论是当前缺口位于 **Kirin 8000 对应的离线编译平台包/授权工具链**，而不是 NNRT 设备选择、性能模式或 Flutter 集成。

## 5. 当前结论与下一步门槛

1. Kirin 8000 确实有独立 NPU，理论上具备比当前 ARM CPU 2.6 秒方案更快的可能。
2. 现有两个 Parakeet OM 均不能在该 NPU 上 Build，当前没有可比较的单窗 NPU 耗时。
3. 不再继续传输或测试同平台来源的大型 OM；这类产物会在 Build gate 立即失败。
4. 后续必须取得 Kirin 8000 对应 platform plugin/DDK，使用原始 Parakeet TDT 0.6B v2 重新离线编译。
5. 首个兼容产物只跑最多 5 窗：若任一稳定阶段仍明显超过 5 秒，立即停止；只有稳定进入 2 秒附近或以内，才继续完整 Encoder、Decoder 与全文验证。
6. 即使使用单层 Conformer 做工具链探针，最终交付和性能验收也必须回到完整 Parakeet 模型，不能以探针或小模型替代。

