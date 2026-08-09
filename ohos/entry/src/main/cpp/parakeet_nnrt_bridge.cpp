#include <mindspore/context.h>
#include <mindspore/model.h>
#include <mindspore/tensor.h>
#include <hilog/log.h>
#include <neural_network_runtime/neural_network_core.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
thread_local std::string g_result;

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void LogStage(const char *stage) {
  OH_LOG_Print(LOG_APP, LOG_ERROR, 0xD002, "ParakeetNNRT",
               "%{public}s", stage);
}

void LogStatus(const char *stage, int status) {
  OH_LOG_Print(LOG_APP, LOG_ERROR, 0xD002, "ParakeetNNRT",
               "%{public}s status=%{public}d", stage, status);
}

std::string JsonEscape(const char *value) {
  std::string escaped;
  if (value == nullptr) return escaped;
  for (const char *cursor = value; *cursor != '\0'; ++cursor) {
    if (*cursor == '\\' || *cursor == '"') escaped.push_back('\\');
    escaped.push_back(*cursor);
  }
  return escaped;
}

std::string TensorJson(OH_AI_TensorHandle tensor) {
  size_t rank = 0;
  const int64_t *shape = OH_AI_TensorGetShape(tensor, &rank);
  std::ostringstream out;
  out << "{\"name\":\"" << JsonEscape(OH_AI_TensorGetName(tensor))
      << "\",\"dtype\":" << static_cast<int>(OH_AI_TensorGetDataType(tensor))
      << ",\"bytes\":" << OH_AI_TensorGetDataSize(tensor) << ",\"shape\":[";
  for (size_t i = 0; i < rank; ++i) {
    if (i != 0) out << ',';
    out << shape[i];
  }
  out << "]}";
  return out.str();
}

const char *BaseName(const char *path) {
  if (path == nullptr) return "";
  const char *slash = std::strrchr(path, '/');
  return slash == nullptr ? path : slash + 1;
}

bool HasSuffix(const char *value, const char *suffix) {
  if (value == nullptr || suffix == nullptr) return false;
  const size_t value_length = std::strlen(value);
  const size_t suffix_length = std::strlen(suffix);
  return value_length >= suffix_length &&
         std::strcmp(value + value_length - suffix_length, suffix) == 0;
}

std::string TensorDescJson(NN_TensorDesc *desc) {
  const char *name = nullptr;
  OH_NN_DataType data_type = OH_NN_UNKNOWN;
  OH_NN_Format format = OH_NN_FORMAT_NONE;
  int32_t *shape = nullptr;
  size_t rank = 0;
  size_t bytes = 0;
  const OH_NN_ReturnCode name_status = OH_NNTensorDesc_GetName(desc, &name);
  const OH_NN_ReturnCode type_status =
      OH_NNTensorDesc_GetDataType(desc, &data_type);
  const OH_NN_ReturnCode shape_status =
      OH_NNTensorDesc_GetShape(desc, &shape, &rank);
  const OH_NN_ReturnCode format_status =
      OH_NNTensorDesc_GetFormat(desc, &format);
  const OH_NN_ReturnCode bytes_status =
      OH_NNTensorDesc_GetByteSize(desc, &bytes);
  std::ostringstream out;
  out << "{\"name\":\""
      << JsonEscape(name_status == OH_NN_SUCCESS ? name : "")
      << "\",\"dtype\":" << static_cast<int>(data_type)
      << ",\"format\":" << static_cast<int>(format)
      << ",\"bytes\":" << (bytes_status == OH_NN_SUCCESS ? bytes : 0)
      << ",\"shape\":[";
  if (shape_status == OH_NN_SUCCESS) {
    for (size_t i = 0; i < rank; ++i) {
      if (i != 0) out << ',';
      out << shape[i];
    }
  }
  out << "],\"descriptorStatus\":[" << static_cast<int>(name_status) << ','
      << static_cast<int>(type_status) << ',' << static_cast<int>(shape_status)
      << ',' << static_cast<int>(format_status) << ','
      << static_cast<int>(bytes_status) << "]}";
  return out.str();
}

void DestroyCoreTensors(std::vector<NN_Tensor *> &tensors) {
  for (NN_Tensor *&tensor : tensors) {
    if (tensor != nullptr) OH_NNTensor_Destroy(&tensor);
  }
}

void DestroyCoreDescs(std::vector<NN_TensorDesc *> &descs) {
  for (NN_TensorDesc *&desc : descs) {
    if (desc != nullptr) OH_NNTensorDesc_Destroy(&desc);
  }
}

const char *ProbeOfflineOm(const char *model_path, int runs,
                           std::ostringstream &out) {
  const size_t *device_ids = nullptr;
  uint32_t device_count = 0;
  const OH_NN_ReturnCode enumerate_status =
      OH_NNDevice_GetAllDevicesID(&device_ids, &device_count);
  size_t accelerator_id = 0;
  std::string accelerator_name;
  out << ",\"coreEnumerateStatus\":" << static_cast<int>(enumerate_status)
      << ",\"coreDevices\":[";
  if (enumerate_status == OH_NN_SUCCESS) {
    for (uint32_t i = 0; i < device_count; ++i) {
      const char *name = nullptr;
      OH_NN_DeviceType type = OH_NN_OTHERS;
      const OH_NN_ReturnCode name_status =
          OH_NNDevice_GetName(device_ids[i], &name);
      const OH_NN_ReturnCode type_status =
          OH_NNDevice_GetType(device_ids[i], &type);
      if (i != 0) out << ',';
      out << "{\"id\":" << device_ids[i] << ",\"name\":\""
          << JsonEscape(name_status == OH_NN_SUCCESS ? name : "")
          << "\",\"type\":" << static_cast<int>(type) << '}';
      if (accelerator_name.empty() && type_status == OH_NN_SUCCESS &&
          type == OH_NN_ACCELERATOR && name_status == OH_NN_SUCCESS &&
          name != nullptr && std::strstr(name, "NPU") != nullptr) {
        accelerator_id = device_ids[i];
        accelerator_name = name;
      }
    }
  }
  out << ']';
  if (accelerator_name.empty()) {
    out << ",\"status\":\"no_core_npu\"}";
    g_result = out.str();
    return g_result.c_str();
  }

  const auto construct_start = Clock::now();
  OH_NNCompilation *compilation =
      OH_NNCompilation_ConstructWithOfflineModelFile(model_path);
  const double construct_ms = ElapsedMs(construct_start);
  out << ",\"accelerator\":\"" << JsonEscape(accelerator_name.c_str())
      << "\",\"coreDeviceId\":" << accelerator_id
      << ",\"constructMs\":" << construct_ms;
  if (compilation == nullptr) {
    out << ",\"status\":\"om_construct_failed\"}";
    g_result = out.str();
    return g_result.c_str();
  }

  const OH_NN_ReturnCode set_device_status =
      OH_NNCompilation_SetDevice(compilation, accelerator_id);
  const OH_NN_ReturnCode performance_status =
      OH_NNCompilation_SetPerformanceMode(compilation,
                                          OH_NN_PERFORMANCE_EXTREME);
  const OH_NN_ReturnCode priority_status =
      OH_NNCompilation_SetPriority(compilation, OH_NN_PRIORITY_HIGH);
  const auto build_start = Clock::now();
  const OH_NN_ReturnCode build_status = OH_NNCompilation_Build(compilation);
  const double build_ms = ElapsedMs(build_start);
  out << ",\"setDeviceStatus\":" << static_cast<int>(set_device_status)
      << ",\"performanceStatus\":" << static_cast<int>(performance_status)
      << ",\"priorityStatus\":" << static_cast<int>(priority_status)
      << ",\"buildStatus\":" << static_cast<int>(build_status)
      << ",\"buildMs\":" << build_ms
      << ",\"selectedMode\":\"offline_om_npu\"";
  LogStatus("probe:om_build_status", static_cast<int>(build_status));
  if (build_status != OH_NN_SUCCESS) {
    OH_NNCompilation_Destroy(&compilation);
    out << ",\"status\":\"om_build_failed\"}";
    g_result = out.str();
    return g_result.c_str();
  }

  OH_NNExecutor *executor = OH_NNExecutor_Construct(compilation);
  OH_NNCompilation_Destroy(&compilation);
  if (executor == nullptr) {
    out << ",\"status\":\"om_executor_failed\"}";
    g_result = out.str();
    return g_result.c_str();
  }

  size_t input_count = 0;
  size_t output_count = 0;
  const OH_NN_ReturnCode input_count_status =
      OH_NNExecutor_GetInputCount(executor, &input_count);
  const OH_NN_ReturnCode output_count_status =
      OH_NNExecutor_GetOutputCount(executor, &output_count);
  out << ",\"inputCountStatus\":" << static_cast<int>(input_count_status)
      << ",\"outputCountStatus\":" << static_cast<int>(output_count_status)
      << ",\"inputs\":[";
  std::vector<NN_TensorDesc *> input_descs(input_count, nullptr);
  std::vector<NN_TensorDesc *> output_descs(output_count, nullptr);
  std::vector<NN_Tensor *> input_tensors(input_count, nullptr);
  std::vector<NN_Tensor *> output_tensors(output_count, nullptr);
  bool tensor_error = input_count_status != OH_NN_SUCCESS ||
                      output_count_status != OH_NN_SUCCESS;
  for (size_t i = 0; i < input_count; ++i) {
    input_descs[i] = OH_NNExecutor_CreateInputTensorDesc(executor, i);
    if (i != 0) out << ',';
    if (input_descs[i] == nullptr) {
      out << "{\"descriptor\":null}";
      tensor_error = true;
      continue;
    }
    out << TensorDescJson(input_descs[i]);
    input_tensors[i] = OH_NNTensor_Create(accelerator_id, input_descs[i]);
    if (input_tensors[i] == nullptr) {
      tensor_error = true;
      continue;
    }
    size_t bytes = 0;
    OH_NNTensor_GetSize(input_tensors[i], &bytes);
    void *data = OH_NNTensor_GetDataBuffer(input_tensors[i]);
    if (data == nullptr) {
      tensor_error = true;
      continue;
    }
    std::memset(data, 0, bytes);
    const char *name = nullptr;
    OH_NN_DataType data_type = OH_NN_UNKNOWN;
    OH_NNTensorDesc_GetName(input_descs[i], &name);
    OH_NNTensorDesc_GetDataType(input_descs[i], &data_type);
    if ((name != nullptr && std::strstr(name, "length") != nullptr) || i == 1) {
      if (data_type == OH_NN_INT32 && bytes >= sizeof(int32_t)) {
        *static_cast<int32_t *>(data) = 2001;
      } else if (data_type == OH_NN_INT64 && bytes >= sizeof(int64_t)) {
        *static_cast<int64_t *>(data) = 2001;
      }
    }
  }
  out << "],\"outputs\":[";
  for (size_t i = 0; i < output_count; ++i) {
    output_descs[i] = OH_NNExecutor_CreateOutputTensorDesc(executor, i);
    if (i != 0) out << ',';
    if (output_descs[i] == nullptr) {
      out << "{\"descriptor\":null}";
      tensor_error = true;
      continue;
    }
    out << TensorDescJson(output_descs[i]);
    output_tensors[i] = OH_NNTensor_Create(accelerator_id, output_descs[i]);
    if (output_tensors[i] == nullptr) tensor_error = true;
  }
  out << ']';
  if (tensor_error) {
    DestroyCoreTensors(input_tensors);
    DestroyCoreTensors(output_tensors);
    DestroyCoreDescs(input_descs);
    DestroyCoreDescs(output_descs);
    OH_NNExecutor_Destroy(&executor);
    out << ",\"status\":\"om_tensor_failed\"}";
    g_result = out.str();
    return g_result.c_str();
  }

  out << ",\"runs\":[";
  for (int run = 0; run < runs; ++run) {
    const auto run_start = Clock::now();
    const OH_NN_ReturnCode run_status = OH_NNExecutor_RunSync(
        executor, input_tensors.data(), input_tensors.size(),
        output_tensors.data(), output_tensors.size());
    const double predict_ms = ElapsedMs(run_start);
    if (run != 0) out << ',';
    out << "{\"status\":" << static_cast<int>(run_status)
        << ",\"predictMs\":" << predict_ms << '}';
    LogStatus("probe:om_run_status", static_cast<int>(run_status));
    if (run_status != OH_NN_SUCCESS) {
      DestroyCoreTensors(input_tensors);
      DestroyCoreTensors(output_tensors);
      DestroyCoreDescs(input_descs);
      DestroyCoreDescs(output_descs);
      OH_NNExecutor_Destroy(&executor);
      out << "],\"status\":\"om_predict_failed\"}";
      g_result = out.str();
      return g_result.c_str();
    }
  }
  out << "],\"status\":\"ok\"}";
  DestroyCoreTensors(input_tensors);
  DestroyCoreTensors(output_tensors);
  DestroyCoreDescs(input_descs);
  DestroyCoreDescs(output_descs);
  OH_NNExecutor_Destroy(&executor);
  g_result = out.str();
  return g_result.c_str();
}

void AppendCannCompatibility(std::ostringstream &out, const char *model_path) {
  void *library = dlopen("libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    const char *error = dlerror();
    out << ",\"cannLibrary\":\"unavailable\",\"cannError\":\""
        << JsonEscape(error) << "\"";
    return;
  }
  using GetVersion = const char *(*)();
  using CheckCompatibility = int (*)(const char *);
  auto get_version = reinterpret_cast<GetVersion>(
      dlsym(library, "HMS_HiAI_GetVersion"));
  auto check_compatibility = reinterpret_cast<CheckCompatibility>(
      dlsym(library, "HMS_HiAICompatibility_CheckFromFile"));
  out << ",\"cannLibrary\":\"available\"";
  if (get_version != nullptr) {
    out << ",\"cannVersion\":\"" << JsonEscape(get_version()) << "\"";
  }
  if (check_compatibility != nullptr) {
    out << ",\"cannCompatibility\":" << check_compatibility(model_path);
  }
  dlclose(library);
}

void AppendCpuBuildPreflight(std::ostringstream &out, const char *model_path) {
  struct stat model_stat {};
  constexpr off_t kMaxCpuPreflightBytes = 256LL * 1024 * 1024;
  if (model_path == nullptr || stat(model_path, &model_stat) != 0 ||
      model_stat.st_size > kMaxCpuPreflightBytes) {
    out << ",\"cpuBuildStatus\":\"skipped_large_model\",\"cpuBuildMs\":0.0";
    return;
  }
  OH_AI_ContextHandle context = OH_AI_ContextCreate();
  OH_AI_DeviceInfoHandle device =
      OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
  OH_AI_ModelHandle model = OH_AI_ModelCreate();
  if (context == nullptr || device == nullptr || model == nullptr) {
    out << ",\"cpuBuildStatus\":-999,\"cpuBuildMs\":0.0";
    if (model != nullptr) OH_AI_ModelDestroy(&model);
    if (context != nullptr) {
      OH_AI_ContextDestroy(&context);
    } else if (device != nullptr) {
      OH_AI_DeviceInfoDestroy(&device);
    }
    return;
  }
  OH_AI_ContextSetThreadNum(context, 4);
  OH_AI_ContextSetThreadAffinityMode(context, 1);
  OH_AI_DeviceInfoSetEnableFP16(device, false);
  OH_AI_ContextAddDeviceInfo(context, device);
  const auto start = Clock::now();
  const OH_AI_Status status = OH_AI_ModelBuildFromFile(
      model, model_path, OH_AI_MODELTYPE_MINDIR, context);
  out << ",\"cpuBuildStatus\":" << static_cast<int>(status)
      << ",\"cpuBuildMs\":" << ElapsedMs(start);
  LogStatus("probe:cpu_build_status", static_cast<int>(status));
  OH_AI_ModelDestroy(&model);
  OH_AI_ContextDestroy(&context);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) const char *
parakeet_nnrt_probe_json(const char *model_path, int runs) {
  LogStage("probe:start");
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(3);
  struct stat model_stat {};
  const bool model_exists =
      model_path != nullptr && stat(model_path, &model_stat) == 0;
  out << "{\"modelName\":\"" << JsonEscape(BaseName(model_path))
      << "\",\"modelPath\":\"" << JsonEscape(model_path)
      << "\",\"modelBytes\":"
      << (model_exists ? static_cast<long long>(model_stat.st_size) : -1)
      << ",\"modelKind\":\""
      << (std::strstr(BaseName(model_path), "encoder") != nullptr
              ? "encoder"
              : "decoder")
      << "\"";
  AppendCannCompatibility(out, model_path);
  size_t device_count = 0;
  NNRTDeviceDesc *descs = OH_AI_GetAllNNRTDeviceDescs(&device_count);
  LogStage("probe:devices_enumerated");
  std::string accelerator_name;
  out << ",\"devices\":[";
  for (size_t i = 0; i < device_count; ++i) {
    NNRTDeviceDesc *desc = OH_AI_GetElementOfNNRTDeviceDescs(descs, i);
    const char *name = OH_AI_GetNameFromNNRTDeviceDesc(desc);
    const auto type = OH_AI_GetTypeFromNNRTDeviceDesc(desc);
    if (i != 0) out << ',';
    out << "{\"id\":" << OH_AI_GetDeviceIdFromNNRTDeviceDesc(desc)
        << ",\"type\":" << static_cast<int>(type) << ",\"name\":\""
        << JsonEscape(name) << "\"}";
    if (accelerator_name.empty() && type == OH_AI_NNRTDEVICE_ACCELERATOR &&
        name != nullptr && std::strstr(name, "NPU") != nullptr) {
      accelerator_name = name;
    }
  }
  out << ']';
  OH_AI_DestroyAllNNRTDeviceDescs(&descs);
  LogStage("probe:devices_destroyed");
  if (accelerator_name.empty()) {
    g_result = out.str() + ",\"status\":\"no_npu\"}";
    return g_result.c_str();
  }

  if (HasSuffix(model_path, ".om")) {
    return ProbeOfflineOm(model_path, runs, out);
  }

  OH_AI_ContextHandle context = OH_AI_ContextCreate();
  OH_AI_DeviceInfoHandle device =
      OH_AI_CreateNNRTDeviceInfoByName(accelerator_name.c_str());
  OH_AI_ModelHandle model = OH_AI_ModelCreate();
  LogStage("probe:handles_created");
  if (context == nullptr || device == nullptr || model == nullptr) {
    if (model != nullptr) OH_AI_ModelDestroy(&model);
    if (context != nullptr) {
      OH_AI_ContextDestroy(&context);
    } else if (device != nullptr) {
      OH_AI_DeviceInfoDestroy(&device);
    }
    g_result = out.str() + ",\"status\":\"create_failed\"}";
    return g_result.c_str();
  }
  OH_AI_DeviceInfoSetPerformanceMode(device, OH_AI_PERFORMANCE_EXTREME);
  OH_AI_DeviceInfoSetPriority(device, OH_AI_PRIORITY_HIGH);
  OH_AI_ContextAddDeviceInfo(context, device);
  LogStage("probe:context_configured");

  const auto build_start = Clock::now();
  OH_AI_Status build_status = OH_AI_ModelBuildFromFile(
      model, model_path, OH_AI_MODELTYPE_MINDIR, context);
  LogStage("probe:model_build_returned");
  LogStatus("probe:model_build_status", static_cast<int>(build_status));
  const double build_ms = ElapsedMs(build_start);
  out << ",\"accelerator\":\"" << JsonEscape(accelerator_name.c_str())
      << "\",\"buildStatus\":" << static_cast<int>(build_status)
      << ",\"buildMs\":" << build_ms;
  if (build_status != OH_AI_STATUS_SUCCESS) {
    OH_AI_ModelDestroy(&model);
    OH_AI_ContextDestroy(&context);
    context = OH_AI_ContextCreate();
    device = OH_AI_CreateNNRTDeviceInfoByName(accelerator_name.c_str());
    OH_AI_DeviceInfoHandle cpu_device =
        OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
    model = OH_AI_ModelCreate();
    if (context != nullptr && device != nullptr && cpu_device != nullptr &&
        model != nullptr) {
      OH_AI_DeviceInfoSetPerformanceMode(device, OH_AI_PERFORMANCE_EXTREME);
      OH_AI_DeviceInfoSetPriority(device, OH_AI_PRIORITY_HIGH);
      OH_AI_ContextAddDeviceInfo(context, device);
      OH_AI_DeviceInfoSetEnableFP16(cpu_device, false);
      OH_AI_ContextAddDeviceInfo(context, cpu_device);
      const auto hybrid_build_start = Clock::now();
      build_status = OH_AI_ModelBuildFromFile(
          model, model_path, OH_AI_MODELTYPE_MINDIR, context);
      out << ",\"hybridBuildStatus\":" << static_cast<int>(build_status)
          << ",\"hybridBuildMs\":" << ElapsedMs(hybrid_build_start);
      LogStatus("probe:hybrid_build_status", static_cast<int>(build_status));
    } else {
      build_status = static_cast<OH_AI_Status>(-999);
      out << ",\"hybridBuildStatus\":-999,\"hybridBuildMs\":0.0";
      if (cpu_device != nullptr && context == nullptr) {
        OH_AI_DeviceInfoDestroy(&cpu_device);
      }
    }
    if (build_status != OH_AI_STATUS_SUCCESS) {
      if (model != nullptr) OH_AI_ModelDestroy(&model);
      if (context != nullptr) {
        OH_AI_ContextDestroy(&context);
      } else if (device != nullptr) {
        OH_AI_DeviceInfoDestroy(&device);
      }
      AppendCpuBuildPreflight(out, model_path);
      out << ",\"status\":\"build_failed\"}";
      g_result = out.str();
      return g_result.c_str();
    }
    out << ",\"selectedMode\":\"npu_cpu_hybrid\"";
  } else {
    out << ",\"selectedMode\":\"npu_only\"";
  }

  OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model);
  OH_AI_TensorHandleArray outputs = OH_AI_ModelGetOutputs(model);
  LogStage("probe:tensors_acquired");
  out << ",\"inputs\":[";
  for (size_t i = 0; i < inputs.handle_num; ++i) {
    if (i != 0) out << ',';
    out << TensorJson(inputs.handle_list[i]);
    void *data = OH_AI_TensorGetMutableData(inputs.handle_list[i]);
    LogStage("probe:input_data_acquired");
    const size_t bytes = OH_AI_TensorGetDataSize(inputs.handle_list[i]);
    if (data == nullptr) {
      out << "],\"status\":\"input_allocation_failed\",\"inputIndex\":"
          << i << '}';
      OH_AI_ModelDestroy(&model);
      OH_AI_ContextDestroy(&context);
      g_result = out.str();
      return g_result.c_str();
    }
    std::memset(data, 0, bytes);
    if (i == 1 && bytes == sizeof(int32_t)) {
      *static_cast<int32_t *>(data) = 2001;
    } else if (i == 1 && bytes == sizeof(int64_t)) {
      *static_cast<int64_t *>(data) = 2001;
    }
  }
  out << "],\"outputs\":[";
  for (size_t i = 0; i < outputs.handle_num; ++i) {
    if (i != 0) out << ',';
    out << TensorJson(outputs.handle_list[i]);
  }
  out << "],\"runs\":[";
  for (int run = 0; run < runs; ++run) {
    LogStage("probe:predict_start");
    const auto predict_start = Clock::now();
    const OH_AI_Status predict_status =
        OH_AI_ModelPredict(model, inputs, &outputs, nullptr, nullptr);
    const double predict_ms = ElapsedMs(predict_start);
    LogStage("probe:predict_returned");
    LogStatus("probe:predict_status", static_cast<int>(predict_status));
    if (run != 0) out << ',';
    out << "{\"status\":" << static_cast<int>(predict_status)
        << ",\"predictMs\":" << predict_ms << '}';
    if (predict_status != OH_AI_STATUS_SUCCESS) {
      out << "],\"status\":\"predict_failed\"}";
      OH_AI_ModelDestroy(&model);
      OH_AI_ContextDestroy(&context);
      g_result = out.str();
      return g_result.c_str();
    }
    for (size_t i = 0; i < outputs.handle_num; ++i) {
      (void)OH_AI_TensorGetData(outputs.handle_list[i]);
    }
  }
  out << "],\"status\":\"ok\"}";

  OH_AI_ModelDestroy(&model);
  LogStage("probe:model_destroyed");
  OH_AI_ContextDestroy(&context);
  LogStage("probe:context_destroyed");
  g_result = out.str();
  return g_result.c_str();
}
