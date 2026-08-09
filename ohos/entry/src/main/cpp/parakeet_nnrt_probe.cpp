#include <mindspore/context.h>
#include <mindspore/model.h>
#include <mindspore/tensor.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void PrintTensor(const char *kind, size_t index, OH_AI_TensorHandle tensor) {
  size_t rank = 0;
  const int64_t *shape = OH_AI_TensorGetShape(tensor, &rank);
  std::printf("NNRT_PROBE %s[%zu] name=%s dtype=%d bytes=%zu shape=[", kind,
              index, OH_AI_TensorGetName(tensor),
              static_cast<int>(OH_AI_TensorGetDataType(tensor)),
              OH_AI_TensorGetDataSize(tensor));
  for (size_t i = 0; i < rank; ++i) {
    std::printf("%s%lld", i == 0 ? "" : ",",
                static_cast<long long>(shape[i]));
  }
  std::printf("]\n");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s MODEL.ms [runs]\n", argv[0]);
    return 2;
  }
  const int runs = argc >= 3 ? std::stoi(argv[2]) : 1;

  size_t device_count = 0;
  NNRTDeviceDesc *descs = OH_AI_GetAllNNRTDeviceDescs(&device_count);
  std::string accelerator_name;
  for (size_t i = 0; i < device_count; ++i) {
    NNRTDeviceDesc *desc = OH_AI_GetElementOfNNRTDeviceDescs(descs, i);
    const char *name = OH_AI_GetNameFromNNRTDeviceDesc(desc);
    const auto type = OH_AI_GetTypeFromNNRTDeviceDesc(desc);
    std::printf("NNRT_PROBE device[%zu] id=%zu type=%d name=%s\n", i,
                OH_AI_GetDeviceIdFromNNRTDeviceDesc(desc),
                static_cast<int>(type), name == nullptr ? "" : name);
    if (accelerator_name.empty() && type == OH_AI_NNRTDEVICE_ACCELERATOR &&
        name != nullptr && std::strstr(name, "NPU") != nullptr) {
      accelerator_name = name;
    }
  }
  OH_AI_DestroyAllNNRTDeviceDescs(&descs);
  if (accelerator_name.empty()) {
    std::fprintf(stderr, "NNRT_PROBE no NPU accelerator found\n");
    return 3;
  }

  OH_AI_ContextHandle context = OH_AI_ContextCreate();
  OH_AI_DeviceInfoHandle device =
      OH_AI_CreateNNRTDeviceInfoByName(accelerator_name.c_str());
  if (context == nullptr || device == nullptr) {
    std::fprintf(stderr, "NNRT_PROBE context/device creation failed\n");
    return 4;
  }
  OH_AI_DeviceInfoSetPerformanceMode(device, OH_AI_PERFORMANCE_EXTREME);
  OH_AI_DeviceInfoSetPriority(device, OH_AI_PRIORITY_HIGH);
  OH_AI_ContextAddDeviceInfo(context, device);

  OH_AI_ModelHandle model = OH_AI_ModelCreate();
  const auto build_start = Clock::now();
  const OH_AI_Status build_status = OH_AI_ModelBuildFromFile(
      model, argv[1], OH_AI_MODELTYPE_MINDIR, context);
  std::printf("NNRT_PROBE build_status=%d build_ms=%.3f accelerator=%s\n",
              static_cast<int>(build_status), ElapsedMs(build_start),
              accelerator_name.c_str());
  if (build_status != OH_AI_STATUS_SUCCESS) {
    OH_AI_ModelDestroy(&model);
    OH_AI_ContextDestroy(&context);
    OH_AI_DeviceInfoDestroy(&device);
    return 5;
  }

  OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model);
  OH_AI_TensorHandleArray outputs = OH_AI_ModelGetOutputs(model);
  std::printf("NNRT_PROBE input_count=%zu output_count=%zu\n",
              inputs.handle_num, outputs.handle_num);
  for (size_t i = 0; i < inputs.handle_num; ++i) {
    PrintTensor("input", i, inputs.handle_list[i]);
    void *data = OH_AI_TensorGetMutableData(inputs.handle_list[i]);
    const size_t bytes = OH_AI_TensorGetDataSize(inputs.handle_list[i]);
    if (data == nullptr) {
      std::fprintf(stderr, "NNRT_PROBE input allocation failed index=%zu\n", i);
      return 6;
    }
    std::memset(data, 0, bytes);
    if (i == 1 && bytes == sizeof(int32_t)) {
      *static_cast<int32_t *>(data) = 2001;
    } else if (i == 1 && bytes == sizeof(int64_t)) {
      *static_cast<int64_t *>(data) = 2001;
    }
  }
  for (size_t i = 0; i < outputs.handle_num; ++i) {
    PrintTensor("output", i, outputs.handle_list[i]);
  }

  for (int run = 0; run < runs; ++run) {
    const auto predict_start = Clock::now();
    const OH_AI_Status predict_status =
        OH_AI_ModelPredict(model, inputs, &outputs, nullptr, nullptr);
    const double predict_ms = ElapsedMs(predict_start);
    std::printf("NNRT_PROBE run=%d predict_status=%d predict_ms=%.3f\n", run,
                static_cast<int>(predict_status), predict_ms);
    if (predict_status != OH_AI_STATUS_SUCCESS) {
      return 7;
    }
    for (size_t i = 0; i < outputs.handle_num; ++i) {
      const void *data = OH_AI_TensorGetData(outputs.handle_list[i]);
      std::printf("NNRT_PROBE run=%d output[%zu]_data=%p bytes=%zu\n", run,
                  i, data, OH_AI_TensorGetDataSize(outputs.handle_list[i]));
    }
  }

  OH_AI_ModelDestroy(&model);
  OH_AI_ContextDestroy(&context);
  OH_AI_DeviceInfoDestroy(&device);
  return 0;
}
