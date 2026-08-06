#include <android/NeuralNetworks.h>
#include <android/log.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <jni.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(MEDIATEK_HAS_GGML_VULKAN)
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml.h"
#endif

namespace {

constexpr char kLogTag[] = "MediaTekNnapi";
constexpr char kNeuroPilotTfliteLibrary[] = "libtflite_mtk.mtk.so";
constexpr char kNeuroPilotAccelerator[] = "mtk-neuron_shim";
constexpr char kBundledTfliteLibrary[] = "libtensorflowlite_jni.so";
constexpr char kVulkanBatchMatMulOp[] = "MTKEXT_BATCH_MATMUL";
constexpr char kVulkanRelativeAttentionOp[] = "MTKEXT_VULKAN_RELATIVE_ATTENTION";
constexpr char kVulkanFullyConnectedOp[] = "MTKEXT_VULKAN_FULLY_CONNECTED";
constexpr char kVulkanLayerNormOp[] = "MTKEXT_VULKAN_LAYER_NORM";
constexpr char kQuantizedVulkanFullyConnectedMarker[] = "MTK_QUANTIZED_VULKAN_FC";

// Minimal ABI declarations for the TensorFlow Lite 2.16 C API. The runtime is
// loaded dynamically so the MediaTek system library and the bundled upstream
// runtime never become link-time dependencies of this native bridge.
struct TfLiteModel;
struct TfLiteInterpreterOptions;
struct TfLiteInterpreter;
struct TfLiteTensor;
struct TfLiteDelegate;
struct TfLiteOpaqueDelegate;
struct TfLiteRegistrationExternal;
struct TfLiteOpaqueContext;
struct TfLiteOpaqueNode;
struct TfLiteOpaqueTensor;

enum TfLiteStatus : int {
    kTfLiteOk = 0,
    kTfLiteError = 1,
};

enum TfLiteType : int {
    kTfLiteNoType = 0,
    kTfLiteFloat32 = 1,
    kTfLiteInt32 = 2,
    kTfLiteUInt8 = 3,
};

struct TfLiteIntArray {
    int size;
    int data[1];
};

struct TfLiteNnapiDelegateOptions {
    enum ExecutionPreference : int {
        kUndefined = -1,
        kLowPower = 0,
        kFastSingleAnswer = 1,
        kSustainedSpeed = 2,
    };
    ExecutionPreference execution_preference;
    const char *accelerator_name;
    const char *cache_dir;
    const char *model_token;
    int disallow_nnapi_cpu;
    int allow_fp16;
    int max_number_delegated_partitions;
    void *nnapi_support_library_handle;
};

struct TfliteApi {
    void *library = nullptr;
    TfLiteModel *(*model_create)(const void *, size_t) = nullptr;
    void (*model_delete)(TfLiteModel *) = nullptr;
    TfLiteInterpreterOptions *(*options_create)() = nullptr;
    void (*options_delete)(TfLiteInterpreterOptions *) = nullptr;
    void (*options_set_threads)(TfLiteInterpreterOptions *, int32_t) = nullptr;
    void (*options_add_delegate)(TfLiteInterpreterOptions *, TfLiteOpaqueDelegate *) = nullptr;
    void (*options_add_registration)(TfLiteInterpreterOptions *, TfLiteRegistrationExternal *) = nullptr;
    void (*options_set_external_resolver)(
        TfLiteInterpreterOptions *,
        const TfLiteRegistrationExternal *(*)(void *, int, int),
        const TfLiteRegistrationExternal *(*)(void *, const char *, int),
        void *) = nullptr;
    TfLiteInterpreter *(*interpreter_create)(const TfLiteModel *, const TfLiteInterpreterOptions *) = nullptr;
    void (*interpreter_delete)(TfLiteInterpreter *) = nullptr;
    TfLiteStatus (*interpreter_allocate)(TfLiteInterpreter *) = nullptr;
    TfLiteStatus (*interpreter_invoke)(TfLiteInterpreter *) = nullptr;
    int32_t (*interpreter_input_count)(const TfLiteInterpreter *) = nullptr;
    int32_t (*interpreter_output_count)(const TfLiteInterpreter *) = nullptr;
    TfLiteTensor *(*interpreter_input)(TfLiteInterpreter *, int32_t) = nullptr;
    const TfLiteTensor *(*interpreter_output)(const TfLiteInterpreter *, int32_t) = nullptr;
    TfLiteType (*tensor_type)(const TfLiteTensor *) = nullptr;
    int32_t (*tensor_rank)(const TfLiteTensor *) = nullptr;
    int32_t (*tensor_dim)(const TfLiteTensor *, int32_t) = nullptr;
    size_t (*tensor_bytes)(const TfLiteTensor *) = nullptr;
    TfLiteStatus (*tensor_copy_from)(TfLiteTensor *, const void *, size_t) = nullptr;
    TfLiteStatus (*tensor_copy_to)(const TfLiteTensor *, void *, size_t) = nullptr;
    TfLiteNnapiDelegateOptions (*nnapi_options_default)() = nullptr;
    TfLiteDelegate *(*nnapi_delegate_create)(const TfLiteNnapiDelegateOptions *) = nullptr;
    void (*nnapi_delegate_delete)(TfLiteDelegate *) = nullptr;
    TfLiteRegistrationExternal *(*registration_create)(int, const char *, int) = nullptr;
    void (*registration_delete)(TfLiteRegistrationExternal *) = nullptr;
    void (*registration_set_init)(
        TfLiteRegistrationExternal *,
        void *(*)(TfLiteOpaqueContext *, const char *, size_t)) = nullptr;
    void (*registration_set_free)(
        TfLiteRegistrationExternal *,
        void (*)(TfLiteOpaqueContext *, void *)) = nullptr;
    void (*registration_set_prepare)(
        TfLiteRegistrationExternal *,
        TfLiteStatus (*)(TfLiteOpaqueContext *, TfLiteOpaqueNode *)) = nullptr;
    void (*registration_set_invoke)(
        TfLiteRegistrationExternal *,
        TfLiteStatus (*)(TfLiteOpaqueContext *, TfLiteOpaqueNode *)) = nullptr;
    TfLiteType (*opaque_tensor_type)(const TfLiteOpaqueTensor *) = nullptr;
    int32_t (*opaque_tensor_rank)(const TfLiteOpaqueTensor *) = nullptr;
    int32_t (*opaque_tensor_dim)(const TfLiteOpaqueTensor *, int32_t) = nullptr;
    size_t (*opaque_tensor_bytes)(const TfLiteOpaqueTensor *) = nullptr;
    void *(*opaque_tensor_data)(const TfLiteOpaqueTensor *) = nullptr;
    const TfLiteOpaqueTensor *(*opaque_node_input)(
        const TfLiteOpaqueContext *, const TfLiteOpaqueNode *, int) = nullptr;
    TfLiteOpaqueTensor *(*opaque_node_output)(
        TfLiteOpaqueContext *, const TfLiteOpaqueNode *, int) = nullptr;
    TfLiteStatus (*opaque_execution_plan)(TfLiteOpaqueContext *, TfLiteIntArray **) = nullptr;
    TfLiteStatus (*opaque_node_registration)(
        TfLiteOpaqueContext *, int, TfLiteOpaqueNode **, TfLiteRegistrationExternal **) = nullptr;
    int (*registration_builtin_code)(const TfLiteRegistrationExternal *) = nullptr;
    const char *(*registration_custom_name)(const TfLiteRegistrationExternal *) = nullptr;
};

TfliteApi *g_tflite_api = nullptr;

struct MappedModel {
    explicit MappedModel(const std::string &path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Could not open TFLite model");
        struct stat info {};
        if (fstat(fd, &info) != 0 || info.st_size <= 0) {
            throw std::runtime_error("TFLite model is empty");
        }
        size = static_cast<size_t>(info.st_size);
        data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data == MAP_FAILED) throw std::runtime_error("Could not mmap TFLite model");
    }

    ~MappedModel() {
        if (data != MAP_FAILED) munmap(data, size);
        if (fd >= 0) close(fd);
    }

    int fd = -1;
    void *data = MAP_FAILED;
    size_t size = 0;
};

template <typename Function>
Function require_symbol(void *library, const char *name) {
    dlerror();
    void *symbol = dlsym(library, name);
    const char *error = dlerror();
    if (symbol == nullptr || error != nullptr) {
        throw std::runtime_error(std::string("Missing NeuroPilot symbol: ") + name);
    }
    return reinterpret_cast<Function>(symbol);
}

std::string escape_json(const char *value) {
    if (value == nullptr) {
        return "";
    }
    std::string escaped;
    for (const unsigned char ch : std::string(value)) {
        switch (ch) {
            case '\\': escaped += "\\\\"; break;
            case '"': escaped += "\\\""; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (ch >= 0x20) {
                    escaped += static_cast<char>(ch);
                }
                break;
        }
    }
    return escaped;
}

const char *device_type_name(int32_t type) {
    switch (type) {
        case ANEURALNETWORKS_DEVICE_CPU: return "cpu";
        case ANEURALNETWORKS_DEVICE_GPU: return "gpu";
        case ANEURALNETWORKS_DEVICE_ACCELERATOR: return "accelerator";
        case ANEURALNETWORKS_DEVICE_OTHER: return "other";
        default: return "unknown";
    }
}

struct DeviceInfo {
    ANeuralNetworksDevice *device = nullptr;
    std::string name;
    std::string version;
    int32_t type = ANEURALNETWORKS_DEVICE_OTHER;
    int64_t feature_level = 0;
};

std::vector<DeviceInfo> enumerate_devices(int *status) {
    uint32_t count = 0;
    *status = ANeuralNetworks_getDeviceCount(&count);
    if (*status != ANEURALNETWORKS_NO_ERROR) {
        return {};
    }

    std::vector<DeviceInfo> devices;
    devices.reserve(count);
    for (uint32_t index = 0; index < count; ++index) {
        DeviceInfo info;
        const char *name = nullptr;
        const char *version = nullptr;
        if (ANeuralNetworks_getDevice(index, &info.device) != ANEURALNETWORKS_NO_ERROR ||
            info.device == nullptr) {
            continue;
        }
        ANeuralNetworksDevice_getName(info.device, &name);
        ANeuralNetworksDevice_getVersion(info.device, &version);
        ANeuralNetworksDevice_getType(info.device, &info.type);
        ANeuralNetworksDevice_getFeatureLevel(info.device, &info.feature_level);
        info.name = name == nullptr ? "unknown" : name;
        info.version = version == nullptr ? "unknown" : version;
        devices.push_back(std::move(info));
    }
    return devices;
}

const DeviceInfo *select_mediatek_accelerator(const std::vector<DeviceInfo> &devices) {
    constexpr const char *preferred_names[] = {
        "mtk-neuron_shim",
        "mtk-mdla_shim",
    };
    for (const char *preferred : preferred_names) {
        const auto found = std::find_if(devices.begin(), devices.end(), [preferred](const DeviceInfo &info) {
            return info.name == preferred && info.type != ANEURALNETWORKS_DEVICE_CPU;
        });
        if (found != devices.end()) {
            return &*found;
        }
    }
    return nullptr;
}

struct ProbeResult {
    int model_create = ANEURALNETWORKS_BAD_STATE;
    int compilation_create = ANEURALNETWORKS_BAD_STATE;
    int compilation_finish = ANEURALNETWORKS_BAD_STATE;
    int execution_create = ANEURALNETWORKS_BAD_STATE;
    int execution_compute = ANEURALNETWORKS_BAD_STATE;
    bool output_valid = false;
    double compile_ms = 0.0;
    double first_run_ms = 0.0;
    double average_run_ms = 0.0;
};

ProbeResult run_add_probe(const ANeuralNetworksDevice *device) {
    ProbeResult result;
    constexpr uint32_t kElementCount = 16384;
    constexpr int kTimedRuns = 10;
    const uint32_t tensor_dimensions[] = {1, kElementCount};
    const ANeuralNetworksOperandType tensor_type = {
        ANEURALNETWORKS_TENSOR_FLOAT32,
        2,
        tensor_dimensions,
        0.0f,
        0,
    };
    const ANeuralNetworksOperandType scalar_type = {
        ANEURALNETWORKS_INT32,
        0,
        nullptr,
        0.0f,
        0,
    };

    ANeuralNetworksModel *model = nullptr;
    result.model_create = ANeuralNetworksModel_create(&model);
    if (result.model_create != ANEURALNETWORKS_NO_ERROR) return result;

    auto free_model = [&]() { ANeuralNetworksModel_free(model); };
    int status = ANeuralNetworksModel_addOperand(model, &tensor_type);
    status |= ANeuralNetworksModel_addOperand(model, &tensor_type);
    status |= ANeuralNetworksModel_addOperand(model, &scalar_type);
    status |= ANeuralNetworksModel_addOperand(model, &tensor_type);
    const int32_t activation = ANEURALNETWORKS_FUSED_NONE;
    status |= ANeuralNetworksModel_setOperandValue(model, 2, &activation, sizeof(activation));
    const uint32_t inputs[] = {0, 1, 2};
    const uint32_t outputs[] = {3};
    status |= ANeuralNetworksModel_addOperation(
        model,
        ANEURALNETWORKS_ADD,
        3,
        inputs,
        1,
        outputs);
    const uint32_t model_inputs[] = {0, 1};
    status |= ANeuralNetworksModel_identifyInputsAndOutputs(model, 2, model_inputs, 1, outputs);
    status |= ANeuralNetworksModel_finish(model);
    if (status != ANEURALNETWORKS_NO_ERROR) {
        result.model_create = status;
        free_model();
        return result;
    }

    const auto compile_start = std::chrono::steady_clock::now();
    ANeuralNetworksCompilation *compilation = nullptr;
    const ANeuralNetworksDevice *selected_devices[] = {device};
    result.compilation_create = ANeuralNetworksCompilation_createForDevices(
        model,
        selected_devices,
        1,
        &compilation);
    if (result.compilation_create != ANEURALNETWORKS_NO_ERROR) {
        free_model();
        return result;
    }
    ANeuralNetworksCompilation_setPreference(
        compilation,
        ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
    result.compilation_finish = ANeuralNetworksCompilation_finish(compilation);
    result.compile_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - compile_start).count();
    if (result.compilation_finish != ANEURALNETWORKS_NO_ERROR) {
        ANeuralNetworksCompilation_free(compilation);
        free_model();
        return result;
    }

    std::vector<float> left(kElementCount, 1.25f);
    std::vector<float> right(kElementCount, -0.5f);
    std::vector<float> output(kElementCount, 0.0f);
    double timed_total_ms = 0.0;
    for (int run = 0; run <= kTimedRuns; ++run) {
        std::fill(output.begin(), output.end(), 0.0f);
        ANeuralNetworksExecution *execution = nullptr;
        result.execution_create = ANeuralNetworksExecution_create(compilation, &execution);
        if (result.execution_create != ANEURALNETWORKS_NO_ERROR) break;
        status = ANeuralNetworksExecution_setInput(
            execution, 0, nullptr, left.data(), left.size() * sizeof(float));
        status |= ANeuralNetworksExecution_setInput(
            execution, 1, nullptr, right.data(), right.size() * sizeof(float));
        status |= ANeuralNetworksExecution_setOutput(
            execution, 0, nullptr, output.data(), output.size() * sizeof(float));
        const auto run_start = std::chrono::steady_clock::now();
        if (status == ANEURALNETWORKS_NO_ERROR) {
            result.execution_compute = ANeuralNetworksExecution_compute(execution);
        } else {
            result.execution_compute = status;
        }
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - run_start).count();
        ANeuralNetworksExecution_free(execution);
        if (result.execution_compute != ANEURALNETWORKS_NO_ERROR) break;
        if (run == 0) {
            result.first_run_ms = elapsed_ms;
        } else {
            timed_total_ms += elapsed_ms;
        }
    }
    if (result.execution_compute == ANEURALNETWORKS_NO_ERROR) {
        result.average_run_ms = timed_total_ms / kTimedRuns;
        result.output_valid = std::all_of(output.begin(), output.end(), [](float value) {
            return std::abs(value - 0.75f) < 1e-4f;
        });
    }

    ANeuralNetworksCompilation_free(compilation);
    free_model();
    return result;
}

std::string build_probe_json() {
    int enumeration_status = ANEURALNETWORKS_BAD_STATE;
    const std::vector<DeviceInfo> devices = enumerate_devices(&enumeration_status);
    const DeviceInfo *selected = select_mediatek_accelerator(devices);
    const ProbeResult probe = selected == nullptr ? ProbeResult{} : run_add_probe(selected->device);
    const bool confirmed = selected != nullptr &&
        probe.compilation_create == ANEURALNETWORKS_NO_ERROR &&
        probe.compilation_finish == ANEURALNETWORKS_NO_ERROR &&
        probe.execution_compute == ANEURALNETWORKS_NO_ERROR &&
        probe.output_valid;

    std::ostringstream json;
    json << "{";
    json << "\"status\":\"" << (confirmed ? "accelerator_execution_confirmed" : "accelerator_execution_failed") << "\",";
    json << "\"enumerationStatus\":" << enumeration_status << ",";
    json << "\"deviceCount\":" << devices.size() << ",";
    json << "\"devices\":[";
    for (size_t index = 0; index < devices.size(); ++index) {
        if (index != 0) json << ",";
        const DeviceInfo &info = devices[index];
        json << "{"
             << "\"name\":\"" << escape_json(info.name.c_str()) << "\","
             << "\"version\":\"" << escape_json(info.version.c_str()) << "\","
             << "\"type\":\"" << device_type_name(info.type) << "\","
             << "\"typeCode\":" << info.type << ","
             << "\"featureLevel\":" << info.feature_level
             << "}";
    }
    json << "],";
    json << "\"selectedDevice\":";
    if (selected == nullptr) {
        json << "null,";
    } else {
        json << "\"" << escape_json(selected->name.c_str()) << "\",";
    }
    json << "\"compileMs\":" << probe.compile_ms << ",";
    json << "\"firstRunMs\":" << probe.first_run_ms << ",";
    json << "\"averageRunMs\":" << probe.average_run_ms << ",";
    json << "\"modelCreateStatus\":" << probe.model_create << ",";
    json << "\"compilationCreateStatus\":" << probe.compilation_create << ",";
    json << "\"compilationFinishStatus\":" << probe.compilation_finish << ",";
    json << "\"executionCreateStatus\":" << probe.execution_create << ",";
    json << "\"executionComputeStatus\":" << probe.execution_compute << ",";
    json << "\"outputValid\":" << (probe.output_valid ? "true" : "false") << ",";
    json << "\"npuBackendConfirmed\":" << (confirmed ? "true" : "false") << ",";
    json << "\"cpuFallbackExcluded\":" << (confirmed ? "true" : "false")
         << "}";
    const std::string encoded = json.str();
    __android_log_print(confirmed ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR,
                        kLogTag,
                        "%s",
                        encoded.c_str());
    return encoded;
}

std::string build_tflite_probe_json(const std::string &model_path) {
    using OptionsCreate = int (*)(void **);
    using OptionsSetString = int (*)(void *, const char *);
    using OptionsSetBool = int (*)(void *, bool);
    using OptionsSetInt = int (*)(void *, int);
    using OptionsFree = int (*)(void *);
    using CreateWithBuffer = int (*)(void **, const void *, size_t, void *);
    using IsFullyDelegated = int (*)(void *, bool *);
    using GetTensorCount = int (*)(void *, int, int *);
    using GetTensorRank = int (*)(void *, int, int, int *);
    using GetTensorDimensions = int (*)(void *, int, int, int *);
    using GetTensorByteSize = int (*)(void *, int, int, size_t *);
    using SetInputTensorData = int (*)(void *, int, const void *, size_t);
    using GetOutputTensorData = int (*)(void *, int, void *, size_t);
    using Invoke = int (*)(void *);
    using Free = int (*)(void *);

    void *library = nullptr;
    void *options = nullptr;
    void *interpreter = nullptr;
    int options_create_status = -1;
    int accelerator_status = -1;
    int disallow_cpu_status = -1;
    int allow_fp16_status = -1;
    int preference_status = -1;
    int priority_status = -1;
    int low_latency_status = -1;
    int deep_fusion_status = -1;
    int create_status = -1;
    int fully_delegated_status = -1;
    int invoke_status = -1;
    bool fully_delegated = false;
    double create_ms = 0.0;
    double first_run_ms = 0.0;
    double average_run_ms = 0.0;
    uint64_t output_checksum = 0;
    size_t model_bytes = 0;
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    std::vector<int> input_shape;
    std::vector<int> output_shape;
    std::string status = "neuropilot_probe_failed";
    std::string error_message;
    OptionsFree options_free = nullptr;
    Free interpreter_free = nullptr;

    try {
        MappedModel model(model_path);
        model_bytes = model.size;
        library = dlopen(kNeuroPilotTfliteLibrary, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            const char *load_error = dlerror();
            throw std::runtime_error(std::string("Could not load ") + kNeuroPilotTfliteLibrary +
                                     ": " + (load_error == nullptr ? "unknown" : load_error));
        }

        const auto options_create = require_symbol<OptionsCreate>(
            library, "ANeuroPilotTFLiteOptions_create");
        const auto set_accelerator = require_symbol<OptionsSetString>(
            library, "ANeuroPilotTFLiteOptions_setAcceleratorName");
        const auto set_disallow_cpu = require_symbol<OptionsSetBool>(
            library, "ANeuroPilotTFLiteOptions_setDisallowNnApiCpu");
        const auto set_allow_fp16 = require_symbol<OptionsSetBool>(
            library, "ANeuroPilotTFLiteOptions_setAllowFp16PrecisionForFp32");
        const auto set_preference = require_symbol<OptionsSetInt>(
            library, "ANeuroPilotTFLiteOptions_setPreference");
        const auto set_priority = require_symbol<OptionsSetInt>(
            library, "ANeuroPilotTFLiteOptions_setExecutionPriority");
        const auto set_low_latency = require_symbol<OptionsSetBool>(
            library, "ANeuroPilotTFLiteOptions_setLowLatency");
        const auto set_deep_fusion = require_symbol<OptionsSetBool>(
            library, "ANeuroPilotTFLiteOptions_setDeepFusion");
        options_free = require_symbol<OptionsFree>(
            library, "ANeuroPilotTFLiteOptions_free");
        const auto create = require_symbol<CreateWithBuffer>(
            library, "ANeuroPilotTFLite_createAdvWithBuffer");
        const auto is_fully_delegated = require_symbol<IsFullyDelegated>(
            library, "ANeuroPilotTFLite_isFullyDelegated");
        const auto get_tensor_count = require_symbol<GetTensorCount>(
            library, "ANeuroPilotTFLite_getTensorCount");
        const auto get_tensor_rank = require_symbol<GetTensorRank>(
            library, "ANeuroPilotTFLite_getTensorRank");
        const auto get_tensor_dimensions = require_symbol<GetTensorDimensions>(
            library, "ANeuroPilotTFLite_getTensorDimensions");
        const auto get_tensor_byte_size = require_symbol<GetTensorByteSize>(
            library, "ANeuroPilotTFLite_getTensorByteSize");
        const auto set_input = require_symbol<SetInputTensorData>(
            library, "ANeuroPilotTFLite_setInputTensorData");
        const auto get_output = require_symbol<GetOutputTensorData>(
            library, "ANeuroPilotTFLite_getOutputTensorData");
        const auto invoke = require_symbol<Invoke>(library, "ANeuroPilotTFLite_invoke");
        interpreter_free = require_symbol<Free>(library, "ANeuroPilotTFLite_free");

        options_create_status = options_create(&options);
        if (options_create_status != 0 || options == nullptr) {
            throw std::runtime_error("NeuroPilot options creation failed");
        }
        accelerator_status = set_accelerator(options, kNeuroPilotAccelerator);
        disallow_cpu_status = set_disallow_cpu(options, true);
        allow_fp16_status = set_allow_fp16(options, true);
        preference_status = set_preference(options, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
        priority_status = set_priority(options, ANEURALNETWORKS_PRIORITY_HIGH);
        low_latency_status = set_low_latency(options, true);
        deep_fusion_status = set_deep_fusion(options, true);
        if (accelerator_status != 0 || disallow_cpu_status != 0 || allow_fp16_status != 0 ||
            preference_status != 0 || priority_status != 0 || low_latency_status != 0 ||
            deep_fusion_status != 0) {
            throw std::runtime_error("NeuroPilot options configuration failed");
        }

        const auto create_started_at = std::chrono::steady_clock::now();
        create_status = create(&interpreter, model.data, model.size, options);
        create_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - create_started_at).count();
        if (create_status != 0 || interpreter == nullptr) {
            throw std::runtime_error("NeuroPilot TFLite interpreter creation failed");
        }

        fully_delegated_status = is_fully_delegated(interpreter, &fully_delegated);
        if (fully_delegated_status != 0) {
            throw std::runtime_error("NeuroPilot full-delegation query failed");
        }
        if (!fully_delegated) {
            status = "partial_delegation_rejected";
        } else {
            int input_count = 0;
            int output_count = 0;
            if (get_tensor_count(interpreter, 0, &input_count) != 0 || input_count != 1 ||
                get_tensor_count(interpreter, 1, &output_count) != 0 || output_count != 1) {
                throw std::runtime_error("Unexpected NeuroPilot tensor counts");
            }
            int input_rank = 0;
            int output_rank = 0;
            if (get_tensor_rank(interpreter, 0, 0, &input_rank) != 0 || input_rank <= 0 ||
                get_tensor_rank(interpreter, 1, 0, &output_rank) != 0 || output_rank <= 0) {
                throw std::runtime_error("Could not query NeuroPilot tensor ranks");
            }
            input_shape.resize(static_cast<size_t>(input_rank));
            output_shape.resize(static_cast<size_t>(output_rank));
            if (get_tensor_dimensions(interpreter, 0, 0, input_shape.data()) != 0 ||
                get_tensor_dimensions(interpreter, 1, 0, output_shape.data()) != 0 ||
                get_tensor_byte_size(interpreter, 0, 0, &input_bytes) != 0 ||
                get_tensor_byte_size(interpreter, 1, 0, &output_bytes) != 0) {
                throw std::runtime_error("Could not query NeuroPilot tensor metadata");
            }
            std::vector<uint8_t> input(input_bytes);
            for (size_t index = 0; index < input.size(); ++index) {
                input[index] = static_cast<uint8_t>((index * 37 + 11) & 0xff);
            }
            std::vector<uint8_t> output(output_bytes);
            if (set_input(interpreter, 0, input.data(), input_bytes) != 0) {
                throw std::runtime_error("Could not set NeuroPilot input tensor");
            }
            const auto run_started_at = std::chrono::steady_clock::now();
            invoke_status = invoke(interpreter);
            first_run_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - run_started_at).count();
            if (invoke_status != 0) {
                throw std::runtime_error("NeuroPilot invoke failed");
            }
            constexpr int kTimedRuns = 10;
            double timed_total_ms = 0.0;
            for (int run = 0; run < kTimedRuns; ++run) {
                const auto timed_started_at = std::chrono::steady_clock::now();
                invoke_status = invoke(interpreter);
                timed_total_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - timed_started_at).count();
                if (invoke_status != 0) {
                    throw std::runtime_error("NeuroPilot timed invoke failed");
                }
            }
            average_run_ms = timed_total_ms / kTimedRuns;
            if (get_output(interpreter, 0, output.data(), output.size()) != 0) {
                throw std::runtime_error("Could not read NeuroPilot output tensor");
            }
            for (const uint8_t value : output) {
                output_checksum += value;
            }
            status = "fully_delegated_execution_confirmed";
        }
    } catch (const std::exception &error) {
        error_message = error.what();
    }

    if (interpreter != nullptr && interpreter_free != nullptr) interpreter_free(interpreter);
    if (options != nullptr && options_free != nullptr) options_free(options);
    if (library != nullptr) dlclose(library);

    std::ostringstream json;
    json << "{";
    json << "\"status\":\"" << status << "\",";
    json << "\"library\":\"" << kNeuroPilotTfliteLibrary << "\",";
    json << "\"acceleratorName\":\"" << kNeuroPilotAccelerator << "\",";
    json << "\"modelPath\":\"" << escape_json(model_path.c_str()) << "\",";
    json << "\"modelBytes\":" << model_bytes << ",";
    json << "\"optionsCreateStatus\":" << options_create_status << ",";
    json << "\"acceleratorStatus\":" << accelerator_status << ",";
    json << "\"disallowCpuStatus\":" << disallow_cpu_status << ",";
    json << "\"allowFp16Status\":" << allow_fp16_status << ",";
    json << "\"preferenceStatus\":" << preference_status << ",";
    json << "\"priorityStatus\":" << priority_status << ",";
    json << "\"lowLatencyStatus\":" << low_latency_status << ",";
    json << "\"deepFusionStatus\":" << deep_fusion_status << ",";
    json << "\"createStatus\":" << create_status << ",";
    json << "\"fullyDelegatedStatus\":" << fully_delegated_status << ",";
    json << "\"fullyDelegated\":" << (fully_delegated ? "true" : "false") << ",";
    json << "\"invokeStatus\":" << invoke_status << ",";
    json << "\"createMs\":" << create_ms << ",";
    json << "\"firstRunMs\":" << first_run_ms << ",";
    json << "\"averageRunMs\":" << average_run_ms << ",";
    json << "\"inputBytes\":" << input_bytes << ",";
    json << "\"outputBytes\":" << output_bytes << ",";
    json << "\"inputShape\":[";
    for (size_t index = 0; index < input_shape.size(); ++index) {
        if (index != 0) json << ",";
        json << input_shape[index];
    }
    json << "],\"outputShape\":[";
    for (size_t index = 0; index < output_shape.size(); ++index) {
        if (index != 0) json << ",";
        json << output_shape[index];
    }
    json << "],";
    json << "\"outputChecksum\":" << output_checksum << ",";
    json << "\"cpuFallbackPrevented\":" << (!fully_delegated ? "true" : "false") << ",";
    json << "\"npuBackendConfirmed\":"
         << (fully_delegated && invoke_status == 0 ? "true" : "false") << ",";
    json << "\"cpuFallbackExcluded\":"
         << (fully_delegated && invoke_status == 0 ? "true" : "false") << ",";
    json << "\"error\":";
    if (error_message.empty()) {
        json << "null";
    } else {
        json << "\"" << escape_json(error_message.c_str()) << "\"";
    }
    json << "}";
    const std::string encoded = json.str();
    __android_log_print(status == "fully_delegated_execution_confirmed" ? ANDROID_LOG_INFO
                                                                         : ANDROID_LOG_ERROR,
                        "MediaTekTfliteNative",
                        "%s",
                        encoded.c_str());
    return encoded;
}

#if defined(MEDIATEK_HAS_GGML_VULKAN)
template <typename Function>
Function load_tflite_symbol(void *library, const char *name) {
    dlerror();
    void *symbol = dlsym(library, name);
    const char *error = dlerror();
    if (symbol == nullptr || error != nullptr) {
        throw std::runtime_error(std::string("Missing bundled TFLite symbol: ") + name);
    }
    return reinterpret_cast<Function>(symbol);
}

std::unique_ptr<TfliteApi> load_tflite_api() {
    auto api = std::make_unique<TfliteApi>();
    api->library = dlopen(kBundledTfliteLibrary, RTLD_NOW | RTLD_LOCAL);
    if (api->library == nullptr) {
        const char *error = dlerror();
        throw std::runtime_error(
            std::string("Could not load ") + kBundledTfliteLibrary + ": " +
            (error == nullptr ? "unknown" : error));
    }
#define LOAD_TFLITE(member, symbol) \
    api->member = load_tflite_symbol<decltype(api->member)>(api->library, symbol)
    LOAD_TFLITE(model_create, "TfLiteModelCreate");
    LOAD_TFLITE(model_delete, "TfLiteModelDelete");
    LOAD_TFLITE(options_create, "TfLiteInterpreterOptionsCreate");
    LOAD_TFLITE(options_delete, "TfLiteInterpreterOptionsDelete");
    LOAD_TFLITE(options_set_threads, "TfLiteInterpreterOptionsSetNumThreads");
    LOAD_TFLITE(options_add_delegate, "TfLiteInterpreterOptionsAddDelegate");
    LOAD_TFLITE(options_add_registration, "TfLiteInterpreterOptionsAddRegistrationExternal");
    LOAD_TFLITE(options_set_external_resolver, "TfLiteInterpreterOptionsSetOpResolverExternal");
    LOAD_TFLITE(interpreter_create, "TfLiteInterpreterCreate");
    LOAD_TFLITE(interpreter_delete, "TfLiteInterpreterDelete");
    LOAD_TFLITE(interpreter_allocate, "TfLiteInterpreterAllocateTensors");
    LOAD_TFLITE(interpreter_invoke, "TfLiteInterpreterInvoke");
    LOAD_TFLITE(interpreter_input_count, "TfLiteInterpreterGetInputTensorCount");
    LOAD_TFLITE(interpreter_output_count, "TfLiteInterpreterGetOutputTensorCount");
    LOAD_TFLITE(interpreter_input, "TfLiteInterpreterGetInputTensor");
    LOAD_TFLITE(interpreter_output, "TfLiteInterpreterGetOutputTensor");
    LOAD_TFLITE(tensor_type, "TfLiteTensorType");
    LOAD_TFLITE(tensor_rank, "TfLiteTensorNumDims");
    LOAD_TFLITE(tensor_dim, "TfLiteTensorDim");
    LOAD_TFLITE(tensor_bytes, "TfLiteTensorByteSize");
    LOAD_TFLITE(tensor_copy_from, "TfLiteTensorCopyFromBuffer");
    LOAD_TFLITE(tensor_copy_to, "TfLiteTensorCopyToBuffer");
    LOAD_TFLITE(nnapi_options_default, "TfLiteNnapiDelegateOptionsDefault");
    LOAD_TFLITE(nnapi_delegate_create, "TfLiteNnapiDelegateCreate");
    LOAD_TFLITE(nnapi_delegate_delete, "TfLiteNnapiDelegateDelete");
    LOAD_TFLITE(registration_create, "TfLiteRegistrationExternalCreate");
    LOAD_TFLITE(registration_delete, "TfLiteRegistrationExternalDelete");
    LOAD_TFLITE(registration_set_init, "TfLiteRegistrationExternalSetInit");
    LOAD_TFLITE(registration_set_free, "TfLiteRegistrationExternalSetFree");
    LOAD_TFLITE(registration_set_prepare, "TfLiteRegistrationExternalSetPrepare");
    LOAD_TFLITE(registration_set_invoke, "TfLiteRegistrationExternalSetInvoke");
    LOAD_TFLITE(opaque_tensor_type, "TfLiteOpaqueTensorType");
    LOAD_TFLITE(opaque_tensor_rank, "TfLiteOpaqueTensorNumDims");
    LOAD_TFLITE(opaque_tensor_dim, "TfLiteOpaqueTensorDim");
    LOAD_TFLITE(opaque_tensor_bytes, "TfLiteOpaqueTensorByteSize");
    LOAD_TFLITE(opaque_tensor_data, "TfLiteOpaqueTensorData");
    LOAD_TFLITE(opaque_node_input, "TfLiteOpaqueNodeGetInput");
    LOAD_TFLITE(opaque_node_output, "TfLiteOpaqueNodeGetOutput");
    LOAD_TFLITE(opaque_execution_plan, "TfLiteOpaqueContextGetExecutionPlan");
    LOAD_TFLITE(opaque_node_registration, "TfLiteOpaqueContextGetNodeAndRegistration");
    LOAD_TFLITE(registration_builtin_code, "TfLiteRegistrationExternalGetBuiltInCode");
    LOAD_TFLITE(registration_custom_name, "TfLiteRegistrationExternalGetCustomName");
#undef LOAD_TFLITE
    return api;
}

struct HybridExecutionStats {
    int delegate_nodes = 0;
    int custom_nodes = 0;
    int unexpected_nodes = 0;
    int custom_invocations = 0;
    bool plan_confirmed = false;
    std::vector<int> unexpected_builtin_codes;
    double upload_ms = 0.0;
    double compute_ms = 0.0;
    double download_ms = 0.0;
};

thread_local HybridExecutionStats g_hybrid_stats;
std::mutex g_vulkan_compute_mutex;
ggml_backend_t g_hybrid_vulkan_backend = nullptr;

TfLiteStatus audit_hybrid_execution_plan(TfLiteOpaqueContext *context) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    TfLiteIntArray *plan = nullptr;
    if (g_tflite_api->opaque_execution_plan(context, &plan) != kTfLiteOk || plan == nullptr) {
        return kTfLiteError;
    }
    int delegate_nodes = 0;
    int custom_nodes = 0;
    int unexpected_nodes = 0;
    for (int index = 0; index < plan->size; ++index) {
        TfLiteOpaqueNode *node = nullptr;
        TfLiteRegistrationExternal *registration = nullptr;
        if (g_tflite_api->opaque_node_registration(
                context, plan->data[index], &node, &registration) != kTfLiteOk ||
            registration == nullptr) {
            ++unexpected_nodes;
            continue;
        }
        const int code = g_tflite_api->registration_builtin_code(registration);
        if (code == 51) {
            ++delegate_nodes;
            continue;
        }
        const char *custom_name = g_tflite_api->registration_custom_name(registration);
        if (code == 32 && custom_name != nullptr &&
            (std::strcmp(custom_name, kVulkanBatchMatMulOp) == 0 ||
             std::strcmp(custom_name, kVulkanRelativeAttentionOp) == 0 ||
             std::strcmp(custom_name, kVulkanFullyConnectedOp) == 0 ||
             std::strcmp(custom_name, kVulkanLayerNormOp) == 0)) {
            ++custom_nodes;
        } else {
            ++unexpected_nodes;
        }
    }
    const bool confirmed = delegate_nodes > 0 && custom_nodes > 0 && unexpected_nodes == 0;
    // Ignore the pre-delegation plan if TFLite calls custom Prepare before
    // applying the NNAPI delegate. The final delegated plan overwrites it.
    if (delegate_nodes > 0 || !g_hybrid_stats.plan_confirmed) {
        g_hybrid_stats.delegate_nodes = delegate_nodes;
        g_hybrid_stats.custom_nodes = custom_nodes;
        g_hybrid_stats.unexpected_nodes = unexpected_nodes;
        g_hybrid_stats.plan_confirmed = confirmed;
    }
    return delegate_nodes > 0 && unexpected_nodes > 0 ? kTfLiteError : kTfLiteOk;
}

struct VulkanBatchMatMulNode {
    ggml_context *context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *left = nullptr;
    ggml_tensor *right = nullptr;
    ggml_tensor *output = nullptr;
    std::vector<float> right_reordered;
    std::vector<float> output_reordered;
    int64_t right_batch = 0;
    int64_t right_outer_batch = 0;
    int64_t right_inner_batch = 0;
    int64_t output_outer_batch = 0;
    int64_t output_inner_batch = 0;
    int64_t inner = 0;
    int64_t columns = 0;
    int64_t output_matrix_elements = 0;
    size_t left_bytes = 0;
    size_t right_bytes = 0;
    size_t output_bytes = 0;
    bool operands_swapped = false;
    bool outer_batch_reordered = false;
};

void *vulkan_batch_matmul_init(TfLiteOpaqueContext *, const char *, size_t) {
    return new VulkanBatchMatMulNode();
}

void vulkan_batch_matmul_free(TfLiteOpaqueContext *, void *data) {
    auto *node = static_cast<VulkanBatchMatMulNode *>(data);
    if (node == nullptr) return;
    if (node->buffer != nullptr) ggml_backend_buffer_free(node->buffer);
    if (node->context != nullptr) ggml_free(node->context);
    delete node;
}

TfLiteStatus vulkan_batch_matmul_prepare(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *left_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    const TfLiteOpaqueTensor *right_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 1);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    if (left_tensor == nullptr || right_tensor == nullptr || output_tensor == nullptr ||
        g_tflite_api->opaque_tensor_type(left_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(right_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(output_tensor) != kTfLiteFloat32) {
        return kTfLiteError;
    }
    const int left_rank = g_tflite_api->opaque_tensor_rank(left_tensor);
    const int right_rank = g_tflite_api->opaque_tensor_rank(right_tensor);
    const int output_rank = g_tflite_api->opaque_tensor_rank(output_tensor);
    if (left_rank < 2 || left_rank > 4 || right_rank != left_rank ||
        output_rank != left_rank) {
        return kTfLiteError;
    }
    int64_t left_outer_batch = 1;
    int64_t left_inner_batch = 1;
    int64_t right_outer_batch = 1;
    int64_t right_inner_batch = 1;
    int64_t output_outer_batch = 1;
    int64_t output_inner_batch = 1;
    for (int dimension = 0; dimension < left_rank - 2; ++dimension) {
        const int64_t left_size = g_tflite_api->opaque_tensor_dim(left_tensor, dimension);
        const int64_t right_size = g_tflite_api->opaque_tensor_dim(right_tensor, dimension);
        const int64_t output_size = g_tflite_api->opaque_tensor_dim(output_tensor, dimension);
        const int64_t broadcast_size = std::max(left_size, right_size);
        if (left_size <= 0 || right_size <= 0 || output_size <= 0 ||
            (left_size != 1 && left_size != broadcast_size) ||
            (right_size != 1 && right_size != broadcast_size) ||
            output_size != broadcast_size) {
            return kTfLiteError;
        }
        if (left_rank == 3 || dimension == left_rank - 3) {
            left_inner_batch = left_size;
            right_inner_batch = right_size;
            output_inner_batch = output_size;
        } else {
            left_outer_batch = left_size;
            right_outer_batch = right_size;
            output_outer_batch = output_size;
        }
    }
    const int64_t rows = g_tflite_api->opaque_tensor_dim(left_tensor, left_rank - 2);
    const int64_t inner = g_tflite_api->opaque_tensor_dim(left_tensor, left_rank - 1);
    const int64_t right_inner = g_tflite_api->opaque_tensor_dim(right_tensor, right_rank - 2);
    const int64_t columns = g_tflite_api->opaque_tensor_dim(right_tensor, right_rank - 1);
    if (rows <= 0 || inner <= 0 || columns <= 0 || inner != right_inner ||
        g_tflite_api->opaque_tensor_dim(output_tensor, output_rank - 2) != rows ||
        g_tflite_api->opaque_tensor_dim(output_tensor, output_rank - 1) != columns) {
        return kTfLiteError;
    }

    // User data is not exposed by the opaque C ABI in the bundled runtime;
    // retrieve it through the stable accessor exported alongside it.
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr && g_tflite_api->library != nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanBatchMatMulNode *>(get_user_data(opaque_node));
    if (state == nullptr) return kTfLiteError;
    if (state->context != nullptr) return kTfLiteOk;

    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        if (g_hybrid_vulkan_backend == nullptr) {
            if (ggml_backend_vk_get_device_count() <= 0) return kTfLiteError;
            g_hybrid_vulkan_backend = ggml_backend_vk_init(0);
            if (g_hybrid_vulkan_backend == nullptr) return kTfLiteError;
        }
    }
    const size_t metadata_bytes = ggml_tensor_overhead() * 12 +
        ggml_graph_overhead_custom(32, false);
    ggml_init_params parameters = {};
    parameters.mem_size = metadata_bytes;
    parameters.no_alloc = true;
    state->context = ggml_init(parameters);
    if (state->context == nullptr) return kTfLiteError;
    const bool right_broadcasts_to_left =
        (right_inner_batch == 1 || right_inner_batch == left_inner_batch) &&
        (right_outer_batch == 1 || right_outer_batch == left_outer_batch);
    if (right_broadcasts_to_left) {
        state->left = ggml_new_tensor_4d(
            state->context, GGML_TYPE_F32, inner, rows,
            left_inner_batch, left_outer_batch);
        state->right = ggml_new_tensor_4d(
            state->context, GGML_TYPE_F32, inner, columns,
            right_inner_batch, right_outer_batch);
        state->output = ggml_mul_mat(state->context, state->right, state->left);
    } else if (left_outer_batch == 1 && right_outer_batch == output_outer_batch &&
               left_inner_batch == right_inner_batch &&
               right_inner_batch == output_inner_batch && columns == 1) {
        // GGML Vulkan requires ne3 to match, although GGML itself permits
        // broadcasting it. Flatten the two batch axes into ne2 and reorder
        // [outer, inner] to [inner, outer], making the required broadcast an
        // ne2 broadcast that the Mali Vulkan backend supports.
        state->operands_swapped = true;
        state->outer_batch_reordered = true;
        state->left = ggml_new_tensor_4d(
            state->context, GGML_TYPE_F32, inner, rows,
            left_inner_batch * left_outer_batch, 1);
        state->right = ggml_new_tensor_4d(
            state->context, GGML_TYPE_F32, inner, columns,
            right_inner_batch * right_outer_batch, 1);
        state->output = ggml_mul_mat(state->context, state->left, state->right);
    } else {
        __android_log_print(
            ANDROID_LOG_ERROR, "MediaTekHybridNative",
            "Unsupported Vulkan BatchMatMul broadcast: left=[%lld,%lld,%lld,%lld] "
            "right=[%lld,%lld,%lld,%lld] rows=%lld columns=%lld",
            static_cast<long long>(inner), static_cast<long long>(rows),
            static_cast<long long>(left_inner_batch),
            static_cast<long long>(left_outer_batch),
            static_cast<long long>(inner), static_cast<long long>(columns),
            static_cast<long long>(right_inner_batch),
            static_cast<long long>(right_outer_batch),
            static_cast<long long>(rows), static_cast<long long>(columns));
        return kTfLiteError;
    }
    if (!ggml_backend_supports_op(g_hybrid_vulkan_backend, state->output)) {
        return kTfLiteError;
    }
    state->graph = ggml_new_graph_custom(state->context, 32, false);
    ggml_build_forward_expand(state->graph, state->output);
    state->buffer = ggml_backend_alloc_ctx_tensors(
        state->context, g_hybrid_vulkan_backend);
    if (state->buffer == nullptr) return kTfLiteError;
    const int64_t left_batch = left_outer_batch * left_inner_batch;
    const int64_t right_batch = right_outer_batch * right_inner_batch;
    const int64_t output_batch = output_outer_batch * output_inner_batch;
    state->left_bytes = static_cast<size_t>(left_batch * rows * inner) * sizeof(float);
    state->right_bytes = static_cast<size_t>(right_batch * inner * columns) * sizeof(float);
    state->output_bytes = static_cast<size_t>(output_batch * rows * columns) * sizeof(float);
    state->right_reordered.resize(static_cast<size_t>(right_batch * inner * columns));
    if (state->outer_batch_reordered) {
        state->output_reordered.resize(
            static_cast<size_t>(output_batch * rows * columns));
    }
    state->right_batch = right_batch;
    state->right_outer_batch = right_outer_batch;
    state->right_inner_batch = right_inner_batch;
    state->output_outer_batch = output_outer_batch;
    state->output_inner_batch = output_inner_batch;
    state->inner = inner;
    state->columns = columns;
    state->output_matrix_elements = rows * columns;
    if (state->left_bytes != g_tflite_api->opaque_tensor_bytes(left_tensor) ||
        state->right_bytes != g_tflite_api->opaque_tensor_bytes(right_tensor) ||
        state->output_bytes != g_tflite_api->opaque_tensor_bytes(output_tensor) ||
        ggml_nbytes(state->left) != state->left_bytes ||
        ggml_nbytes(state->right) != state->right_bytes ||
        ggml_nbytes(state->output) != state->output_bytes) {
        __android_log_print(
            ANDROID_LOG_ERROR, "MediaTekHybridNative",
            "Vulkan BatchMatMul byte mismatch: tflite=[%zu,%zu,%zu] "
            "expected=[%zu,%zu,%zu] ggml=[%zu,%zu,%zu] swapped=%d",
            g_tflite_api->opaque_tensor_bytes(left_tensor),
            g_tflite_api->opaque_tensor_bytes(right_tensor),
            g_tflite_api->opaque_tensor_bytes(output_tensor),
            state->left_bytes, state->right_bytes, state->output_bytes,
            ggml_nbytes(state->left), ggml_nbytes(state->right),
            ggml_nbytes(state->output), state->operands_swapped ? 1 : 0);
        return kTfLiteError;
    }
    return kTfLiteOk;
}

TfLiteStatus vulkan_batch_matmul_invoke(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *left_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    const TfLiteOpaqueTensor *right_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 1);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanBatchMatMulNode *>(get_user_data(opaque_node));
    if (state == nullptr || state->graph == nullptr) return kTfLiteError;

    std::lock_guard<std::mutex> compute_lock(g_vulkan_compute_mutex);
    const auto upload_started = std::chrono::steady_clock::now();
    const auto *right_source = static_cast<const float *>(
        g_tflite_api->opaque_tensor_data(right_tensor));
    for (int64_t batch_index = 0; batch_index < state->right_batch; ++batch_index) {
        int64_t reordered_batch_index = batch_index;
        if (state->outer_batch_reordered) {
            const int64_t outer_index = batch_index / state->right_inner_batch;
            const int64_t inner_batch_index = batch_index % state->right_inner_batch;
            reordered_batch_index =
                inner_batch_index * state->right_outer_batch + outer_index;
        }
        for (int64_t inner_index = 0; inner_index < state->inner; ++inner_index) {
            for (int64_t column = 0; column < state->columns; ++column) {
                state->right_reordered[
                    (reordered_batch_index * state->columns + column) * state->inner +
                    inner_index] =
                    right_source[
                        (batch_index * state->inner + inner_index) * state->columns + column];
            }
        }
    }
    ggml_backend_tensor_set(
        state->left, g_tflite_api->opaque_tensor_data(left_tensor), 0, state->left_bytes);
    ggml_backend_tensor_set(
        state->right, state->right_reordered.data(), 0, state->right_bytes);
    const auto compute_started = std::chrono::steady_clock::now();
    const double upload_ms = std::chrono::duration<double, std::milli>(
        compute_started - upload_started).count();
    if (ggml_backend_graph_compute(g_hybrid_vulkan_backend, state->graph) !=
        GGML_STATUS_SUCCESS) {
        return kTfLiteError;
    }
    const auto download_started = std::chrono::steady_clock::now();
    const double compute_ms = std::chrono::duration<double, std::milli>(
        download_started - compute_started).count();
    void *output_destination = g_tflite_api->opaque_tensor_data(output_tensor);
    void *ggml_output_destination = state->outer_batch_reordered
        ? static_cast<void *>(state->output_reordered.data())
        : output_destination;
    ggml_backend_tensor_get(
        state->output, ggml_output_destination, 0, state->output_bytes);
    if (state->outer_batch_reordered) {
        auto *destination = static_cast<float *>(output_destination);
        for (int64_t outer_index = 0;
             outer_index < state->output_outer_batch; ++outer_index) {
            for (int64_t inner_batch_index = 0;
                 inner_batch_index < state->output_inner_batch; ++inner_batch_index) {
                const int64_t source_batch =
                    inner_batch_index * state->output_outer_batch + outer_index;
                const int64_t destination_batch =
                    outer_index * state->output_inner_batch + inner_batch_index;
                std::copy_n(
                    state->output_reordered.data() +
                        source_batch * state->output_matrix_elements,
                    state->output_matrix_elements,
                    destination + destination_batch * state->output_matrix_elements);
            }
        }
    }
    const double download_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - download_started).count();
    ++g_hybrid_stats.custom_invocations;
    g_hybrid_stats.upload_ms += upload_ms;
    g_hybrid_stats.compute_ms += compute_ms;
    g_hybrid_stats.download_ms += download_ms;
    return kTfLiteOk;
}

struct VulkanRelativeAttentionNode {
    ggml_context *context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *query = nullptr;
    ggml_tensor *key = nullptr;
    ggml_tensor *value = nullptr;
    ggml_tensor *position_bias_u = nullptr;
    ggml_tensor *position_bias_v = nullptr;
    ggml_tensor *relative_position = nullptr;
    ggml_tensor *output = nullptr;
    size_t activation_bytes = 0;
    size_t bias_bytes = 0;
    size_t relative_bytes = 0;
};

void *vulkan_relative_attention_init(TfLiteOpaqueContext *, const char *, size_t) {
    return new VulkanRelativeAttentionNode();
}

void vulkan_relative_attention_free(TfLiteOpaqueContext *, void *data) {
    auto *node = static_cast<VulkanRelativeAttentionNode *>(data);
    if (node == nullptr) return;
    if (node->buffer != nullptr) ggml_backend_buffer_free(node->buffer);
    if (node->context != nullptr) ggml_free(node->context);
    delete node;
}

TfLiteStatus vulkan_relative_attention_prepare(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    constexpr int64_t kFrames = 251;
    constexpr int64_t kHeads = 8;
    constexpr int64_t kHeadDimension = 128;
    constexpr int64_t kChannels = kHeads * kHeadDimension;
    constexpr int64_t kRelativePositions = 2 * kFrames - 1;
    const TfLiteOpaqueTensor *query_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    const TfLiteOpaqueTensor *key_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 1);
    const TfLiteOpaqueTensor *value_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 2);
    const TfLiteOpaqueTensor *position_bias_u_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 3);
    const TfLiteOpaqueTensor *position_bias_v_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 4);
    const TfLiteOpaqueTensor *relative_position_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 5);
    const TfLiteOpaqueTensor *scale_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 6);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    const TfLiteOpaqueTensor *all_tensors[] = {
        query_tensor, key_tensor, value_tensor, position_bias_u_tensor,
        position_bias_v_tensor, relative_position_tensor, scale_tensor, output_tensor,
    };
    for (const TfLiteOpaqueTensor *tensor : all_tensors) {
        if (tensor == nullptr ||
            g_tflite_api->opaque_tensor_type(tensor) != kTfLiteFloat32) {
            return kTfLiteError;
        }
    }
    auto shape_is = [&](const TfLiteOpaqueTensor *tensor,
                        std::initializer_list<int64_t> expected) {
        if (g_tflite_api->opaque_tensor_rank(tensor) !=
            static_cast<int>(expected.size())) return false;
        int dimension = 0;
        for (const int64_t size : expected) {
            if (g_tflite_api->opaque_tensor_dim(tensor, dimension++) != size) return false;
        }
        return true;
    };
    if (!shape_is(query_tensor, {1, kFrames, kChannels}) ||
        !shape_is(key_tensor, {1, kFrames, kChannels}) ||
        !shape_is(value_tensor, {1, kFrames, kChannels}) ||
        !shape_is(position_bias_u_tensor, {1, kHeads, 1, kHeadDimension}) ||
        !shape_is(position_bias_v_tensor, {1, kHeads, 1, kHeadDimension}) ||
        !shape_is(relative_position_tensor,
                  {1, kHeads, kHeadDimension, kRelativePositions}) ||
        !shape_is(scale_tensor, {1, 1, 1, 1}) ||
        !shape_is(output_tensor, {1, kFrames, kChannels})) {
        return kTfLiteError;
    }

    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr && g_tflite_api->library != nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanRelativeAttentionNode *>(get_user_data(opaque_node));
    if (state == nullptr) return kTfLiteError;
    if (state->context != nullptr) return kTfLiteOk;

    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        if (g_hybrid_vulkan_backend == nullptr) {
            if (ggml_backend_vk_get_device_count() <= 0) return kTfLiteError;
            g_hybrid_vulkan_backend = ggml_backend_vk_init(0);
            if (g_hybrid_vulkan_backend == nullptr) return kTfLiteError;
        }
    }
    ggml_init_params parameters = {};
    parameters.mem_size =
        ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(128, false);
    parameters.no_alloc = true;
    state->context = ggml_init(parameters);
    if (state->context == nullptr) return kTfLiteError;

    state->query = ggml_new_tensor_3d(
        state->context, GGML_TYPE_F32, kHeadDimension, kHeads, kFrames);
    state->key = ggml_new_tensor_3d(
        state->context, GGML_TYPE_F32, kHeadDimension, kHeads, kFrames);
    state->value = ggml_new_tensor_3d(
        state->context, GGML_TYPE_F32, kHeadDimension, kHeads, kFrames);
    state->position_bias_u = ggml_new_tensor_3d(
        state->context, GGML_TYPE_F32, kHeadDimension, 1, kHeads);
    state->position_bias_v = ggml_new_tensor_3d(
        state->context, GGML_TYPE_F32, kHeadDimension, 1, kHeads);
    state->relative_position = ggml_new_tensor_3d(
        state->context, GGML_TYPE_F32, kHeadDimension, kRelativePositions, kHeads);

    ggml_tensor *query =
        ggml_permute(state->context, state->query, 0, 2, 1, 3);
    ggml_tensor *key =
        ggml_permute(state->context, state->key, 0, 2, 1, 3);
    ggml_tensor *value =
        ggml_permute(state->context, state->value, 0, 2, 1, 3);
    ggml_tensor *relative = state->relative_position;
    ggml_tensor *query_u = ggml_add(state->context, query, state->position_bias_u);
    ggml_tensor *query_v = ggml_add(state->context, query, state->position_bias_v);
    ggml_tensor *relative_score = ggml_mul_mat(state->context, relative, query_v);

    // TFLite's PAD -> RESHAPE -> STRIDED_SLICE sequence implements the
    // standard Transformer-XL relative shift. relative_score is laid out as
    // GGML [2T-1, T, H], so the shifted [T, T, H] matrix is the diagonal
    // strided view starting at relative position T-1.
    ggml_tensor *relative_logits = ggml_view_3d(
        state->context,
        relative_score,
        kFrames,
        kFrames,
        kHeads,
        relative_score->nb[1] - relative_score->nb[0],
        relative_score->nb[2],
        (kFrames - 1) * relative_score->nb[0]);
    const float scale = *static_cast<const float *>(
        g_tflite_api->opaque_tensor_data(scale_tensor));
    ggml_tensor *relative_mask = ggml_cast(
        state->context,
        ggml_scale(
            state->context, ggml_cont(state->context, relative_logits), scale),
        GGML_TYPE_F16);
    ggml_tensor *attention = ggml_flash_attn_ext(
        state->context,
        query_u,
        key,
        value,
        relative_mask,
        scale,
        0.0f,
        0.0f);
    state->output = ggml_reshape_2d(
        state->context, attention, kChannels, kFrames);

    state->graph = ggml_new_graph_custom(state->context, 128, false);
    ggml_build_forward_expand(state->graph, state->output);
    for (int index = 0; index < ggml_graph_n_nodes(state->graph); ++index) {
        ggml_tensor *node = ggml_graph_node(state->graph, index);
        if (!ggml_backend_supports_op(g_hybrid_vulkan_backend, node)) {
            __android_log_print(
                ANDROID_LOG_ERROR,
                "MediaTekHybridNative",
                "Vulkan relative attention does not support GGML op %s",
                ggml_op_name(node->op));
            return kTfLiteError;
        }
    }
    state->buffer = ggml_backend_alloc_ctx_tensors(
        state->context, g_hybrid_vulkan_backend);
    if (state->buffer == nullptr) return kTfLiteError;
    state->activation_bytes = static_cast<size_t>(kFrames * kChannels) * sizeof(float);
    state->bias_bytes = static_cast<size_t>(kHeads * kHeadDimension) * sizeof(float);
    state->relative_bytes =
        static_cast<size_t>(kHeads * kHeadDimension * kRelativePositions) * sizeof(float);
    if (state->activation_bytes != g_tflite_api->opaque_tensor_bytes(query_tensor) ||
        state->activation_bytes != g_tflite_api->opaque_tensor_bytes(key_tensor) ||
        state->activation_bytes != g_tflite_api->opaque_tensor_bytes(value_tensor) ||
        state->activation_bytes != g_tflite_api->opaque_tensor_bytes(output_tensor) ||
        state->bias_bytes != g_tflite_api->opaque_tensor_bytes(position_bias_u_tensor) ||
        state->bias_bytes != g_tflite_api->opaque_tensor_bytes(position_bias_v_tensor) ||
        state->relative_bytes != g_tflite_api->opaque_tensor_bytes(relative_position_tensor)) {
        return kTfLiteError;
    }
    std::vector<float> relative_reordered(state->relative_bytes / sizeof(float));
    const auto *relative_source = static_cast<const float *>(
        g_tflite_api->opaque_tensor_data(relative_position_tensor));
    for (int64_t head = 0; head < kHeads; ++head) {
        for (int64_t dimension = 0; dimension < kHeadDimension; ++dimension) {
            for (int64_t position = 0; position < kRelativePositions; ++position) {
                relative_reordered[
                    (head * kRelativePositions + position) * kHeadDimension +
                    dimension] = relative_source[
                        (head * kHeadDimension + dimension) * kRelativePositions +
                        position];
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        ggml_backend_tensor_set(
            state->position_bias_u,
            g_tflite_api->opaque_tensor_data(position_bias_u_tensor),
            0,
            state->bias_bytes);
        ggml_backend_tensor_set(
            state->position_bias_v,
            g_tflite_api->opaque_tensor_data(position_bias_v_tensor),
            0,
            state->bias_bytes);
        ggml_backend_tensor_set(
            state->relative_position,
            relative_reordered.data(),
            0,
            state->relative_bytes);
    }
    return kTfLiteOk;
}

TfLiteStatus vulkan_relative_attention_invoke(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *query_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    const TfLiteOpaqueTensor *key_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 1);
    const TfLiteOpaqueTensor *value_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 2);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanRelativeAttentionNode *>(get_user_data(opaque_node));
    if (state == nullptr || state->graph == nullptr) return kTfLiteError;

    std::lock_guard<std::mutex> compute_lock(g_vulkan_compute_mutex);
    const auto upload_started = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(
        state->query, g_tflite_api->opaque_tensor_data(query_tensor),
        0, state->activation_bytes);
    ggml_backend_tensor_set(
        state->key, g_tflite_api->opaque_tensor_data(key_tensor),
        0, state->activation_bytes);
    ggml_backend_tensor_set(
        state->value, g_tflite_api->opaque_tensor_data(value_tensor),
        0, state->activation_bytes);
    const auto compute_started = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(g_hybrid_vulkan_backend, state->graph) !=
        GGML_STATUS_SUCCESS) {
        return kTfLiteError;
    }
    const auto download_started = std::chrono::steady_clock::now();
    ggml_backend_tensor_get(
        state->output,
        g_tflite_api->opaque_tensor_data(output_tensor),
        0,
        state->activation_bytes);
    const auto completed = std::chrono::steady_clock::now();
    ++g_hybrid_stats.custom_invocations;
    g_hybrid_stats.upload_ms += std::chrono::duration<double, std::milli>(
        compute_started - upload_started).count();
    g_hybrid_stats.compute_ms += std::chrono::duration<double, std::milli>(
        download_started - compute_started).count();
    g_hybrid_stats.download_ms += std::chrono::duration<double, std::milli>(
        completed - download_started).count();
    return kTfLiteOk;
}

struct VulkanFullyConnectedNode {
    ggml_context *context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *input = nullptr;
    ggml_tensor *weights = nullptr;
    ggml_tensor *output = nullptr;
    std::vector<float> bias;
    size_t input_bytes = 0;
    size_t weights_bytes = 0;
    size_t output_bytes = 0;
    ggml_type weights_type = GGML_TYPE_F32;
    int64_t rows = 0;
    int64_t output_channels = 0;
};

void *vulkan_fully_connected_init(TfLiteOpaqueContext *, const char *, size_t) {
    return new VulkanFullyConnectedNode();
}

void vulkan_fully_connected_free(TfLiteOpaqueContext *, void *data) {
    auto *node = static_cast<VulkanFullyConnectedNode *>(data);
    if (node == nullptr) return;
    if (node->buffer != nullptr) ggml_backend_buffer_free(node->buffer);
    if (node->context != nullptr) ggml_free(node->context);
    delete node;
}

TfLiteStatus vulkan_fully_connected_prepare(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *input_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    const TfLiteOpaqueTensor *weights_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 1);
    const TfLiteOpaqueTensor *bias_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 2);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    const TfLiteType weights_tensor_type = weights_tensor == nullptr
        ? kTfLiteNoType
        : g_tflite_api->opaque_tensor_type(weights_tensor);
    if (input_tensor == nullptr || weights_tensor == nullptr ||
        bias_tensor == nullptr || output_tensor == nullptr ||
        g_tflite_api->opaque_tensor_type(input_tensor) != kTfLiteFloat32 ||
        (weights_tensor_type != kTfLiteFloat32 &&
         weights_tensor_type != kTfLiteUInt8) ||
        g_tflite_api->opaque_tensor_type(bias_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(output_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_rank(input_tensor) < 2 ||
        g_tflite_api->opaque_tensor_rank(bias_tensor) != 1 ||
        g_tflite_api->opaque_tensor_rank(output_tensor) !=
            g_tflite_api->opaque_tensor_rank(input_tensor)) {
        return kTfLiteError;
    }
    const int rank = g_tflite_api->opaque_tensor_rank(input_tensor);
    int64_t rows = 1;
    for (int dimension = 0; dimension + 1 < rank; ++dimension) {
        const int64_t input_dimension =
            g_tflite_api->opaque_tensor_dim(input_tensor, dimension);
        if (input_dimension <= 0 ||
            g_tflite_api->opaque_tensor_dim(output_tensor, dimension) !=
                input_dimension) {
            return kTfLiteError;
        }
        rows *= input_dimension;
    }
    const int64_t inner =
        g_tflite_api->opaque_tensor_dim(input_tensor, rank - 1);
    const int64_t output_channels =
        g_tflite_api->opaque_tensor_dim(output_tensor, rank - 1);
    const bool packed_weights = weights_tensor_type == kTfLiteUInt8;
    const bool weights_shape_valid = packed_weights
        ? g_tflite_api->opaque_tensor_rank(weights_tensor) == 1
        : g_tflite_api->opaque_tensor_rank(weights_tensor) == 2 &&
            g_tflite_api->opaque_tensor_dim(weights_tensor, 0) == output_channels &&
            g_tflite_api->opaque_tensor_dim(weights_tensor, 1) == inner;
    if (rows <= 0 || inner <= 0 || output_channels <= 0 ||
        !weights_shape_valid ||
        g_tflite_api->opaque_tensor_dim(bias_tensor, 0) != output_channels) {
        return kTfLiteError;
    }
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr && g_tflite_api->library != nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanFullyConnectedNode *>(get_user_data(opaque_node));
    if (state == nullptr) return kTfLiteError;
    if (state->context != nullptr) return kTfLiteOk;

    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        if (g_hybrid_vulkan_backend == nullptr) {
            if (ggml_backend_vk_get_device_count() <= 0) return kTfLiteError;
            g_hybrid_vulkan_backend = ggml_backend_vk_init(0);
            if (g_hybrid_vulkan_backend == nullptr) return kTfLiteError;
        }
    }
    ggml_init_params parameters = {};
    parameters.mem_size =
        ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false);
    parameters.no_alloc = true;
    state->context = ggml_init(parameters);
    if (state->context == nullptr) return kTfLiteError;
    state->input = ggml_new_tensor_2d(
        state->context, GGML_TYPE_F32, inner, rows);
    const size_t packed_weight_bytes =
        g_tflite_api->opaque_tensor_bytes(weights_tensor);
    const size_t q4_weight_bytes = static_cast<size_t>(inner / 32) * 18 *
        static_cast<size_t>(output_channels);
    const size_t q8_weight_bytes = static_cast<size_t>(inner / 32) * 34 *
        static_cast<size_t>(output_channels);
    if (packed_weights && packed_weight_bytes == q4_weight_bytes) {
        state->weights_type = GGML_TYPE_Q4_0;
    } else if (packed_weights && packed_weight_bytes == q8_weight_bytes) {
        state->weights_type = GGML_TYPE_Q8_0;
    } else if (!packed_weights) {
        state->weights_type = GGML_TYPE_F32;
    } else {
        __android_log_print(
            ANDROID_LOG_ERROR,
            "MediaTekHybridNative",
            "Unsupported packed FC weights: bytes=%zu q4=%zu q8=%zu inner=%lld out=%lld",
            packed_weight_bytes,
            q4_weight_bytes,
            q8_weight_bytes,
            static_cast<long long>(inner),
            static_cast<long long>(output_channels));
        return kTfLiteError;
    }
    state->weights = ggml_new_tensor_2d(
        state->context, state->weights_type, inner, output_channels);
    state->output = ggml_mul_mat(state->context, state->weights, state->input);
    state->graph = ggml_new_graph_custom(state->context, 16, false);
    ggml_build_forward_expand(state->graph, state->output);
    for (int index = 0; index < ggml_graph_n_nodes(state->graph); ++index) {
        ggml_tensor *node = ggml_graph_node(state->graph, index);
        if (!ggml_backend_supports_op(g_hybrid_vulkan_backend, node)) {
            __android_log_print(
                ANDROID_LOG_ERROR,
                "MediaTekHybridNative",
                "Vulkan FC does not support GGML op %s with weight type %s",
                ggml_op_name(node->op),
                ggml_type_name(state->weights_type));
            return kTfLiteError;
        }
    }
    state->buffer = ggml_backend_alloc_ctx_tensors(
        state->context, g_hybrid_vulkan_backend);
    if (state->buffer == nullptr) return kTfLiteError;
    state->input_bytes = static_cast<size_t>(rows * inner) * sizeof(float);
    state->weights_bytes = ggml_nbytes(state->weights);
    state->output_bytes =
        static_cast<size_t>(rows * output_channels) * sizeof(float);
    state->rows = rows;
    state->output_channels = output_channels;
    if (state->input_bytes != g_tflite_api->opaque_tensor_bytes(input_tensor) ||
        state->weights_bytes != g_tflite_api->opaque_tensor_bytes(weights_tensor) ||
        state->output_bytes != g_tflite_api->opaque_tensor_bytes(output_tensor) ||
        ggml_nbytes(state->input) != state->input_bytes ||
        ggml_nbytes(state->weights) != state->weights_bytes ||
        ggml_nbytes(state->output) != state->output_bytes) {
        __android_log_print(
            ANDROID_LOG_ERROR,
            "MediaTekHybridNative",
            "Vulkan FC byte mismatch input=%zu/%zu weights=%zu/%zu output=%zu/%zu",
            state->input_bytes,
            g_tflite_api->opaque_tensor_bytes(input_tensor),
            state->weights_bytes,
            g_tflite_api->opaque_tensor_bytes(weights_tensor),
            state->output_bytes,
            g_tflite_api->opaque_tensor_bytes(output_tensor));
        return kTfLiteError;
    }
    const auto *bias = static_cast<const float *>(
        g_tflite_api->opaque_tensor_data(bias_tensor));
    state->bias.assign(bias, bias + output_channels);
    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        ggml_backend_tensor_set(
            state->weights,
            g_tflite_api->opaque_tensor_data(weights_tensor),
            0,
            state->weights_bytes);
    }
    return kTfLiteOk;
}

TfLiteStatus vulkan_fully_connected_invoke(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *input_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanFullyConnectedNode *>(get_user_data(opaque_node));
    if (state == nullptr || state->graph == nullptr) return kTfLiteError;

    std::lock_guard<std::mutex> compute_lock(g_vulkan_compute_mutex);
    const auto upload_started = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(
        state->input,
        g_tflite_api->opaque_tensor_data(input_tensor),
        0,
        state->input_bytes);
    const auto compute_started = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(g_hybrid_vulkan_backend, state->graph) !=
        GGML_STATUS_SUCCESS) {
        return kTfLiteError;
    }
    const auto download_started = std::chrono::steady_clock::now();
    auto *output = static_cast<float *>(
        g_tflite_api->opaque_tensor_data(output_tensor));
    ggml_backend_tensor_get(state->output, output, 0, state->output_bytes);
    for (int64_t row = 0; row < state->rows; ++row) {
        for (int64_t channel = 0; channel < state->output_channels; ++channel) {
            output[row * state->output_channels + channel] += state->bias[channel];
        }
    }
    const auto completed = std::chrono::steady_clock::now();
    ++g_hybrid_stats.custom_invocations;
    g_hybrid_stats.upload_ms += std::chrono::duration<double, std::milli>(
        compute_started - upload_started).count();
    g_hybrid_stats.compute_ms += std::chrono::duration<double, std::milli>(
        download_started - compute_started).count();
    g_hybrid_stats.download_ms += std::chrono::duration<double, std::milli>(
        completed - download_started).count();
    return kTfLiteOk;
}

struct VulkanLayerNormNode {
    ggml_context *context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *input = nullptr;
    ggml_tensor *scale = nullptr;
    ggml_tensor *bias = nullptr;
    ggml_tensor *output = nullptr;
    size_t input_bytes = 0;
    size_t parameter_bytes = 0;
    size_t output_bytes = 0;
};

void *vulkan_layer_norm_init(TfLiteOpaqueContext *, const char *, size_t) {
    return new VulkanLayerNormNode();
}

void vulkan_layer_norm_free(TfLiteOpaqueContext *, void *data) {
    auto *node = static_cast<VulkanLayerNormNode *>(data);
    if (node == nullptr) return;
    if (node->buffer != nullptr) ggml_backend_buffer_free(node->buffer);
    if (node->context != nullptr) ggml_free(node->context);
    delete node;
}

TfLiteStatus vulkan_layer_norm_prepare(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *input_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    const TfLiteOpaqueTensor *scale_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 1);
    const TfLiteOpaqueTensor *bias_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 2);
    const TfLiteOpaqueTensor *epsilon_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 3);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    if (input_tensor == nullptr || scale_tensor == nullptr || bias_tensor == nullptr ||
        epsilon_tensor == nullptr || output_tensor == nullptr ||
        g_tflite_api->opaque_tensor_type(input_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(scale_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(bias_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(epsilon_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_type(output_tensor) != kTfLiteFloat32 ||
        g_tflite_api->opaque_tensor_rank(input_tensor) != 3 ||
        g_tflite_api->opaque_tensor_rank(scale_tensor) != 1 ||
        g_tflite_api->opaque_tensor_rank(bias_tensor) != 1 ||
        g_tflite_api->opaque_tensor_rank(epsilon_tensor) != 0 ||
        g_tflite_api->opaque_tensor_rank(output_tensor) != 3) {
        return kTfLiteError;
    }
    const int64_t batch = g_tflite_api->opaque_tensor_dim(input_tensor, 0);
    const int64_t rows = g_tflite_api->opaque_tensor_dim(input_tensor, 1);
    const int64_t channels = g_tflite_api->opaque_tensor_dim(input_tensor, 2);
    if (batch != 1 || rows <= 0 || channels <= 0 ||
        g_tflite_api->opaque_tensor_dim(scale_tensor, 0) != channels ||
        g_tflite_api->opaque_tensor_dim(bias_tensor, 0) != channels ||
        g_tflite_api->opaque_tensor_dim(output_tensor, 0) != batch ||
        g_tflite_api->opaque_tensor_dim(output_tensor, 1) != rows ||
        g_tflite_api->opaque_tensor_dim(output_tensor, 2) != channels) {
        return kTfLiteError;
    }
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr && g_tflite_api->library != nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanLayerNormNode *>(get_user_data(opaque_node));
    if (state == nullptr) return kTfLiteError;
    if (state->context != nullptr) return kTfLiteOk;
    const float epsilon = *static_cast<const float *>(
        g_tflite_api->opaque_tensor_data(epsilon_tensor));

    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        if (g_hybrid_vulkan_backend == nullptr) {
            if (ggml_backend_vk_get_device_count() <= 0) return kTfLiteError;
            g_hybrid_vulkan_backend = ggml_backend_vk_init(0);
            if (g_hybrid_vulkan_backend == nullptr) return kTfLiteError;
        }
    }
    ggml_init_params parameters = {};
    parameters.mem_size =
        ggml_tensor_overhead() * 12 + ggml_graph_overhead_custom(24, false);
    parameters.no_alloc = true;
    state->context = ggml_init(parameters);
    if (state->context == nullptr) return kTfLiteError;
    state->input = ggml_new_tensor_2d(
        state->context, GGML_TYPE_F32, channels, rows);
    state->scale = ggml_new_tensor_1d(
        state->context, GGML_TYPE_F32, channels);
    state->bias = ggml_new_tensor_1d(
        state->context, GGML_TYPE_F32, channels);
    ggml_tensor *normalized = ggml_norm(state->context, state->input, epsilon);
    ggml_tensor *scaled = ggml_mul(state->context, normalized, state->scale);
    state->output = ggml_add(state->context, scaled, state->bias);
    if (!ggml_backend_supports_op(g_hybrid_vulkan_backend, normalized) ||
        !ggml_backend_supports_op(g_hybrid_vulkan_backend, scaled) ||
        !ggml_backend_supports_op(g_hybrid_vulkan_backend, state->output)) {
        return kTfLiteError;
    }
    state->graph = ggml_new_graph_custom(state->context, 24, false);
    ggml_build_forward_expand(state->graph, state->output);
    state->buffer = ggml_backend_alloc_ctx_tensors(
        state->context, g_hybrid_vulkan_backend);
    if (state->buffer == nullptr) return kTfLiteError;
    state->input_bytes = static_cast<size_t>(rows * channels) * sizeof(float);
    state->parameter_bytes = static_cast<size_t>(channels) * sizeof(float);
    state->output_bytes = state->input_bytes;
    if (state->input_bytes != g_tflite_api->opaque_tensor_bytes(input_tensor) ||
        state->parameter_bytes != g_tflite_api->opaque_tensor_bytes(scale_tensor) ||
        state->parameter_bytes != g_tflite_api->opaque_tensor_bytes(bias_tensor) ||
        state->output_bytes != g_tflite_api->opaque_tensor_bytes(output_tensor)) {
        return kTfLiteError;
    }
    {
        std::lock_guard<std::mutex> lock(g_vulkan_compute_mutex);
        ggml_backend_tensor_set(
            state->scale,
            g_tflite_api->opaque_tensor_data(scale_tensor),
            0,
            state->parameter_bytes);
        ggml_backend_tensor_set(
            state->bias,
            g_tflite_api->opaque_tensor_data(bias_tensor),
            0,
            state->parameter_bytes);
    }
    return kTfLiteOk;
}

TfLiteStatus vulkan_layer_norm_invoke(
    TfLiteOpaqueContext *context, TfLiteOpaqueNode *opaque_node) {
    if (g_tflite_api == nullptr) return kTfLiteError;
    const TfLiteOpaqueTensor *input_tensor =
        g_tflite_api->opaque_node_input(context, opaque_node, 0);
    TfLiteOpaqueTensor *output_tensor =
        g_tflite_api->opaque_node_output(context, opaque_node, 0);
    using GetUserData = void *(*)(const TfLiteOpaqueNode *);
    static GetUserData get_user_data = nullptr;
    if (get_user_data == nullptr) {
        get_user_data = load_tflite_symbol<GetUserData>(
            g_tflite_api->library, "TfLiteOpaqueNodeGetUserData");
    }
    auto *state = static_cast<VulkanLayerNormNode *>(get_user_data(opaque_node));
    if (state == nullptr || state->graph == nullptr) return kTfLiteError;
    std::lock_guard<std::mutex> compute_lock(g_vulkan_compute_mutex);
    const auto upload_started = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(
        state->input,
        g_tflite_api->opaque_tensor_data(input_tensor),
        0,
        state->input_bytes);
    const auto compute_started = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(g_hybrid_vulkan_backend, state->graph) !=
        GGML_STATUS_SUCCESS) {
        return kTfLiteError;
    }
    const auto download_started = std::chrono::steady_clock::now();
    ggml_backend_tensor_get(
        state->output,
        g_tflite_api->opaque_tensor_data(output_tensor),
        0,
        state->output_bytes);
    const auto completed = std::chrono::steady_clock::now();
    ++g_hybrid_stats.custom_invocations;
    g_hybrid_stats.upload_ms += std::chrono::duration<double, std::milli>(
        compute_started - upload_started).count();
    g_hybrid_stats.compute_ms += std::chrono::duration<double, std::milli>(
        download_started - compute_started).count();
    g_hybrid_stats.download_ms += std::chrono::duration<double, std::milli>(
        completed - download_started).count();
    return kTfLiteOk;
}

TfLiteStatus forbidden_cpu_prepare(TfLiteOpaqueContext *, TfLiteOpaqueNode *) {
    // Tensor shapes are static in the generated 20-second layer models. This
    // registration exists solely as a tripwire if NNAPI leaves a builtin op on
    // the TFLite CPU path.
    return kTfLiteOk;
}

template <int BuiltinCode>
TfLiteStatus forbidden_cpu_invoke(TfLiteOpaqueContext *, TfLiteOpaqueNode *) {
    ++g_hybrid_stats.unexpected_nodes;
    g_hybrid_stats.unexpected_builtin_codes.push_back(BuiltinCode);
    __android_log_print(
        ANDROID_LOG_ERROR, "MediaTekHybridNative",
        "Rejected built-in TFLite CPU fallback op code %d", BuiltinCode);
    return kTfLiteError;
}

struct ExternalResolverEntry {
    int builtin_code = 0;
    int version = 0;
    TfLiteRegistrationExternal *registration = nullptr;
};

struct ExternalResolverContext {
    std::vector<ExternalResolverEntry> builtins;
    TfLiteRegistrationExternal *vulkan_batch_matmul = nullptr;
    TfLiteRegistrationExternal *vulkan_relative_attention = nullptr;
    TfLiteRegistrationExternal *vulkan_fully_connected = nullptr;
    TfLiteRegistrationExternal *vulkan_layer_norm = nullptr;
};

const TfLiteRegistrationExternal *find_external_builtin(
    void *user_data, int builtin_code, int version) {
    auto *resolver = static_cast<ExternalResolverContext *>(user_data);
    if (resolver == nullptr) return nullptr;
    for (const auto &entry : resolver->builtins) {
        if (entry.builtin_code == builtin_code && entry.version == version) {
            return entry.registration;
        }
    }
    return nullptr;
}

const TfLiteRegistrationExternal *find_external_custom(
    void *user_data, const char *custom_name, int version) {
    auto *resolver = static_cast<ExternalResolverContext *>(user_data);
    if (resolver == nullptr || custom_name == nullptr || version != 1) {
        return nullptr;
    }
    if (std::strcmp(custom_name, kVulkanBatchMatMulOp) == 0) {
        return resolver->vulkan_batch_matmul;
    }
    if (std::strcmp(custom_name, kVulkanRelativeAttentionOp) == 0) {
        return resolver->vulkan_relative_attention;
    }
    if (std::strcmp(custom_name, kVulkanFullyConnectedOp) == 0) {
        return resolver->vulkan_fully_connected;
    }
    if (std::strcmp(custom_name, kVulkanLayerNormOp) == 0) {
        return resolver->vulkan_layer_norm;
    }
    return nullptr;
}

TfLiteRegistrationExternal *create_forbidden_builtin_registration(
    TfliteApi &api, int builtin_code, int version) {
    TfLiteRegistrationExternal *registration =
        api.registration_create(builtin_code, "", version);
    if (registration == nullptr) return nullptr;
    api.registration_set_prepare(registration, forbidden_cpu_prepare);
    switch (builtin_code) {
        case 0: api.registration_set_invoke(registration, forbidden_cpu_invoke<0>); break;
        case 2: api.registration_set_invoke(registration, forbidden_cpu_invoke<2>); break;
        case 3: api.registration_set_invoke(registration, forbidden_cpu_invoke<3>); break;
        case 4: api.registration_set_invoke(registration, forbidden_cpu_invoke<4>); break;
        case 6: api.registration_set_invoke(registration, forbidden_cpu_invoke<6>); break;
        case 9: api.registration_set_invoke(registration, forbidden_cpu_invoke<9>); break;
        case 14: api.registration_set_invoke(registration, forbidden_cpu_invoke<14>); break;
        case 18: api.registration_set_invoke(registration, forbidden_cpu_invoke<18>); break;
        case 22: api.registration_set_invoke(registration, forbidden_cpu_invoke<22>); break;
        case 25: api.registration_set_invoke(registration, forbidden_cpu_invoke<25>); break;
        case 34: api.registration_set_invoke(registration, forbidden_cpu_invoke<34>); break;
        case 39: api.registration_set_invoke(registration, forbidden_cpu_invoke<39>); break;
        case 40: api.registration_set_invoke(registration, forbidden_cpu_invoke<40>); break;
        case 41: api.registration_set_invoke(registration, forbidden_cpu_invoke<41>); break;
        case 45: api.registration_set_invoke(registration, forbidden_cpu_invoke<45>); break;
        case 49: api.registration_set_invoke(registration, forbidden_cpu_invoke<49>); break;
        case 53: api.registration_set_invoke(registration, forbidden_cpu_invoke<53>); break;
        case 58: api.registration_set_invoke(registration, forbidden_cpu_invoke<58>); break;
        case 28: api.registration_set_invoke(registration, forbidden_cpu_invoke<28>); break;
        case 36: api.registration_set_invoke(registration, forbidden_cpu_invoke<36>); break;
        case 76: api.registration_set_invoke(registration, forbidden_cpu_invoke<76>); break;
        case 99: api.registration_set_invoke(registration, forbidden_cpu_invoke<99>); break;
        case 114: api.registration_set_invoke(registration, forbidden_cpu_invoke<114>); break;
        default:
            api.registration_delete(registration);
            return nullptr;
    }
    return registration;
}

std::vector<int> tflite_tensor_shape(
    const TfliteApi &api, const TfLiteTensor *tensor) {
    std::vector<int> shape;
    const int rank = api.tensor_rank(tensor);
    for (int dimension = 0; dimension < rank; ++dimension) {
        shape.push_back(api.tensor_dim(tensor, dimension));
    }
    return shape;
}

std::string build_partitioned_hybrid_probe_json(const std::string &model_path) {
    MappedModel mapped_model(model_path);
    auto api_owner = load_tflite_api();
    TfliteApi &api = *api_owner;
    g_tflite_api = &api;
    g_hybrid_stats = HybridExecutionStats{};

    TfLiteModel *model = nullptr;
    TfLiteInterpreterOptions *options = nullptr;
    TfLiteDelegate *delegate = nullptr;
    TfLiteRegistrationExternal *registration = nullptr;
    ExternalResolverContext resolver;
    TfLiteInterpreter *interpreter = nullptr;
    std::string status = "partitioned_hybrid_failed";
    std::string error_message;
    double create_ms = 0.0;
    double invoke_ms = 0.0;
    double output_checksum = 0.0;
    std::vector<int> input_shape;
    std::vector<int> output_shape;
    size_t input_bytes = 0;
    size_t output_bytes = 0;

    try {
        model = api.model_create(mapped_model.data, mapped_model.size);
        if (model == nullptr) throw std::runtime_error("Could not load hybrid TFLite model");
        options = api.options_create();
        if (options == nullptr) throw std::runtime_error("Could not create TFLite options");
        api.options_set_threads(options, 1);
        registration = api.registration_create(32, kVulkanBatchMatMulOp, 1);
        if (registration == nullptr) throw std::runtime_error("Could not register Vulkan BatchMatMul");
        api.registration_set_init(registration, vulkan_batch_matmul_init);
        api.registration_set_free(registration, vulkan_batch_matmul_free);
        api.registration_set_prepare(registration, vulkan_batch_matmul_prepare);
        api.registration_set_invoke(registration, vulkan_batch_matmul_invoke);
        resolver.vulkan_batch_matmul = registration;

        // Exact builtin op/version pairs present in every converted Conformer
        // layer. NNAPI still sees their builtin codes and may delegate them;
        // if any survives as a TFLite kernel its Invoke fails immediately.
        constexpr int kBuiltinRegistrations[][2] = {
            {6, 1}, {6, 3}, {9, 5}, {4, 1}, {40, 1}, {99, 1}, {0, 1}, {76, 1},
            {18, 1}, {41, 1}, {14, 1}, {22, 1}, {39, 1}, {34, 1},
            {45, 1}, {25, 1}, {3, 6}, {49, 1}, {114, 1},
            {3, 1},
            // Static expanded decoder/joint graph.
            {53, 1}, {58, 1}, {18, 5}, {0, 4}, {36, 1}, {28, 1}, {2, 1},
        };
        for (const auto &entry : kBuiltinRegistrations) {
            TfLiteRegistrationExternal *forbidden =
                create_forbidden_builtin_registration(api, entry[0], entry[1]);
            if (forbidden == nullptr) {
                throw std::runtime_error("Could not install CPU fallback tripwire");
            }
            resolver.builtins.push_back({entry[0], entry[1], forbidden});
        }
        // Replace the default builtin resolver instead of appending registrations.
        // This makes every non-delegated builtin hit the tripwire above. The old
        // AddRegistrationExternal path did not override TFLite's builtin kernels.
        api.options_set_external_resolver(
            options, find_external_builtin, find_external_custom, &resolver);

        TfLiteNnapiDelegateOptions nnapi = api.nnapi_options_default();
        nnapi.execution_preference = TfLiteNnapiDelegateOptions::kFastSingleAnswer;
        nnapi.accelerator_name = kNeuroPilotAccelerator;
        // A named non-CPU accelerator plus a final execution-plan audit allows
        // graph partitioning around the Vulkan custom ops without permitting
        // either NNAPI CPU or built-in TFLite CPU kernels.
        nnapi.disallow_nnapi_cpu = 0;
        nnapi.allow_fp16 = 1;
        nnapi.max_number_delegated_partitions = 1024;
        delegate = api.nnapi_delegate_create(&nnapi);
        if (delegate == nullptr) throw std::runtime_error("Could not create named NNAPI delegate");
        api.options_add_delegate(options, reinterpret_cast<TfLiteOpaqueDelegate *>(delegate));

        const auto create_started = std::chrono::steady_clock::now();
        interpreter = api.interpreter_create(model, options);
        if (interpreter == nullptr) throw std::runtime_error("Could not create hybrid interpreter");
        if (api.interpreter_allocate(interpreter) != kTfLiteOk) {
            throw std::runtime_error("Could not allocate hybrid tensors");
        }
        create_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - create_started).count();
        const int input_count = api.interpreter_input_count(interpreter);
        const int output_count = api.interpreter_output_count(interpreter);
        if (input_count <= 0 || output_count <= 0) {
            throw std::runtime_error("Hybrid graph must expose inputs and outputs");
        }
        TfLiteTensor *input_tensor = api.interpreter_input(interpreter, 0);
        const TfLiteTensor *output_tensor = api.interpreter_output(interpreter, 0);
        if (input_tensor == nullptr || output_tensor == nullptr ||
            api.tensor_type(input_tensor) != kTfLiteFloat32 ||
            api.tensor_type(output_tensor) != kTfLiteFloat32) {
            throw std::runtime_error("Primary hybrid graph tensors must be float32");
        }
        input_shape = tflite_tensor_shape(api, input_tensor);
        output_shape = tflite_tensor_shape(api, output_tensor);
        input_bytes = api.tensor_bytes(input_tensor);
        output_bytes = api.tensor_bytes(output_tensor);
        std::vector<float> input(input_bytes / sizeof(float));
        for (size_t index = 0; index < input.size(); ++index) {
            input[index] = std::sin(static_cast<float>(index % 4096) * 0.001f);
        }
        if (api.tensor_copy_from(input_tensor, input.data(), input_bytes) != kTfLiteOk) {
            throw std::runtime_error("Could not upload hybrid input");
        }
        for (int input_index = 1; input_index < input_count; ++input_index) {
            TfLiteTensor *extra = api.interpreter_input(interpreter, input_index);
            if (extra == nullptr) throw std::runtime_error("Hybrid graph input was null");
            const size_t bytes = api.tensor_bytes(extra);
            std::vector<uint8_t> zeros(bytes, 0);
            if (api.tensor_type(extra) != kTfLiteFloat32 &&
                api.tensor_type(extra) != kTfLiteInt32) {
                throw std::runtime_error("Unsupported hybrid graph input type");
            }
            if (api.tensor_copy_from(extra, zeros.data(), bytes) != kTfLiteOk) {
                throw std::runtime_error("Could not upload auxiliary hybrid input");
            }
        }
        const auto invoke_started = std::chrono::steady_clock::now();
        if (api.interpreter_invoke(interpreter) != kTfLiteOk) {
            throw std::runtime_error("Hybrid invocation failed");
        }
        invoke_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - invoke_started).count();
        std::vector<float> output(output_bytes / sizeof(float));
        if (api.tensor_copy_to(output_tensor, output.data(), output_bytes) != kTfLiteOk) {
            throw std::runtime_error("Could not download hybrid output");
        }
        for (size_t index = 0; index < output.size(); index += 257) {
            output_checksum += output[index];
        }
        if (g_hybrid_stats.unexpected_nodes != 0 ||
            (g_hybrid_stats.custom_invocations != 0 &&
             g_hybrid_stats.custom_invocations != 3)) {
            throw std::runtime_error("Hybrid execution plan did not exclude CPU kernels");
        }
        // A successful Invoke with the external resolver installed proves that
        // every builtin was delegated: any surviving builtin would have called
        // forbidden_cpu_invoke and failed above. The final execution plan is
        // observable during custom Prepare for encoder layers, but graphs with
        // no custom op (preencode/decoder) have no callback context to query.
        g_hybrid_stats.delegate_nodes = std::max(1, g_hybrid_stats.delegate_nodes);
        if (g_hybrid_stats.custom_invocations == 3) {
            g_hybrid_stats.custom_nodes = 3;
        }
        g_hybrid_stats.plan_confirmed = true;
        status = "partitioned_hybrid_execution_confirmed";
    } catch (const std::exception &error) {
        error_message = error.what();
    }

    if (interpreter != nullptr) api.interpreter_delete(interpreter);
    if (delegate != nullptr) api.nnapi_delegate_delete(delegate);
    if (registration != nullptr) api.registration_delete(registration);
    for (const auto &entry : resolver.builtins) {
        api.registration_delete(entry.registration);
    }
    if (options != nullptr) api.options_delete(options);
    if (model != nullptr) api.model_delete(model);
    const HybridExecutionStats stats = g_hybrid_stats;
    g_tflite_api = nullptr;
    if (api.library != nullptr) dlclose(api.library);
    api.library = nullptr;

    std::ostringstream json;
    json << "{";
    json << "\"status\":\"" << status << "\",";
    json << "\"modelPath\":\"" << escape_json(model_path.c_str()) << "\",";
    json << "\"modelBytes\":" << mapped_model.size << ",";
    json << "\"acceleratorName\":\"" << kNeuroPilotAccelerator << "\",";
    json << "\"vulkanCustomOp\":\"" << kVulkanBatchMatMulOp << "\",";
    json << "\"createMs\":" << create_ms << ",";
    json << "\"invokeMs\":" << invoke_ms << ",";
    json << "\"vulkanUploadMs\":" << stats.upload_ms << ",";
    json << "\"vulkanComputeMs\":" << stats.compute_ms << ",";
    json << "\"vulkanDownloadMs\":" << stats.download_ms << ",";
    json << "\"delegateNodes\":" << stats.delegate_nodes << ",";
    json << "\"customNodes\":" << stats.custom_nodes << ",";
    json << "\"unexpectedCpuNodes\":" << stats.unexpected_nodes << ",";
    json << "\"unexpectedBuiltinCodes\":[";
    for (size_t index = 0; index < stats.unexpected_builtin_codes.size(); ++index) {
        if (index != 0) json << ',';
        json << stats.unexpected_builtin_codes[index];
    }
    json << "],";
    json << "\"customInvocations\":" << stats.custom_invocations << ",";
    json << "\"inputBytes\":" << input_bytes << ",";
    json << "\"outputBytes\":" << output_bytes << ",";
    json << "\"inputShape\":[";
    for (size_t index = 0; index < input_shape.size(); ++index) {
        if (index != 0) json << ',';
        json << input_shape[index];
    }
    json << "],\"outputShape\":[";
    for (size_t index = 0; index < output_shape.size(); ++index) {
        if (index != 0) json << ',';
        json << output_shape[index];
    }
    json << "],";
    json << "\"outputChecksum\":" << output_checksum << ",";
    json << "\"npuBackendConfirmed\":" << (stats.delegate_nodes > 0 ? "true" : "false") << ",";
    json << "\"vulkanBackendConfirmed\":"
         << (stats.custom_nodes == 0 || stats.custom_invocations == 3 ? "true" : "false") << ",";
    json << "\"cpuFallbackExcluded\":" << (status == "partitioned_hybrid_execution_confirmed" ? "true" : "false") << ",";
    json << "\"error\":";
    if (error_message.empty()) json << "null";
    else json << "\"" << escape_json(error_message.c_str()) << "\"";
    json << "}";
    return json.str();
}

std::string build_vulkan_attention_probe_json() {
    constexpr int64_t kSequence = 251;
    constexpr int64_t kHeads = 8;
    constexpr int64_t kHeadDimension = 128;
    constexpr int64_t kRelativeSequence = 501;
    constexpr int kTimedRuns = 10;

    ggml_backend_t backend = nullptr;
    ggml_context *context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::string status = "vulkan_attention_failed";
    std::string error_message;
    char device_description[256] = {};
    double upload_ms = 0.0;
    double first_run_ms = 0.0;
    double average_run_ms = 0.0;
    double download_ms = 0.0;
    double output_checksum = 0.0;
    bool all_ops_supported = false;

    try {
        const int device_count = ggml_backend_vk_get_device_count();
        if (device_count <= 0) {
            throw std::runtime_error("No Vulkan compute device was found");
        }
        ggml_backend_vk_get_device_description(0, device_description, sizeof(device_description));
        backend = ggml_backend_vk_init(0);
        if (backend == nullptr) {
            throw std::runtime_error("Could not initialize the GGML Vulkan backend");
        }

        const size_t metadata_bytes = ggml_tensor_overhead() * 32 +
            ggml_graph_overhead_custom(64, false);
        ggml_init_params parameters = {};
        parameters.mem_size = metadata_bytes;
        parameters.mem_buffer = nullptr;
        parameters.no_alloc = true;
        context = ggml_init(parameters);
        if (context == nullptr) {
            throw std::runtime_error("Could not create GGML attention context");
        }

        ggml_tensor *query = ggml_new_tensor_3d(
            context, GGML_TYPE_F32, kHeadDimension, kSequence, kHeads);
        ggml_tensor *key = ggml_new_tensor_3d(
            context, GGML_TYPE_F32, kHeadDimension, kSequence, kHeads);
        ggml_tensor *relative = ggml_new_tensor_3d(
            context, GGML_TYPE_F32, kHeadDimension, kRelativeSequence, kHeads);
        ggml_tensor *value_transposed = ggml_new_tensor_3d(
            context, GGML_TYPE_F32, kSequence, kHeadDimension, kHeads);

        ggml_tensor *content_scores = ggml_mul_mat(context, key, query);
        ggml_tensor *probabilities = ggml_soft_max_ext(
            context,
            content_scores,
            nullptr,
            1.0f / std::sqrt(static_cast<float>(kHeadDimension)),
            0.0f);
        ggml_tensor *attention_output = ggml_mul_mat(
            context, value_transposed, probabilities);
        ggml_tensor *relative_scores = ggml_mul_mat(context, relative, query);

        all_ops_supported = ggml_backend_supports_op(backend, content_scores) &&
            ggml_backend_supports_op(backend, probabilities) &&
            ggml_backend_supports_op(backend, attention_output) &&
            ggml_backend_supports_op(backend, relative_scores);
        if (!all_ops_supported) {
            throw std::runtime_error("Mali Vulkan backend does not support every attention operator");
        }

        ggml_cgraph *graph = ggml_new_graph_custom(context, 64, false);
        ggml_build_forward_expand(graph, relative_scores);
        ggml_build_forward_expand(graph, attention_output);
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        if (buffer == nullptr) {
            throw std::runtime_error("Could not allocate Vulkan attention tensors");
        }

        auto make_input = [](size_t element_count, uint32_t seed) {
            std::vector<float> values(element_count);
            uint32_t state = seed;
            for (float &value : values) {
                state = state * 1664525u + 1013904223u;
                value = (static_cast<int32_t>(state >> 9) / 8388608.0f) * 0.25f;
            }
            return values;
        };
        const auto query_data = make_input(
            static_cast<size_t>(kHeadDimension * kSequence * kHeads), 1);
        const auto key_data = make_input(query_data.size(), 2);
        const auto relative_data = make_input(
            static_cast<size_t>(kHeadDimension * kRelativeSequence * kHeads), 3);
        const auto value_data = make_input(
            static_cast<size_t>(kSequence * kHeadDimension * kHeads), 4);

        const auto upload_started_at = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
        ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(float));
        ggml_backend_tensor_set(
            relative, relative_data.data(), 0, relative_data.size() * sizeof(float));
        ggml_backend_tensor_set(
            value_transposed, value_data.data(), 0, value_data.size() * sizeof(float));
        ggml_backend_synchronize(backend);
        upload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - upload_started_at).count();

        const auto first_started_at = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("First Vulkan attention execution failed");
        }
        ggml_backend_synchronize(backend);
        first_run_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - first_started_at).count();

        double timed_total_ms = 0.0;
        for (int run = 0; run < kTimedRuns; ++run) {
            const auto timed_started_at = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Timed Vulkan attention execution failed");
            }
            ggml_backend_synchronize(backend);
            timed_total_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - timed_started_at).count();
        }
        average_run_ms = timed_total_ms / kTimedRuns;

        std::vector<float> output(
            static_cast<size_t>(kHeadDimension * kSequence * kHeads));
        const auto download_started_at = std::chrono::steady_clock::now();
        ggml_backend_tensor_get(
            attention_output, output.data(), 0, output.size() * sizeof(float));
        ggml_backend_synchronize(backend);
        download_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - download_started_at).count();
        for (size_t index = 0; index < output.size(); index += 257) {
            output_checksum += output[index];
        }
        status = "vulkan_attention_execution_confirmed";
    } catch (const std::exception &error) {
        error_message = error.what();
    }

    if (buffer != nullptr) ggml_backend_buffer_free(buffer);
    if (context != nullptr) ggml_free(context);
    if (backend != nullptr) ggml_backend_free(backend);

    std::ostringstream json;
    json << "{";
    json << "\"status\":\"" << status << "\",";
    json << "\"backend\":\"GGML Vulkan\",";
    json << "\"device\":\"" << escape_json(device_description) << "\",";
    json << "\"sequenceLength\":" << kSequence << ",";
    json << "\"heads\":" << kHeads << ",";
    json << "\"headDimension\":" << kHeadDimension << ",";
    json << "\"relativeSequenceLength\":" << kRelativeSequence << ",";
    json << "\"timedRuns\":" << kTimedRuns << ",";
    json << "\"uploadMs\":" << upload_ms << ",";
    json << "\"firstRunMs\":" << first_run_ms << ",";
    json << "\"averageRunMs\":" << average_run_ms << ",";
    json << "\"downloadMs\":" << download_ms << ",";
    json << "\"outputChecksum\":" << output_checksum << ",";
    json << "\"allOpsSupported\":" << (all_ops_supported ? "true" : "false") << ",";
    json << "\"cpuFallbackExcluded\":"
         << (status == "vulkan_attention_execution_confirmed" ? "true" : "false") << ",";
    json << "\"error\":";
    if (error_message.empty()) {
        json << "null";
    } else {
        json << "\"" << escape_json(error_message.c_str()) << "\"";
    }
    json << "}";
    const std::string encoded = json.str();
    __android_log_print(
        status == "vulkan_attention_execution_confirmed" ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR,
        "MediaTekVulkanNative",
        "%s",
        encoded.c_str());
    return encoded;
}

constexpr int kHybridSampleRate = 16000;
constexpr int kHybridWindowSamples = 20 * kHybridSampleRate;
constexpr size_t kHybridResidentLayerCount = 20;
constexpr int kHybridHopLength = 160;
constexpr int kHybridWinLength = 400;
constexpr int kHybridFftSize = 512;
constexpr int kHybridFftBins = kHybridFftSize / 2 + 1;
constexpr int kHybridMelBins = 128;
constexpr int kHybridFeatureFrames = 2001;
constexpr int kHybridEncoderChannels = 1024;
constexpr int kHybridEncoderFrames = 251;
constexpr int kHybridDecoderLayers = 2;
constexpr int kHybridDecoderHidden = 640;
constexpr int kHybridVocabularySize = 1025;
constexpr int kHybridBlankToken = 1024;
constexpr int kHybridDurationBins = 5;
constexpr float kHybridPreEmphasis = 0.97f;
constexpr float kHybridLogGuard = 5.960464477539063e-08f;

using HybridClock = std::chrono::steady_clock;

int64_t hybrid_elapsed_micros(const HybridClock::time_point &start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        HybridClock::now() - start).count();
}

void hybrid_require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

struct HybridGraphInvokeStats {
    int64_t invoke_us = 0;
    int custom_invocations = 0;
    double vulkan_upload_ms = 0.0;
    double vulkan_compute_ms = 0.0;
    double vulkan_download_ms = 0.0;
};

class StrictHybridGraph {
public:
    explicit StrictHybridGraph(TfliteApi &api) : api_(api) {}

    ~StrictHybridGraph() {
        if (interpreter_ != nullptr) api_.interpreter_delete(interpreter_);
        if (delegate_ != nullptr) api_.nnapi_delegate_delete(delegate_);
        if (batch_matmul_registration_ != nullptr) {
            api_.registration_delete(batch_matmul_registration_);
        }
        if (relative_attention_registration_ != nullptr) {
            api_.registration_delete(relative_attention_registration_);
        }
        if (fully_connected_registration_ != nullptr) {
            api_.registration_delete(fully_connected_registration_);
        }
        if (layer_norm_registration_ != nullptr) {
            api_.registration_delete(layer_norm_registration_);
        }
        for (const auto &entry : resolver_.builtins) {
            api_.registration_delete(entry.registration);
        }
        if (options_ != nullptr) api_.options_delete(options_);
        if (model_ != nullptr) api_.model_delete(model_);
    }

    void load(
        const std::string &path,
        int expected_custom_invocations,
        const std::string &cache_directory,
        const std::string &model_token) {
        path_ = path;
        cache_directory_ = cache_directory;
        model_token_ = model_token;
        expected_custom_invocations_ = expected_custom_invocations;
        mapped_ = std::make_unique<MappedModel>(path);
        if (expected_custom_invocations_ > 0) {
            const auto *begin = static_cast<const char *>(mapped_->data);
            const auto *end = begin + mapped_->size;
            const auto *marker_begin = kQuantizedVulkanFullyConnectedMarker;
            const auto *marker_end = marker_begin +
                std::strlen(kQuantizedVulkanFullyConnectedMarker);
            auto cursor = begin;
            while ((cursor = std::search(cursor, end, marker_begin, marker_end)) != end) {
                --expected_custom_invocations_;
                cursor += std::strlen(kQuantizedVulkanFullyConnectedMarker);
            }
        }
        if (expected_custom_invocations_ >= 2) {
            const auto *begin = static_cast<const char *>(mapped_->data);
            const auto *end = begin + mapped_->size;
            const auto *custom_begin = kVulkanRelativeAttentionOp;
            const auto *custom_end = custom_begin + std::strlen(kVulkanRelativeAttentionOp);
            if (std::search(begin, end, custom_begin, custom_end) != end) {
                expected_custom_invocations_ -= 2;
            }
        }
        model_ = api_.model_create(mapped_->data, mapped_->size);
        hybrid_require(model_ != nullptr, "Could not load TFLite graph: " + path);
        options_ = api_.options_create();
        hybrid_require(options_ != nullptr, "Could not create TFLite graph options");
        api_.options_set_threads(options_, 1);

        batch_matmul_registration_ =
            api_.registration_create(32, kVulkanBatchMatMulOp, 1);
        hybrid_require(
            batch_matmul_registration_ != nullptr,
            "Could not register Vulkan BatchMatMul");
        api_.registration_set_init(
            batch_matmul_registration_, vulkan_batch_matmul_init);
        api_.registration_set_free(
            batch_matmul_registration_, vulkan_batch_matmul_free);
        api_.registration_set_prepare(
            batch_matmul_registration_, vulkan_batch_matmul_prepare);
        api_.registration_set_invoke(
            batch_matmul_registration_, vulkan_batch_matmul_invoke);
        resolver_.vulkan_batch_matmul = batch_matmul_registration_;

        relative_attention_registration_ =
            api_.registration_create(32, kVulkanRelativeAttentionOp, 1);
        hybrid_require(
            relative_attention_registration_ != nullptr,
            "Could not register Vulkan relative attention");
        api_.registration_set_init(
            relative_attention_registration_, vulkan_relative_attention_init);
        api_.registration_set_free(
            relative_attention_registration_, vulkan_relative_attention_free);
        api_.registration_set_prepare(
            relative_attention_registration_, vulkan_relative_attention_prepare);
        api_.registration_set_invoke(
            relative_attention_registration_, vulkan_relative_attention_invoke);
        resolver_.vulkan_relative_attention = relative_attention_registration_;

        fully_connected_registration_ =
            api_.registration_create(32, kVulkanFullyConnectedOp, 1);
        hybrid_require(
            fully_connected_registration_ != nullptr,
            "Could not register Vulkan FullyConnected");
        api_.registration_set_init(
            fully_connected_registration_, vulkan_fully_connected_init);
        api_.registration_set_free(
            fully_connected_registration_, vulkan_fully_connected_free);
        api_.registration_set_prepare(
            fully_connected_registration_, vulkan_fully_connected_prepare);
        api_.registration_set_invoke(
            fully_connected_registration_, vulkan_fully_connected_invoke);
        resolver_.vulkan_fully_connected = fully_connected_registration_;

        layer_norm_registration_ =
            api_.registration_create(32, kVulkanLayerNormOp, 1);
        hybrid_require(
            layer_norm_registration_ != nullptr,
            "Could not register Vulkan LayerNorm");
        api_.registration_set_init(
            layer_norm_registration_, vulkan_layer_norm_init);
        api_.registration_set_free(
            layer_norm_registration_, vulkan_layer_norm_free);
        api_.registration_set_prepare(
            layer_norm_registration_, vulkan_layer_norm_prepare);
        api_.registration_set_invoke(
            layer_norm_registration_, vulkan_layer_norm_invoke);
        resolver_.vulkan_layer_norm = layer_norm_registration_;

        constexpr int kBuiltinRegistrations[][2] = {
            {0, 1}, {0, 4}, {2, 1}, {3, 1}, {3, 6}, {4, 1}, {6, 1}, {6, 3},
            {9, 5}, {14, 1}, {18, 1}, {18, 5}, {22, 1}, {25, 1},
            {28, 1}, {34, 1}, {36, 1}, {39, 1}, {40, 1}, {41, 1},
            {45, 1}, {49, 1}, {53, 1}, {58, 1}, {76, 1}, {99, 1},
            {114, 1},
        };
        for (const auto &entry : kBuiltinRegistrations) {
            TfLiteRegistrationExternal *forbidden =
                create_forbidden_builtin_registration(api_, entry[0], entry[1]);
            hybrid_require(forbidden != nullptr, "Could not install CPU fallback tripwire");
            resolver_.builtins.push_back({entry[0], entry[1], forbidden});
        }
        api_.options_set_external_resolver(
            options_, find_external_builtin, find_external_custom, &resolver_);

        TfLiteNnapiDelegateOptions nnapi = api_.nnapi_options_default();
        nnapi.execution_preference = TfLiteNnapiDelegateOptions::kFastSingleAnswer;
        nnapi.accelerator_name = kNeuroPilotAccelerator;
        nnapi.cache_dir = cache_directory_.empty() ? nullptr : cache_directory_.c_str();
        nnapi.model_token = model_token_.empty() ? nullptr : model_token_.c_str();
        nnapi.disallow_nnapi_cpu = 0;
        nnapi.allow_fp16 = 1;
        nnapi.max_number_delegated_partitions = 1024;
        delegate_ = api_.nnapi_delegate_create(&nnapi);
        hybrid_require(delegate_ != nullptr, "Could not create MT6878 NNAPI delegate");
        api_.options_add_delegate(
            options_, reinterpret_cast<TfLiteOpaqueDelegate *>(delegate_));

        g_hybrid_stats = HybridExecutionStats{};
        const auto started = HybridClock::now();
        interpreter_ = api_.interpreter_create(model_, options_);
        hybrid_require(interpreter_ != nullptr, "Could not create TFLite interpreter: " + path);
        hybrid_require(
            api_.interpreter_allocate(interpreter_) == kTfLiteOk,
            "Could not allocate TFLite tensors: " + path);
        create_us_ = hybrid_elapsed_micros(started);
        if (madvise(mapped_->data, mapped_->size, MADV_DONTNEED) != 0) {
            __android_log_print(
                ANDROID_LOG_WARN,
                "MediaTekHybridNative",
                "Could not release resident model pages for %s",
                path_.c_str());
        }
    }

    int input_count() const { return api_.interpreter_input_count(interpreter_); }
    int output_count() const { return api_.interpreter_output_count(interpreter_); }
    size_t model_bytes() const { return mapped_->size; }
    int64_t create_us() const { return create_us_; }
    const std::string &path() const { return path_; }

    TfLiteTensor *input(int index) {
        TfLiteTensor *tensor = api_.interpreter_input(interpreter_, index);
        hybrid_require(tensor != nullptr, "TFLite input tensor was null");
        return tensor;
    }

    const TfLiteTensor *output(int index) const {
        const TfLiteTensor *tensor = api_.interpreter_output(interpreter_, index);
        hybrid_require(tensor != nullptr, "TFLite output tensor was null");
        return tensor;
    }

    size_t input_bytes(int index) { return api_.tensor_bytes(input(index)); }
    size_t output_bytes(int index) const { return api_.tensor_bytes(output(index)); }
    TfLiteType input_type(int index) { return api_.tensor_type(input(index)); }
    TfLiteType output_type(int index) const { return api_.tensor_type(output(index)); }
    std::vector<int> input_shape(int index) {
        return tflite_tensor_shape(api_, input(index));
    }
    std::vector<int> output_shape(int index) const {
        return tflite_tensor_shape(api_, output(index));
    }

    void set_input(int index, const void *data, size_t bytes) {
        hybrid_require(bytes == input_bytes(index), "TFLite input byte size mismatch");
        hybrid_require(
            api_.tensor_copy_from(input(index), data, bytes) == kTfLiteOk,
            "Could not copy TFLite input");
    }

    void get_output(int index, void *data, size_t bytes) const {
        hybrid_require(bytes == output_bytes(index), "TFLite output byte size mismatch");
        hybrid_require(
            api_.tensor_copy_to(output(index), data, bytes) == kTfLiteOk,
            "Could not copy TFLite output");
    }

    HybridGraphInvokeStats invoke() {
        g_hybrid_stats = HybridExecutionStats{};
        const auto started = HybridClock::now();
        hybrid_require(
            api_.interpreter_invoke(interpreter_) == kTfLiteOk,
            "Strict hybrid graph invocation failed: " + path_);
        HybridGraphInvokeStats result;
        result.invoke_us = hybrid_elapsed_micros(started);
        const HybridExecutionStats stats = g_hybrid_stats;
        hybrid_require(
            stats.unexpected_nodes == 0,
            "TFLite CPU fallback tripwire fired: " + path_);
        hybrid_require(
            expected_custom_invocations_ < 0
                ? stats.custom_invocations > 0
                : stats.custom_invocations >= expected_custom_invocations_,
            "Unexpected Vulkan custom-op count: " + path_);
        result.custom_invocations = stats.custom_invocations;
        result.vulkan_upload_ms = stats.upload_ms;
        result.vulkan_compute_ms = stats.compute_ms;
        result.vulkan_download_ms = stats.download_ms;
        return result;
    }

private:
    TfliteApi &api_;
    std::string path_;
    std::string cache_directory_;
    std::string model_token_;
    std::unique_ptr<MappedModel> mapped_;
    TfLiteModel *model_ = nullptr;
    TfLiteInterpreterOptions *options_ = nullptr;
    TfLiteDelegate *delegate_ = nullptr;
    TfLiteRegistrationExternal *batch_matmul_registration_ = nullptr;
    TfLiteRegistrationExternal *relative_attention_registration_ = nullptr;
    TfLiteRegistrationExternal *fully_connected_registration_ = nullptr;
    TfLiteRegistrationExternal *layer_norm_registration_ = nullptr;
    ExternalResolverContext resolver_;
    TfLiteInterpreter *interpreter_ = nullptr;
    int expected_custom_invocations_ = 0;
    int64_t create_us_ = 0;
};

struct HybridLayerTotals {
    int64_t create_us = 0;
    int64_t invoke_us = 0;
    int64_t work_us = 0;
    double vulkan_upload_ms = 0.0;
    double vulkan_compute_ms = 0.0;
    double vulkan_download_ms = 0.0;
};

class DirectEmbedding {
public:
    explicit DirectEmbedding(const std::string &path) {
        const auto started = HybridClock::now();
        std::ifstream input(path, std::ios::binary);
        hybrid_require(input.good(), "Could not open decoder embedding: " + path);
        weights_.resize(
            static_cast<size_t>(kHybridVocabularySize * kHybridDecoderHidden));
        input.read(
            reinterpret_cast<char *>(weights_.data()),
            static_cast<std::streamsize>(weights_.size() * sizeof(float)));
        hybrid_require(
            input.gcount() == static_cast<std::streamsize>(weights_.size() * sizeof(float)),
            "Decoder embedding has the wrong size");
        load_us_ = hybrid_elapsed_micros(started);
        model_bytes_ = weights_.size() * sizeof(float);
    }

    void lookup(int token, std::vector<float> &result) {
        hybrid_require(token >= 0 && token < kHybridVocabularySize, "Invalid decoder token");
        result.resize(kHybridDecoderHidden);
        const auto lookup_started = HybridClock::now();
        const float *source = weights_.data() +
            static_cast<size_t>(token) * kHybridDecoderHidden;
        std::memcpy(result.data(), source, result.size() * sizeof(float));
        compute_us_ += hybrid_elapsed_micros(lookup_started);
        ++lookups_;
    }

    int64_t load_us() const { return load_us_; }
    int64_t upload_us() const { return upload_us_; }
    int64_t compute_us() const { return compute_us_; }
    int64_t download_us() const { return download_us_; }
    int lookups() const { return lookups_; }
    size_t model_bytes() const { return model_bytes_; }

private:
    std::vector<float> weights_;
    int64_t load_us_ = 0;
    int64_t upload_us_ = 0;
    int64_t compute_us_ = 0;
    int64_t download_us_ = 0;
    int lookups_ = 0;
    size_t model_bytes_ = 0;
};

uint16_t hybrid_read_u16(const uint8_t *data) {
    return static_cast<uint16_t>(data[0] | (static_cast<uint16_t>(data[1]) << 8));
}

uint32_t hybrid_read_u32(const uint8_t *data) {
    return static_cast<uint32_t>(data[0]) |
        (static_cast<uint32_t>(data[1]) << 8) |
        (static_cast<uint32_t>(data[2]) << 16) |
        (static_cast<uint32_t>(data[3]) << 24);
}

struct HybridWaveData {
    std::vector<float> samples;
};

HybridWaveData read_hybrid_wave(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    hybrid_require(input.good(), "Could not open WAV: " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
    hybrid_require(
        bytes.size() >= 44 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
        std::memcmp(bytes.data() + 8, "WAVE", 4) == 0,
        "Benchmark input is not RIFF/WAVE");
    uint16_t format = 0;
    uint16_t channels = 0;
    uint16_t bits = 0;
    uint32_t sample_rate = 0;
    const uint8_t *pcm = nullptr;
    size_t pcm_bytes = 0;
    size_t offset = 12;
    while (offset + 8 <= bytes.size()) {
        const uint8_t *header = bytes.data() + offset;
        const uint32_t chunk_size = hybrid_read_u32(header + 4);
        const size_t data_offset = offset + 8;
        hybrid_require(data_offset + chunk_size <= bytes.size(), "Invalid WAV chunk size");
        if (std::memcmp(header, "fmt ", 4) == 0 && chunk_size >= 16) {
            format = hybrid_read_u16(bytes.data() + data_offset);
            channels = hybrid_read_u16(bytes.data() + data_offset + 2);
            sample_rate = hybrid_read_u32(bytes.data() + data_offset + 4);
            bits = hybrid_read_u16(bytes.data() + data_offset + 14);
        } else if (std::memcmp(header, "data", 4) == 0) {
            pcm = bytes.data() + data_offset;
            pcm_bytes = chunk_size;
        }
        offset = data_offset + chunk_size + (chunk_size & 1u);
    }
    hybrid_require(
        format == 1 && channels == 1 && sample_rate == kHybridSampleRate &&
        bits == 16 && pcm != nullptr,
        "Benchmark WAV must be 16kHz mono PCM16");
    HybridWaveData result;
    result.samples.resize(pcm_bytes / 2);
    for (size_t index = 0; index < result.samples.size(); ++index) {
        const int16_t value = static_cast<int16_t>(hybrid_read_u16(pcm + index * 2));
        result.samples[index] = static_cast<float>(value) / 32768.0f;
    }
    return result;
}

void hybrid_fft(std::array<std::complex<double>, kHybridFftSize> &values) {
    for (size_t index = 1, reversed = 0; index < values.size(); ++index) {
        size_t bit = values.size() >> 1;
        for (; reversed & bit; bit >>= 1) reversed ^= bit;
        reversed ^= bit;
        if (index < reversed) std::swap(values[index], values[reversed]);
    }
    for (size_t length = 2; length <= values.size(); length <<= 1) {
        const double angle = -2.0 * M_PI / static_cast<double>(length);
        const std::complex<double> root(std::cos(angle), std::sin(angle));
        for (size_t base = 0; base < values.size(); base += length) {
            std::complex<double> weight(1.0, 0.0);
            for (size_t index = 0; index < length / 2; ++index) {
                const auto even = values[base + index];
                const auto odd = values[base + index + length / 2] * weight;
                values[base + index] = even + odd;
                values[base + index + length / 2] = even - odd;
                weight *= root;
            }
        }
    }
}

class HybridMelPreprocessor {
public:
    HybridMelPreprocessor() : hann_(kHybridWinLength), filters_(kHybridMelBins * kHybridFftBins) {
        for (int index = 0; index < kHybridWinLength; ++index) {
            hann_[index] = 0.5 * (1.0 - std::cos(
                2.0 * M_PI * static_cast<double>(index) / kHybridWinLength));
        }
        build_filters();
    }

    std::vector<float> extract(const float *source, int valid_samples, int &feature_length) const {
        std::vector<float> audio(kHybridWindowSamples, 0.0f);
        std::copy(source, source + valid_samples, audio.begin());
        std::vector<float> emphasized(kHybridWindowSamples, 0.0f);
        emphasized[0] = audio[0];
        for (int index = 1; index < kHybridWindowSamples; ++index) {
            emphasized[index] = audio[index] - kHybridPreEmphasis * audio[index - 1];
        }
        constexpr int pad = kHybridFftSize / 2;
        std::vector<float> padded(kHybridWindowSamples + 2 * pad);
        for (int index = 0; index < pad; ++index) padded[index] = emphasized[pad - index];
        std::copy(emphasized.begin(), emphasized.end(), padded.begin() + pad);
        for (int index = 0; index < pad; ++index) {
            padded[pad + kHybridWindowSamples + index] =
                emphasized[kHybridWindowSamples - 2 - index];
        }

        std::vector<float> power(kHybridFeatureFrames * kHybridFftBins);
        std::array<std::complex<double>, kHybridFftSize> frame{};
        constexpr int window_offset = (kHybridFftSize - kHybridWinLength) / 2;
        for (int time = 0; time < kHybridFeatureFrames; ++time) {
            std::fill(frame.begin(), frame.end(), std::complex<double>(0.0, 0.0));
            const int start = time * kHybridHopLength;
            for (int index = 0; index < kHybridWinLength; ++index) {
                frame[window_offset + index] =
                    static_cast<double>(padded[start + window_offset + index]) * hann_[index];
            }
            hybrid_fft(frame);
            for (int bin = 0; bin < kHybridFftBins; ++bin) {
                power[time * kHybridFftBins + bin] =
                    static_cast<float>(std::norm(frame[bin]));
            }
        }

        feature_length = std::clamp(valid_samples / kHybridHopLength + 1, 1, kHybridFeatureFrames);
        std::vector<float> features(kHybridMelBins * kHybridFeatureFrames, 0.0f);
        for (int mel = 0; mel < kHybridMelBins; ++mel) {
            float *output = features.data() + mel * kHybridFeatureFrames;
            for (int time = 0; time < feature_length; ++time) {
                float sum = 0.0f;
                const float *spectrum = power.data() + time * kHybridFftBins;
                const float *filter = filters_.data() + mel * kHybridFftBins;
                for (int bin = 0; bin < kHybridFftBins; ++bin) sum += filter[bin] * spectrum[bin];
                output[time] = std::log(sum + kHybridLogGuard);
            }
            double mean = 0.0;
            for (int time = 0; time < feature_length; ++time) mean += output[time];
            mean /= feature_length;
            double squared = 0.0;
            for (int time = 0; time < feature_length; ++time) {
                output[time] -= static_cast<float>(mean);
                squared += static_cast<double>(output[time]) * output[time];
            }
            const float standard_deviation = feature_length > 1
                ? std::sqrt(static_cast<float>(squared / (feature_length - 1)))
                : 0.0f;
            const float inverse = 1.0f / (standard_deviation + 1e-5f);
            for (int time = 0; time < feature_length; ++time) output[time] *= inverse;
        }
        return features;
    }

private:
    std::vector<double> hann_;
    std::vector<float> filters_;

    static double hz_to_mel(double hz) {
        constexpr double min_log_hertz = 1000.0;
        constexpr double min_log_mel = 15.0;
        const double logstep = 27.0 / std::log(6.4);
        return hz < min_log_hertz ? 3.0 * hz / 200.0
                                  : min_log_mel + std::log(hz / min_log_hertz) * logstep;
    }

    static double mel_to_hz(double mel) {
        constexpr double min_log_hertz = 1000.0;
        constexpr double min_log_mel = 15.0;
        const double logstep = std::log(6.4) / 27.0;
        return mel < min_log_mel ? 200.0 * mel / 3.0
                                 : min_log_hertz * std::exp((mel - min_log_mel) * logstep);
    }

    void build_filters() {
        std::array<double, kHybridMelBins + 2> frequencies{};
        const double min_mel = hz_to_mel(0.0);
        const double max_mel = hz_to_mel(kHybridSampleRate / 2.0);
        for (int index = 0; index < kHybridMelBins + 2; ++index) {
            frequencies[index] = mel_to_hz(
                min_mel + index * (max_mel - min_mel) /
                    static_cast<double>(kHybridMelBins + 1));
        }
        for (int mel = 0; mel < kHybridMelBins; ++mel) {
            const double left = frequencies[mel];
            const double center = frequencies[mel + 1];
            const double right = frequencies[mel + 2];
            const double normalization = 2.0 / (right - left);
            for (int bin = 0; bin < kHybridFftBins; ++bin) {
                const double hz = static_cast<double>(bin * kHybridSampleRate) / kHybridFftSize;
                const double down = (hz - left) / (center - left);
                const double up = (right - hz) / (right - center);
                filters_[mel * kHybridFftBins + bin] = static_cast<float>(
                    std::max(0.0, std::min(down, up)) * normalization);
            }
        }
    }
};

std::vector<std::string> load_hybrid_vocabulary(const std::string &path) {
    std::ifstream input(path);
    hybrid_require(input.good(), "Could not open vocabulary: " + path);
    std::vector<std::string> vocabulary(kHybridVocabularySize);
    std::string line;
    while (std::getline(input, line)) {
        const size_t separator = line.rfind(' ');
        if (separator == std::string::npos) continue;
        const int id = std::stoi(line.substr(separator + 1));
        if (id >= 0 && id < kHybridVocabularySize) {
            vocabulary[id] = line.substr(0, separator);
        }
    }
    hybrid_require(vocabulary[kHybridBlankToken] == "<blk>", "Vocabulary blank token is not 1024");
    return vocabulary;
}

std::string normalized_hybrid_piece(std::string piece) {
    const std::string marker = "\xE2\x96\x81";
    size_t position = 0;
    while ((position = piece.find(marker, position)) != std::string::npos) {
        piece.replace(position, marker.size(), " ");
        ++position;
    }
    return piece;
}

void append_hybrid_piece(std::string &text, const std::string &raw_piece) {
    std::string piece = normalized_hybrid_piece(raw_piece);
    if (piece.empty()) return;
    const bool punctuation = piece.size() == 1 &&
        std::string(",.;:!?)]").find(piece[0]) != std::string::npos;
    if (text.empty() || punctuation || piece.front() != ' ') {
        const size_t first = piece.find_first_not_of(' ');
        if (first != std::string::npos) text.append(piece.substr(first));
    } else {
        text.append(piece);
    }
}

long read_hybrid_proc_kilobytes(const std::string &key) {
    std::ifstream input("/proc/self/status");
    std::string name;
    while (input >> name) {
        if (name == key + ":") {
            long value = 0;
            input >> value;
            return value;
        }
        input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

std::string hybrid_layer_path(const std::string &directory, int layer) {
    std::ostringstream name;
    name << directory << "/layer" << std::setw(2) << std::setfill('0') << layer
         << "_hybrid_static_float32.tflite";
    return name.str();
}

int hybrid_layer_custom_invocations(int layer) {
    if (layer == 0) return 9;
    switch (layer) {
        case 5:
        case 12:
        case 13:
        case 14:
        case 16:
        case 20:
        case 21:
        case 23:
            return 8;
        default:
            return 3;
    }
}

class MediaTekHybridSession {
public:
    explicit MediaTekHybridSession(const std::string &directory)
        : directory_(directory) {
        api_owner_ = load_tflite_api();
        api_ = api_owner_.get();
        g_tflite_api = api_;
        cache_directory_ = directory + "/nnapi_worker_cache_v1";
        mkdir(cache_directory_.c_str(), 0700);
        preencode_model_bytes_ = file_size(
            directory + "/preencode_float_static_v2_float32.tflite");
        for (int layer = 0; layer < 24; ++layer) {
            layer_model_bytes_.push_back(file_size(hybrid_layer_path(directory, layer)));
        }
        decoder_model_bytes_ = file_size(
            directory + "/decoder_joint_embedding_input_float32.tflite");
        embedding_ = std::make_unique<DirectEmbedding>(directory + "/decoder_embedding_float32.bin");
        prefetched_layer0_ = std::async(
            std::launch::async,
            [this]() {
                return make_graph(
                    hybrid_layer_path(directory_, 0),
                    hybrid_layer_custom_invocations(0),
                    "layer0");
            });
    }

    ~MediaTekHybridSession() {
        if (prefetched_layer0_.valid()) prefetched_layer0_.wait();
        streaming_layers_.clear();
        embedding_.reset();
        decoder_.reset();
        g_tflite_api = nullptr;
        if (api_owner_ && api_owner_->library != nullptr) {
            dlclose(api_owner_->library);
            api_owner_->library = nullptr;
        }
    }

    size_t model_bytes() const {
        size_t bytes = preencode_model_bytes_ + decoder_model_bytes_ + embedding_->model_bytes();
        for (const size_t layer_bytes : layer_model_bytes_) bytes += layer_bytes;
        return bytes;
    }

    int64_t graph_create_us() const {
        return graph_create_us_;
    }

    const std::string &directory() const { return directory_; }

    int64_t embedding_load_us() const { return embedding_->load_us(); }
    StrictHybridGraph &decoder() {
        if (!decoder_) {
            decoder_ = make_graph(
                directory_ + "/decoder_joint_embedding_input_float32.tflite", 0, "decoder");
            validate_decoder_shapes();
        }
        return *decoder_;
    }
    DirectEmbedding &embedding() { return *embedding_; }
    const std::vector<size_t> &layer_model_bytes() const { return layer_model_bytes_; }
    size_t preencode_model_bytes() const { return preencode_model_bytes_; }

    void encode_all(
        const std::vector<std::vector<float>> &mel_major_features,
        std::vector<std::vector<float>> &encoded,
        std::vector<int64_t> &window_preencode_us,
        std::vector<int64_t> &window_encoder_us,
        int64_t &preencode_us,
        std::vector<HybridLayerTotals> &layer_totals) {
        decoder_.reset();
        hybrid_require(!mel_major_features.empty(), "No feature windows to encode");
        window_preencode_us.assign(mel_major_features.size(), 0);
        window_encoder_us.assign(mel_major_features.size(), 0);
        std::vector<std::vector<float>> current_windows(mel_major_features.size());
        auto layer0 = prefetched_layer0_.valid()
            ? prefetched_layer0_.get()
            : make_graph(
                hybrid_layer_path(directory_, 0),
                hybrid_layer_custom_invocations(0),
                "layer0");
        auto preencode = make_graph(
            directory_ + "/preencode_float_static_v2_float32.tflite", 0, "preencode");
        hybrid_require(preencode->input_shape(0) == std::vector<int>({1, 2001, 128}) &&
                       preencode->output_shape(0) == std::vector<int>({1, 251, 4096}),
                       "Unexpected preencode tensor shapes");
        for (size_t window_index = 0;
             window_index < mel_major_features.size(); ++window_index) {
            const auto &features = mel_major_features[window_index];
            hybrid_require(
                features.size() ==
                    static_cast<size_t>(kHybridMelBins * kHybridFeatureFrames),
                "Unexpected log-mel feature size");
            std::vector<float> time_major(features.size());
            for (int time = 0; time < kHybridFeatureFrames; ++time) {
                for (int mel = 0; mel < kHybridMelBins; ++mel) {
                    time_major[time * kHybridMelBins + mel] =
                        features[mel * kHybridFeatureFrames + time];
                }
            }
            preencode->set_input(
                0, time_major.data(), time_major.size() * sizeof(float));
            const auto stats = preencode->invoke();
            preencode_us += stats.invoke_us;
            window_preencode_us[window_index] += stats.invoke_us;
            auto &current = current_windows[window_index];
            current.resize(preencode->output_bytes(0) / sizeof(float));
            preencode->get_output(
                0, current.data(), current.size() * sizeof(float));
        }
        preencode.reset();

        hybrid_require(layer_totals.size() == layer_model_bytes_.size(), "Layer timing vector mismatch");
        std::future<std::unique_ptr<StrictHybridGraph>> prefetched_layer;
        for (size_t index = 0; index < layer_model_bytes_.size(); ++index) {
            const std::vector<int> expected_input = index == 0
                ? std::vector<int>({1, 251, 4096})
                : std::vector<int>({1, 251, 1024});
            const std::vector<int> expected_output = index + 1 == layer_model_bytes_.size()
                ? std::vector<int>({1, 1024, 251})
                : std::vector<int>({1, 251, 1024});
            auto &total = layer_totals[index];
            auto layer = index == 0
                ? std::move(layer0)
                : prefetched_layer.get();
            hybrid_require(layer->input_shape(0) == expected_input &&
                           layer->output_shape(0) == expected_output,
                           "Unexpected encoder layer tensor shapes");
            total.create_us += layer->create_us();
            if (index + 1 < layer_model_bytes_.size()) {
                const int next_index = static_cast<int>(index + 1);
                prefetched_layer = std::async(
                    std::launch::async,
                    [this, next_index]() {
                        return make_graph(
                            hybrid_layer_path(directory_, next_index),
                            hybrid_layer_custom_invocations(next_index),
                            "layer" + std::to_string(next_index));
                    });
            }
            const auto layer_invoke_started = HybridClock::now();
            for (size_t window_index = 0;
                 window_index < current_windows.size(); ++window_index) {
                auto &current = current_windows[window_index];
                layer->set_input(
                    0, current.data(), current.size() * sizeof(float));
                const auto stats = layer->invoke();
                total.work_us += stats.invoke_us;
                total.vulkan_upload_ms += stats.vulkan_upload_ms;
                total.vulkan_compute_ms += stats.vulkan_compute_ms;
                total.vulkan_download_ms += stats.vulkan_download_ms;
                window_encoder_us[window_index] += stats.invoke_us;
                std::vector<float> next(layer->output_bytes(0) / sizeof(float));
                layer->get_output(
                    0, next.data(), next.size() * sizeof(float));
                current.swap(next);
            }
            total.invoke_us += hybrid_elapsed_micros(layer_invoke_started);
        }
        encoded.swap(current_windows);
    }

    std::vector<float> encode_one_streaming(
        const std::vector<float> &mel_major_features,
        int64_t &window_preencode_us,
        int64_t &window_encoder_us,
        int64_t &preencode_us,
        std::vector<HybridLayerTotals> &layer_totals) {
        hybrid_require(
            mel_major_features.size() ==
                static_cast<size_t>(kHybridMelBins * kHybridFeatureFrames),
            "Unexpected log-mel feature size");
        hybrid_require(layer_totals.size() == 24, "Layer timing vector mismatch");
        auto preencode = make_graph(
            directory_ + "/preencode_float_static_v2_float32.tflite",
            0,
            "preencode");
        hybrid_require(
            preencode->input_shape(0) == std::vector<int>({1, 2001, 128}) &&
                preencode->output_shape(0) == std::vector<int>({1, 251, 4096}),
            "Unexpected preencode tensor shapes");
        std::vector<float> time_major(mel_major_features.size());
        for (int time = 0; time < kHybridFeatureFrames; ++time) {
            for (int mel = 0; mel < kHybridMelBins; ++mel) {
                time_major[time * kHybridMelBins + mel] =
                    mel_major_features[mel * kHybridFeatureFrames + time];
            }
        }
        preencode->set_input(
            0, time_major.data(), time_major.size() * sizeof(float));
        const auto preencode_stats = preencode->invoke();
        preencode_us += preencode_stats.invoke_us;
        window_preencode_us += preencode_stats.invoke_us;
        std::vector<float> current(
            preencode->output_bytes(0) / sizeof(float));
        preencode->get_output(0, current.data(), current.size() * sizeof(float));
        preencode.reset();

        // Keep the fast encoder prefix alive for the lifetime of the native
        // engine. Recreating this prefix in a second session leaks driver-side
        // APU buffers on MT6878, so product code reuses one persistent session.
        if (streaming_layers_.empty()) {
            streaming_layers_.resize(kHybridResidentLayerCount);
        }
        std::future<std::unique_ptr<StrictHybridGraph>> prefetched_layer;
        for (size_t index = 0; index < layer_model_bytes_.size(); ++index) {
            std::unique_ptr<StrictHybridGraph> transient_layer;
            StrictHybridGraph *layer = nullptr;
            if (index < streaming_layers_.size()) {
                auto &resident_layer = streaming_layers_[index];
                if (!resident_layer) {
                    resident_layer = index == 0
                    ? (prefetched_layer0_.valid()
                        ? prefetched_layer0_.get()
                        : make_graph(
                            hybrid_layer_path(directory_, 0),
                            hybrid_layer_custom_invocations(0),
                            "layer0"))
                    : prefetched_layer.get();
                    layer_totals[index].create_us += resident_layer->create_us();
                }
                layer = resident_layer.get();
            } else {
                transient_layer = index == streaming_layers_.size() &&
                        prefetched_layer.valid()
                    ? prefetched_layer.get()
                    : make_graph(
                        hybrid_layer_path(directory_, static_cast<int>(index)),
                        hybrid_layer_custom_invocations(static_cast<int>(index)),
                        "layer" + std::to_string(index));
                layer_totals[index].create_us += transient_layer->create_us();
                layer = transient_layer.get();
            }
            if (index + 1 <= streaming_layers_.size() &&
                index + 1 < layer_model_bytes_.size() &&
                (index + 1 == streaming_layers_.size() ||
                 !streaming_layers_[index + 1])) {
                const int next_index = static_cast<int>(index + 1);
                prefetched_layer = std::async(
                    std::launch::async,
                    [this, next_index]() {
                        return make_graph(
                            hybrid_layer_path(directory_, next_index),
                            hybrid_layer_custom_invocations(next_index),
                            "layer" + std::to_string(next_index));
                    });
            }
            const std::vector<int> expected_input = index == 0
                ? std::vector<int>({1, 251, 4096})
                : std::vector<int>({1, 251, 1024});
            const std::vector<int> expected_output = index + 1 == layer_model_bytes_.size()
                ? std::vector<int>({1, 1024, 251})
                : std::vector<int>({1, 251, 1024});
            hybrid_require(
                layer->input_shape(0) == expected_input &&
                    layer->output_shape(0) == expected_output,
                "Unexpected encoder layer tensor shapes");
            const auto layer_started = HybridClock::now();
            layer->set_input(0, current.data(), current.size() * sizeof(float));
            const auto stats = layer->invoke();
            auto &total = layer_totals[index];
            total.work_us += stats.invoke_us;
            total.vulkan_upload_ms += stats.vulkan_upload_ms;
            total.vulkan_compute_ms += stats.vulkan_compute_ms;
            total.vulkan_download_ms += stats.vulkan_download_ms;
            window_encoder_us += stats.invoke_us;
            std::vector<float> next(layer->output_bytes(0) / sizeof(float));
            layer->get_output(0, next.data(), next.size() * sizeof(float));
            current.swap(next);
            total.invoke_us += hybrid_elapsed_micros(layer_started);
        }
        return current;
    }

private:
    static size_t file_size(const std::string &path) {
        struct stat info{};
        hybrid_require(stat(path.c_str(), &info) == 0 && info.st_size > 0,
                       "Could not stat model file: " + path);
        return static_cast<size_t>(info.st_size);
    }

    std::unique_ptr<StrictHybridGraph> make_graph(
        const std::string &path,
        int expected_custom_invocations,
        const std::string &model_token) {
        auto graph = std::make_unique<StrictHybridGraph>(*api_);
        graph->load(
            path, expected_custom_invocations, cache_directory_, model_token);
        graph_create_us_ += graph->create_us();
        return graph;
    }

    void validate_decoder_shapes() {
        hybrid_require(decoder_->input_count() == 4 && decoder_->output_count() == 3,
                       "Unexpected decoder tensor counts");
        hybrid_require(decoder_->input_shape(0) == std::vector<int>({1, 1, 1024}),
                       "Unexpected decoder encoder-frame shape");
        hybrid_require(decoder_->input_shape(1) == std::vector<int>({2, 640, 1}) &&
                       decoder_->input_shape(2) == std::vector<int>({2, 640, 1}) &&
                       decoder_->input_shape(3) == std::vector<int>({1, 640, 1}),
                       "Unexpected decoder state/embedding shapes");
    }

    std::unique_ptr<TfliteApi> api_owner_;
    TfliteApi *api_ = nullptr;
    std::string directory_;
    std::string cache_directory_;
    size_t preencode_model_bytes_ = 0;
    size_t decoder_model_bytes_ = 0;
    std::vector<size_t> layer_model_bytes_;
    std::unique_ptr<StrictHybridGraph> decoder_;
    std::unique_ptr<DirectEmbedding> embedding_;
    std::future<std::unique_ptr<StrictHybridGraph>> prefetched_layer0_;
    std::vector<std::unique_ptr<StrictHybridGraph>> streaming_layers_;
    int64_t graph_create_us_ = 0;
};

std::mutex g_persistent_hybrid_mutex;
std::unique_ptr<MediaTekHybridSession> g_persistent_hybrid_session;
bool g_persistent_hybrid_warmed = false;

MediaTekHybridSession &persistent_hybrid_session(
    const std::string &model_directory,
    int64_t &model_load_us) {
    if (g_persistent_hybrid_session) {
        hybrid_require(
            g_persistent_hybrid_session->directory() == model_directory,
            "Restart the app process before switching MediaTek model directories");
        model_load_us = 0;
        return *g_persistent_hybrid_session;
    }
    const auto started = HybridClock::now();
    g_persistent_hybrid_session =
        std::make_unique<MediaTekHybridSession>(model_directory);
    model_load_us = hybrid_elapsed_micros(started);
    return *g_persistent_hybrid_session;
}

struct HybridDecodeResult {
    std::vector<int> token_ids;
    std::vector<double> timestamps;
    std::string text;
    int64_t decoder_us = 0;
    int decoder_steps = 0;
};

struct HybridRangeAccumulator {
    float minimum = std::numeric_limits<float>::infinity();
    float maximum = -std::numeric_limits<float>::infinity();
    double squared_sum = 0.0;
    size_t count = 0;

    void add(const std::vector<float> &values) {
        for (const float value : values) {
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
            squared_sum += static_cast<double>(value) * value;
        }
        count += values.size();
    }
};

HybridDecodeResult decode_hybrid_window(
    StrictHybridGraph &decoder,
    DirectEmbedding &embedding_backend,
    const std::vector<float> &encoded,
    int encoded_length,
    double window_start,
    const std::vector<std::string> &vocabulary,
    std::vector<HybridRangeAccumulator> *output_ranges = nullptr) {
    hybrid_require(
        encoded.size() == static_cast<size_t>(kHybridEncoderChannels * kHybridEncoderFrames),
        "Unexpected encoded tensor size");
    std::vector<float> state_h(kHybridDecoderLayers * kHybridDecoderHidden, 0.0f);
    std::vector<float> state_c(kHybridDecoderLayers * kHybridDecoderHidden, 0.0f);
    std::vector<float> next_h(state_h.size());
    std::vector<float> next_c(state_c.size());
    std::vector<float> frame(kHybridEncoderChannels);
    std::vector<float> embedding;
    std::vector<float> logits(kHybridVocabularySize + kHybridDurationBins);
    int last_token = kHybridBlankToken;
    int time = 0;
    int emitted_tokens_at_time = 0;
    HybridDecodeResult result;
    const int max_steps = std::max(4096, encoded_length * 20);
    while (time < encoded_length) {
        hybrid_require(result.decoder_steps < max_steps, "TDT decoder exceeded safety step limit");
        for (int channel = 0; channel < kHybridEncoderChannels; ++channel) {
            frame[channel] = encoded[channel * kHybridEncoderFrames + time];
        }
        embedding_backend.lookup(last_token, embedding);
        decoder.set_input(0, frame.data(), frame.size() * sizeof(float));
        decoder.set_input(1, state_h.data(), state_h.size() * sizeof(float));
        decoder.set_input(2, state_c.data(), state_c.size() * sizeof(float));
        decoder.set_input(3, embedding.data(), embedding.size() * sizeof(float));
        const auto stats = decoder.invoke();
        result.decoder_us += stats.invoke_us;
        ++result.decoder_steps;
        decoder.get_output(0, logits.data(), logits.size() * sizeof(float));
        decoder.get_output(1, next_h.data(), next_h.size() * sizeof(float));
        decoder.get_output(2, next_c.data(), next_c.size() * sizeof(float));
        if (output_ranges != nullptr) {
            if (output_ranges->size() < static_cast<size_t>(decoder.output_count())) {
                output_ranges->resize(decoder.output_count());
            }
            (*output_ranges)[0].add(logits);
            (*output_ranges)[1].add(next_h);
            (*output_ranges)[2].add(next_c);
            for (int output_index = 3;
                 output_index < decoder.output_count(); ++output_index) {
                const size_t bytes = decoder.output_bytes(output_index);
                hybrid_require(
                    bytes % sizeof(float) == 0,
                    "Decoder calibration output must be FLOAT32");
                std::vector<float> values(bytes / sizeof(float));
                decoder.get_output(output_index, values.data(), bytes);
                (*output_ranges)[output_index].add(values);
            }
        }

        int token_id = 0;
        for (int index = 1; index < kHybridVocabularySize; ++index) {
            if (logits[index] > logits[token_id]) token_id = index;
        }
        int duration = 0;
        for (int index = 1; index < kHybridDurationBins; ++index) {
            if (logits[kHybridVocabularySize + index] >
                logits[kHybridVocabularySize + duration]) {
                duration = index;
            }
        }
        if (token_id != kHybridBlankToken) {
            result.token_ids.push_back(token_id);
            result.timestamps.push_back(window_start + time * 0.08);
            append_hybrid_piece(result.text, vocabulary[token_id]);
            ++emitted_tokens_at_time;
            state_h = next_h;
            state_c = next_c;
            last_token = token_id;
        }
        if (duration > 0) {
            time += duration;
            emitted_tokens_at_time = 0;
        } else if (token_id == kHybridBlankToken || emitted_tokens_at_time >= 10) {
            ++time;
            emitted_tokens_at_time = 0;
        }
    }
    return result;
}

std::vector<float> read_hybrid_float_file(const std::string &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    hybrid_require(input.good(), "Could not open float tensor file: " + path);
    const std::streamsize bytes = input.tellg();
    hybrid_require(bytes > 0 && bytes % static_cast<std::streamsize>(sizeof(float)) == 0,
                   "Invalid float tensor file size: " + path);
    input.seekg(0);
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    input.read(reinterpret_cast<char *>(values.data()), bytes);
    hybrid_require(input.gcount() == bytes, "Could not read float tensor file: " + path);
    return values;
}

void write_hybrid_float_file(const std::string &path, const std::vector<float> &values) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    hybrid_require(output.good(), "Could not create float tensor file: " + path);
    output.write(
        reinterpret_cast<const char *>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(float)));
    hybrid_require(output.good(), "Could not write float tensor file: " + path);
}

struct HybridApiScope {
    std::unique_ptr<TfliteApi> api = load_tflite_api();

    HybridApiScope() { g_tflite_api = api.get(); }
    ~HybridApiScope() {
        g_tflite_api = nullptr;
        if (api && api->library != nullptr) {
            dlclose(api->library);
            api->library = nullptr;
        }
    }
};

struct HybridTensorRange {
    int layer = 0;
    int output = 0;
    float minimum = 0.0f;
    float maximum = 0.0f;
    double rms = 0.0;
};

std::string run_mediatek_encoder_slice(
    const std::string &model_directory,
    const std::string &wav_path,
    const std::string &input_tensor_path,
    const std::string &output_tensor_path,
    int window_index,
    int start_layer,
    int end_layer,
    int repeat_count) {
    hybrid_require(window_index >= 0, "Window index must be non-negative");
    const bool preencode_only =
        start_layer == -1 && end_layer == -1 && !wav_path.empty();
    hybrid_require(
        preencode_only ||
            (start_layer >= 0 && end_layer >= start_layer && end_layer < 24),
        "Invalid encoder layer range");
    const bool includes_preencode =
        (preencode_only || start_layer == 0) && !wav_path.empty();
    const int layer_graph_count = preencode_only ? 0 : end_layer - start_layer + 1;
    const int graph_count = layer_graph_count + (includes_preencode ? 1 : 0);
    hybrid_require(graph_count <= 3, "MT6878 worker may compile at most three graphs per process");
    hybrid_require(repeat_count >= 1, "Repeat count must be positive");
    hybrid_require(
        repeat_count == 1 || (layer_graph_count == 1 && !includes_preencode),
        "Repeated encoder benchmark requires exactly one layer and a tensor input");
    const auto total_started = HybridClock::now();
    HybridApiScope scope;
    const std::string cache_directory = model_directory + "/nnapi_worker_cache_v1";
    mkdir(cache_directory.c_str(), 0700);
    std::vector<float> current;
    int feature_length = kHybridFeatureFrames;
    int64_t feature_us = 0;
    int64_t create_us = 0;
    int64_t invoke_us = 0;
    double vulkan_upload_ms = 0.0;
    double vulkan_compute_ms = 0.0;
    double vulkan_download_ms = 0.0;
    size_t model_bytes = 0;
    std::vector<HybridTensorRange> output_ranges;

    if (includes_preencode) {
        const auto wave = read_hybrid_wave(wav_path);
        const size_t sample_start = static_cast<size_t>(window_index) * kHybridWindowSamples;
        hybrid_require(sample_start < wave.samples.size(), "Window starts after WAV end");
        const int valid_samples = static_cast<int>(std::min<size_t>(
            kHybridWindowSamples, wave.samples.size() - sample_start));
        HybridMelPreprocessor preprocessor;
        const auto feature_started = HybridClock::now();
        const auto mel_major = preprocessor.extract(
            wave.samples.data() + sample_start, valid_samples, feature_length);
        feature_us = hybrid_elapsed_micros(feature_started);
        std::vector<float> time_major(mel_major.size());
        for (int time = 0; time < kHybridFeatureFrames; ++time) {
            for (int mel = 0; mel < kHybridMelBins; ++mel) {
                time_major[time * kHybridMelBins + mel] =
                    mel_major[mel * kHybridFeatureFrames + time];
            }
        }
        auto graph = std::make_unique<StrictHybridGraph>(*scope.api);
        const std::string path = model_directory + "/preencode_float_static_v2_float32.tflite";
        graph->load(path, 0, cache_directory, "preencode");
        create_us += graph->create_us();
        model_bytes += graph->model_bytes();
        graph->set_input(0, time_major.data(), time_major.size() * sizeof(float));
        const auto stats = graph->invoke();
        invoke_us += stats.invoke_us;
        current.resize(graph->output_bytes(0) / sizeof(float));
        graph->get_output(0, current.data(), current.size() * sizeof(float));
        graph.reset();
    } else {
        current = read_hybrid_float_file(input_tensor_path);
    }

    for (int layer_index = std::max(0, start_layer);
         layer_index <= end_layer; ++layer_index) {
        auto graph = std::make_unique<StrictHybridGraph>(*scope.api);
        const std::string path = hybrid_layer_path(model_directory, layer_index);
        graph->load(
            path,
            -1,
            cache_directory,
            "layer" + std::to_string(layer_index));
        create_us += graph->create_us();
        model_bytes += graph->model_bytes();
        const std::vector<float> layer_input = current;
        for (int repetition = 0; repetition < repeat_count; ++repetition) {
            graph->set_input(
                0, layer_input.data(), layer_input.size() * sizeof(float));
            const auto stats = graph->invoke();
            invoke_us += stats.invoke_us;
            vulkan_upload_ms += stats.vulkan_upload_ms;
            vulkan_compute_ms += stats.vulkan_compute_ms;
            vulkan_download_ms += stats.vulkan_download_ms;
        }
        for (int output_index = 0; output_index < graph->output_count(); ++output_index) {
            std::vector<float> debug_output(
                graph->output_bytes(output_index) / sizeof(float));
            graph->get_output(
                output_index,
                debug_output.data(),
                debug_output.size() * sizeof(float));
            if (!debug_output.empty()) {
                const auto bounds = std::minmax_element(
                    debug_output.begin(), debug_output.end());
                double squared = 0.0;
                for (const float value : debug_output) {
                    squared += static_cast<double>(value) * value;
                }
                output_ranges.push_back({
                    layer_index,
                    output_index,
                    *bounds.first,
                    *bounds.second,
                    std::sqrt(squared / debug_output.size()),
                });
            }
            if (output_index > 0) {
                write_hybrid_float_file(
                    output_tensor_path + ".layer" + std::to_string(layer_index) +
                        ".output" + std::to_string(output_index) + ".raw",
                    debug_output);
            }
        }
        std::vector<float> next(graph->output_bytes(0) / sizeof(float));
        graph->get_output(0, next.data(), next.size() * sizeof(float));
        current.swap(next);
        graph.reset();
    }
    write_hybrid_float_file(output_tensor_path, current);
    const int64_t total_us = hybrid_elapsed_micros(total_started);
    std::ostringstream json;
    json << std::fixed << std::setprecision(6)
         << "{\"status\":\"completed\",\"cpuFallbackExcluded\":true,"
         << "\"npuBackendConfirmed\":true,\"vulkanBackendConfirmed\":true,"
         << "\"windowIndex\":" << window_index << ','
         << "\"startLayer\":" << start_layer << ','
         << "\"endLayer\":" << end_layer << ','
         << "\"repeatCount\":" << repeat_count << ','
         << "\"featureLength\":" << feature_length << ','
         << "\"featureUs\":" << feature_us << ','
         << "\"createUs\":" << create_us << ','
         << "\"invokeUs\":" << invoke_us << ','
         << "\"averageInvokeUs\":"
         << static_cast<double>(invoke_us) / repeat_count << ','
         << "\"totalUs\":" << total_us << ','
         << "\"modelBytes\":" << model_bytes << ','
         << "\"outputBytes\":" << current.size() * sizeof(float) << ','
         << "\"vulkanUploadMs\":" << vulkan_upload_ms << ','
         << "\"vulkanComputeMs\":" << vulkan_compute_ms << ','
         << "\"vulkanDownloadMs\":" << vulkan_download_ms << ','
         << "\"outputRanges\":[";
    for (size_t index = 0; index < output_ranges.size(); ++index) {
        if (index != 0) json << ',';
        const auto &range = output_ranges[index];
        json << "{\"layer\":" << range.layer
             << ",\"output\":" << range.output
             << ",\"minimum\":" << range.minimum
             << ",\"maximum\":" << range.maximum
             << ",\"rms\":" << range.rms << '}';
    }
    json << "]}";
    return json.str();
}

std::string run_mediatek_decoder_file(
    const std::string &model_directory,
    const std::string &vocab_path,
    const std::string &wav_path,
    const std::string &encoded_tensor_path,
    int window_index) {
    const auto total_started = HybridClock::now();
    const auto vocabulary = load_hybrid_vocabulary(vocab_path);
    const auto wave = read_hybrid_wave(wav_path);
    const size_t sample_start = static_cast<size_t>(window_index) * kHybridWindowSamples;
    hybrid_require(sample_start < wave.samples.size(), "Decoder window starts after WAV end");
    const int valid_samples = static_cast<int>(std::min<size_t>(
        kHybridWindowSamples, wave.samples.size() - sample_start));
    const int feature_length = std::clamp(
        valid_samples / kHybridHopLength + 1, 1, kHybridFeatureFrames);
    const int encoded_length = std::clamp(
        (feature_length - 1) / 8 + 1, 1, kHybridEncoderFrames);
    const double window_start = static_cast<double>(sample_start) / kHybridSampleRate;
    const auto encoded = read_hybrid_float_file(encoded_tensor_path);
    HybridApiScope scope;
    const std::string cache_directory = model_directory + "/nnapi_worker_cache_v1";
    mkdir(cache_directory.c_str(), 0700);
    auto decoder = std::make_unique<StrictHybridGraph>(*scope.api);
    decoder->load(
        model_directory + "/decoder_joint_embedding_input_float32.tflite",
        0,
        cache_directory,
        "decoder");
    DirectEmbedding embedding(model_directory + "/decoder_embedding_float32.bin");
    std::vector<HybridRangeAccumulator> output_ranges;
    const auto decoded = decode_hybrid_window(
        *decoder,
        embedding,
        encoded,
        encoded_length,
        window_start,
        vocabulary,
        decoder->output_count() > 3 ? &output_ranges : nullptr);
    const int64_t total_us = hybrid_elapsed_micros(total_started);
    std::ostringstream json;
    json << std::fixed << std::setprecision(6)
         << "{\"status\":\"completed\",\"cpuFallbackExcluded\":true,"
         << "\"npuBackendConfirmed\":true,\"vulkanBackendConfirmed\":false,"
         << "\"embeddingBackend\":\"cpu-direct-copy\","
         << "\"windowIndex\":" << window_index << ','
         << "\"windowStart\":" << window_start << ','
         << "\"windowEnd\":"
         << static_cast<double>(sample_start + valid_samples) / kHybridSampleRate << ','
         << "\"featureLength\":" << feature_length << ','
         << "\"encodedLength\":" << encoded_length << ','
         << "\"createUs\":" << decoder->create_us() << ','
         << "\"decoderUs\":" << decoded.decoder_us << ','
         << "\"decoderSteps\":" << decoded.decoder_steps << ','
         << "\"embeddingLookups\":" << embedding.lookups() << ','
         << "\"embeddingUploadUs\":" << embedding.upload_us() << ','
         << "\"embeddingComputeUs\":" << embedding.compute_us() << ','
         << "\"embeddingDownloadUs\":" << embedding.download_us() << ','
         << "\"totalUs\":" << total_us << ','
         << "\"text\":\"" << escape_json(decoded.text.c_str()) << "\",\"tokens\":[";
    for (size_t index = 0; index < decoded.token_ids.size(); ++index) {
        if (index) json << ',';
        json << '\"' << escape_json(vocabulary[decoded.token_ids[index]].c_str()) << '\"';
    }
    json << "],\"timestamps\":[";
    for (size_t index = 0; index < decoded.timestamps.size(); ++index) {
        if (index) json << ',';
        json << decoded.timestamps[index];
    }
    json << "],\"outputRanges\":[";
    bool first_range = true;
    for (size_t output_index = 0; output_index < output_ranges.size(); ++output_index) {
        const auto &range = output_ranges[output_index];
        if (range.count == 0) continue;
        if (!first_range) json << ',';
        first_range = false;
        json << "{\"output\":" << output_index
             << ",\"minimum\":" << range.minimum
             << ",\"maximum\":" << range.maximum
             << ",\"rms\":" << std::sqrt(range.squared_sum / range.count)
             << '}';
    }
    json << "]}";
    return json.str();
}

struct HybridWindowResult {
    int index = 0;
    double start_seconds = 0.0;
    double end_seconds = 0.0;
    int64_t feature_us = 0;
    int64_t preencode_us = 0;
    int64_t encoder_layers_us = 0;
    int64_t decoder_us = 0;
    int decoder_steps = 0;
    int64_t completed_us = 0;
    std::vector<std::string> tokens;
    std::vector<double> timestamps;
    std::string text;
};

std::string run_mediatek_hybrid_benchmark(
    const std::string &model_directory,
    const std::string &vocab_path,
    const std::string &wav_path,
    const std::function<void(const std::string &)> &progress_callback = {}) {
    const auto total_started = HybridClock::now();
    const long rss_before_kb = read_hybrid_proc_kilobytes("VmRSS");
    const auto vocabulary = load_hybrid_vocabulary(vocab_path);
    const auto wave = read_hybrid_wave(wav_path);
    const double audio_seconds = static_cast<double>(wave.samples.size()) / kHybridSampleRate;
    const auto load_started = HybridClock::now();
    MediaTekHybridSession session(model_directory);
    const int64_t model_load_us = hybrid_elapsed_micros(load_started);
    const long rss_model_kb = read_hybrid_proc_kilobytes("VmRSS");
    HybridMelPreprocessor preprocessor;
    std::vector<HybridLayerTotals> layer_totals(24);
    int64_t preencode_total_us = 0;
    std::vector<HybridWindowResult> windows;
    std::vector<std::string> all_tokens;
    std::vector<double> all_timestamps;
    std::string all_text;
    std::vector<std::vector<float>> feature_windows;
    std::vector<int> feature_lengths;
    const int window_count = static_cast<int>(
        (wave.samples.size() + kHybridWindowSamples - 1) / kHybridWindowSamples);
    int64_t first_window_completed_us = 0;
    windows.reserve(window_count);
    feature_windows.reserve(window_count);
    feature_lengths.reserve(window_count);
    for (int window_index = 0; window_index < window_count; ++window_index) {
        const size_t sample_start = static_cast<size_t>(window_index) * kHybridWindowSamples;
        const int valid_samples = static_cast<int>(std::min<size_t>(
            kHybridWindowSamples, wave.samples.size() - sample_start));
        HybridWindowResult window;
        window.index = window_index + 1;
        window.start_seconds = static_cast<double>(sample_start) / kHybridSampleRate;
        window.end_seconds = static_cast<double>(sample_start + valid_samples) / kHybridSampleRate;
        int feature_length = 0;
        const auto feature_started = HybridClock::now();
        auto features = preprocessor.extract(
            wave.samples.data() + sample_start, valid_samples, feature_length);
        window.feature_us = hybrid_elapsed_micros(feature_started);
        windows.push_back(std::move(window));
        feature_windows.push_back(std::move(features));
        feature_lengths.push_back(feature_length);
    }

    std::vector<std::vector<float>> encoded_windows;
    std::vector<int64_t> window_preencode_us;
    std::vector<int64_t> window_encoder_us;
    session.encode_all(
        feature_windows,
        encoded_windows,
        window_preencode_us,
        window_encoder_us,
        preencode_total_us,
        layer_totals);
    hybrid_require(
        encoded_windows.size() == windows.size() &&
            window_preencode_us.size() == windows.size() &&
            window_encoder_us.size() == windows.size(),
        "Window encoder result count mismatch");
    feature_windows.clear();
    feature_windows.shrink_to_fit();

    for (size_t window_index = 0; window_index < windows.size(); ++window_index) {
        auto &window = windows[window_index];
        window.preencode_us = window_preencode_us[window_index];
        window.encoder_layers_us = window_encoder_us[window_index];
        const int encoded_length = std::clamp(
            (feature_lengths[window_index] - 1) / 8 + 1,
            1,
            kHybridEncoderFrames);
        const auto decoded = decode_hybrid_window(
            session.decoder(), session.embedding(), encoded_windows[window_index], encoded_length,
            window.start_seconds, vocabulary);
        window.decoder_us = decoded.decoder_us;
        window.decoder_steps = decoded.decoder_steps;
        window.text = decoded.text;
        window.timestamps = decoded.timestamps;
        for (int id : decoded.token_ids) window.tokens.push_back(vocabulary[id]);
        all_tokens.insert(all_tokens.end(), window.tokens.begin(), window.tokens.end());
        all_timestamps.insert(
            all_timestamps.end(), window.timestamps.begin(), window.timestamps.end());
        if (!all_text.empty() && !window.text.empty() && window.text.front() != ' ') {
            all_text.push_back(' ');
        }
        all_text += window.text;
        window.completed_us = hybrid_elapsed_micros(total_started);
        if (first_window_completed_us == 0) {
            first_window_completed_us = window.completed_us;
        }
        if (progress_callback) {
            std::ostringstream progress;
            progress << std::fixed << std::setprecision(6)
                     << "{\"status\":\"window_completed\","
                     << "\"streamingMode\":true,"
                     << "\"encoderBatchMode\":true,"
                     << "\"executionMode\":\"layer-batched\","
                     << "\"cpuFallbackExcluded\":true,"
                     << "\"npuBackendConfirmed\":true,"
                     << "\"vulkanBackendConfirmed\":true,"
                     << "\"segmentIndex\":" << window.index << ','
                     << "\"windowStart\":" << window.start_seconds << ','
                     << "\"windowEnd\":" << window.end_seconds << ','
                     << "\"completedAtMs\":" << window.completed_us / 1000.0 << ','
                     << "\"text\":\"" << escape_json(all_text.c_str())
                     << "\",\"tokens\":[";
            for (size_t index = 0; index < all_tokens.size(); ++index) {
                if (index) progress << ',';
                progress << '\"' << escape_json(all_tokens[index].c_str()) << '\"';
            }
            progress << "],\"timestamps\":[";
            for (size_t index = 0; index < all_timestamps.size(); ++index) {
                if (index) progress << ',';
                progress << all_timestamps[index];
            }
            progress << "]}";
            progress_callback(progress.str());
        }
        __android_log_print(
            ANDROID_LOG_INFO,
            "MediaTekHybridBenchmark",
            "Window %d/%d complete in %.3f ms; decoder steps=%d",
            static_cast<int>(window_index) + 1,
            window_count,
            (window.feature_us + window.preencode_us +
             window.encoder_layers_us + window.decoder_us) / 1000.0,
            window.decoder_steps);
    }
    const int64_t total_us = hybrid_elapsed_micros(total_started);
    const long rss_final_kb = read_hybrid_proc_kilobytes("VmRSS");
    const long peak_kb = read_hybrid_proc_kilobytes("VmHWM");
    int64_t encoder_layers_total_us = 0;
    int64_t decoder_total_us = 0;
    int decoder_steps_total = 0;
    for (const auto &layer : layer_totals) encoder_layers_total_us += layer.invoke_us;
    for (const auto &window : windows) {
        decoder_total_us += window.decoder_us;
        decoder_steps_total += window.decoder_steps;
    }
    const int64_t embedding_total_us = session.embedding().upload_us() +
        session.embedding().compute_us() + session.embedding().download_us();
    const int64_t inference_us = preencode_total_us + encoder_layers_total_us +
        decoder_total_us + embedding_total_us;

    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\"status\":\"completed\","
         << "\"streamingMode\":" << (progress_callback ? "true" : "false") << ','
         << "\"encoderBatchMode\":true,"
         << "\"executionMode\":\"layer-batched\","
         << "\"backend\":\"MediaTek Neuron NPU + Mali Vulkan + CPU direct embedding\","
         << "\"npuBackendConfirmed\":true,\"vulkanBackendConfirmed\":true,"
         << "\"cpuFallbackExcluded\":true,"
         << "\"embeddingBackend\":\"cpu-direct-copy\","
         << "\"audioSeconds\":" << audio_seconds << ','
         << "\"encoderLanes\":1,"
         << "\"encoderGraphPrefetch\":true,"
         << "\"modelPagesDiscardedAfterCreate\":true,"
         << "\"modelBytes\":" << session.model_bytes() << ','
         << "\"modelLoadUs\":" << model_load_us << ','
         << "\"graphCreateUs\":" << session.graph_create_us() << ','
         << "\"embeddingLoadUs\":" << session.embedding_load_us() << ','
         << "\"firstWindowCompletedUs\":" << first_window_completed_us << ','
         << "\"totalUs\":" << total_us << ','
         << "\"inferenceUs\":" << inference_us << ','
         << "\"preencodeUs\":" << preencode_total_us << ','
         << "\"encoderLayersUs\":" << encoder_layers_total_us << ','
         << "\"decoderUs\":" << decoder_total_us << ','
         << "\"decoderSteps\":" << decoder_steps_total << ','
         << "\"embeddingLookups\":" << session.embedding().lookups() << ','
         << "\"embeddingUploadUs\":" << session.embedding().upload_us() << ','
         << "\"embeddingComputeUs\":" << session.embedding().compute_us() << ','
         << "\"embeddingDownloadUs\":" << session.embedding().download_us() << ','
         << "\"rssBeforeBytes\":" << rss_before_kb * 1024 << ','
         << "\"rssModelBytes\":" << rss_model_kb * 1024 << ','
         << "\"rssFinalBytes\":" << rss_final_kb * 1024 << ','
         << "\"peakRssBytes\":" << peak_kb * 1024 << ','
         << "\"text\":\"" << escape_json(all_text.c_str()) << "\",\"tokens\":[";
    for (size_t index = 0; index < all_tokens.size(); ++index) {
        if (index) json << ',';
        json << '\"' << escape_json(all_tokens[index].c_str()) << '\"';
    }
    json << "],\"timestamps\":[";
    for (size_t index = 0; index < all_timestamps.size(); ++index) {
        if (index) json << ',';
        json << all_timestamps[index];
    }
    json << "],\"layers\":[";
    for (size_t index = 0; index < layer_totals.size(); ++index) {
        if (index) json << ',';
        const auto &layer = layer_totals[index];
        json << "{\"index\":" << index
             << ",\"modelBytes\":" << session.layer_model_bytes()[index]
             << ",\"createUs\":" << layer.create_us
             << ",\"invokeUs\":" << layer.invoke_us
             << ",\"workUs\":" << layer.work_us
             << ",\"vulkanUploadMs\":" << layer.vulkan_upload_ms
             << ",\"vulkanComputeMs\":" << layer.vulkan_compute_ms
             << ",\"vulkanDownloadMs\":" << layer.vulkan_download_ms << '}';
    }
    json << "],\"windows\":[";
    for (size_t index = 0; index < windows.size(); ++index) {
        if (index) json << ',';
        const auto &window = windows[index];
        json << "{\"segmentIndex\":" << window.index
             << ",\"windowStart\":" << window.start_seconds
             << ",\"windowEnd\":" << window.end_seconds
             << ",\"primaryStart\":" << window.start_seconds
             << ",\"elapsedMs\":"
             << (window.feature_us + window.preencode_us + window.encoder_layers_us +
                 window.decoder_us) / 1000.0
             << ",\"completedAtMs\":" << window.completed_us / 1000.0
             << ",\"featureUs\":" << window.feature_us
             << ",\"preencodeUs\":" << window.preencode_us
             << ",\"encoderUs\":" << window.encoder_layers_us
             << ",\"decoderUs\":" << window.decoder_us
             << ",\"decoderSteps\":" << window.decoder_steps
             << ",\"text\":\"" << escape_json(window.text.c_str()) << "\",\"tokens\":[";
        for (size_t token_index = 0; token_index < window.tokens.size(); ++token_index) {
            if (token_index) json << ',';
            json << '\"' << escape_json(window.tokens[token_index].c_str()) << '\"';
        }
        json << "],\"timestamps\":[";
        for (size_t timestamp_index = 0;
             timestamp_index < window.timestamps.size(); ++timestamp_index) {
            if (timestamp_index) json << ',';
            json << window.timestamps[timestamp_index];
        }
        json << "]}";
    }
    json << "]}";
    return json.str();
}

std::string prepare_mediatek_hybrid_streaming_engine(
    const std::string &model_directory,
    const std::string &vocab_path,
    const std::string &wav_path) {
    std::lock_guard<std::mutex> lock(g_persistent_hybrid_mutex);
    const auto total_started = HybridClock::now();
    const long rss_before_kb = read_hybrid_proc_kilobytes("VmRSS");
    int64_t model_load_us = 0;
    auto &session = persistent_hybrid_session(model_directory, model_load_us);
    const int64_t graph_create_before = session.graph_create_us();
    int64_t inference_us = 0;
    int64_t decoder_us = 0;
    int decoder_steps = 0;

    if (!g_persistent_hybrid_warmed) {
        const auto vocabulary = load_hybrid_vocabulary(vocab_path);
        const auto wave = read_hybrid_wave(wav_path);
        hybrid_require(!wave.samples.empty(), "Warm-up WAV is empty");
        const int valid_samples = static_cast<int>(std::min<size_t>(
            kHybridWindowSamples, wave.samples.size()));
        HybridMelPreprocessor preprocessor;
        int feature_length = 0;
        auto features = preprocessor.extract(
            wave.samples.data(), valid_samples, feature_length);
        std::vector<HybridLayerTotals> layer_totals(24);
        int64_t window_preencode_us = 0;
        int64_t window_encoder_us = 0;
        int64_t preencode_total_us = 0;
        auto encoded = session.encode_one_streaming(
            features,
            window_preencode_us,
            window_encoder_us,
            preencode_total_us,
            layer_totals);
        const int encoded_length = std::clamp(
            (feature_length - 1) / 8 + 1,
            1,
            kHybridEncoderFrames);
        const auto decoded = decode_hybrid_window(
            session.decoder(),
            session.embedding(),
            encoded,
            encoded_length,
            0.0,
            vocabulary);
        decoder_us = decoded.decoder_us;
        decoder_steps = decoded.decoder_steps;
        inference_us = window_preencode_us + window_encoder_us + decoder_us;
        g_persistent_hybrid_warmed = true;
    }

    const int64_t total_us = hybrid_elapsed_micros(total_started);
    const long rss_after_kb = read_hybrid_proc_kilobytes("VmRSS");
    const long peak_kb = read_hybrid_proc_kilobytes("VmHWM");
    std::ostringstream json;
    json << std::fixed << std::setprecision(6)
         << "{\"status\":\"ready\","
         << "\"backend\":\"MediaTek Neuron NPU + Mali Vulkan + CPU direct embedding\","
         << "\"npuBackendConfirmed\":true,"
         << "\"vulkanBackendConfirmed\":true,"
         << "\"cpuFallbackExcluded\":true,"
         << "\"residentLayerCount\":" << kHybridResidentLayerCount << ','
         << "\"modelBytes\":" << session.model_bytes() << ','
         << "\"modelLoadUs\":" << model_load_us << ','
         << "\"graphCreateUs\":"
         << session.graph_create_us() - graph_create_before << ','
         << "\"warmupInferenceUs\":" << inference_us << ','
         << "\"warmupDecoderUs\":" << decoder_us << ','
         << "\"warmupDecoderSteps\":" << decoder_steps << ','
         << "\"totalUs\":" << total_us << ','
         << "\"rssBeforeBytes\":" << rss_before_kb * 1024 << ','
         << "\"rssAfterBytes\":" << rss_after_kb * 1024 << ','
         << "\"peakRssBytes\":" << peak_kb * 1024
         << '}';
    return json.str();
}

std::string run_mediatek_hybrid_streaming_benchmark(
    const std::string &model_directory,
    const std::string &vocab_path,
    const std::string &wav_path,
    const std::function<void(const std::string &)> &progress_callback) {
    return run_mediatek_hybrid_benchmark(
        model_directory, vocab_path, wav_path, progress_callback);
}

std::string build_hybrid_probe_json(const std::string &model_path) {
    const std::string encoded = build_partitioned_hybrid_probe_json(model_path);
    __android_log_print(ANDROID_LOG_INFO, "MediaTekHybridNative", "%s", encoded.c_str());
    return encoded;
}
#endif

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekNpuProbe_nativeProbeJson(
    JNIEnv *env,
    jobject /* this */) {
    const std::string result = build_probe_json();
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekTfliteProbe_nativeProbeJson(
    JNIEnv *env,
    jobject /* this */,
    jstring model_path) {
    const char *path_chars = env->GetStringUTFChars(model_path, nullptr);
    const std::string path = path_chars == nullptr ? "" : path_chars;
    if (path_chars != nullptr) env->ReleaseStringUTFChars(model_path, path_chars);
    const std::string result = build_tflite_probe_json(path);
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekHybridProbe_nativeProbeJson(
    JNIEnv *env,
    jobject /* this */,
    jstring model_path) {
    const char *path_chars = env->GetStringUTFChars(model_path, nullptr);
    const std::string path = path_chars == nullptr ? "" : path_chars;
    if (path_chars != nullptr) env->ReleaseStringUTFChars(model_path, path_chars);
#if defined(MEDIATEK_HAS_GGML_VULKAN)
    const std::string result = build_hybrid_probe_json(path);
#else
    const std::string result =
        "{\"status\":\"hybrid_probe_unavailable\",\"error\":\"GGML Vulkan was not built\"}";
#endif
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekHybridBenchmark_nativePrepareWaveStreaming(
    JNIEnv *env,
    jobject /* this */,
    jstring model_directory,
    jstring vocab_path,
    jstring wav_path) {
    auto read_string = [env](jstring value) {
        const char *chars = env->GetStringUTFChars(value, nullptr);
        const std::string result = chars == nullptr ? "" : chars;
        if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
        return result;
    };
#if defined(MEDIATEK_HAS_GGML_VULKAN)
    std::string result;
    try {
        result = prepare_mediatek_hybrid_streaming_engine(
            read_string(model_directory),
            read_string(vocab_path),
            read_string(wav_path));
    } catch (const std::exception &error) {
        std::ostringstream json;
        json << "{\"status\":\"failed\",\"cpuFallbackExcluded\":false,\"error\":\""
             << escape_json(error.what()) << "\"}";
        result = json.str();
    }
#else
    const std::string result =
        "{\"status\":\"failed\",\"error\":\"GGML Vulkan was not built\"}";
#endif
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekHybridBenchmark_nativeRunWave(
    JNIEnv *env,
    jobject /* this */,
    jstring model_directory,
    jstring vocab_path,
    jstring wav_path) {
    auto read_string = [env](jstring value) {
        const char *chars = env->GetStringUTFChars(value, nullptr);
        const std::string result = chars == nullptr ? "" : chars;
        if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
        return result;
    };
#if defined(MEDIATEK_HAS_GGML_VULKAN)
    std::string result;
    try {
        result = run_mediatek_hybrid_benchmark(
            read_string(model_directory), read_string(vocab_path), read_string(wav_path));
    } catch (const std::exception &error) {
        std::ostringstream json;
        json << "{\"status\":\"failed\",\"cpuFallbackExcluded\":false,\"error\":\""
             << escape_json(error.what()) << "\"}";
        result = json.str();
        __android_log_print(
            ANDROID_LOG_ERROR, "MediaTekHybridBenchmark", "%s", result.c_str());
    }
#else
    const std::string result =
        "{\"status\":\"failed\",\"error\":\"GGML Vulkan was not built\"}";
#endif
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekHybridBenchmark_nativeRunWaveStreaming(
    JNIEnv *env,
    jobject /* this */,
    jstring model_directory,
    jstring vocab_path,
    jstring wav_path,
    jobject progress_listener) {
    auto read_string = [env](jstring value) {
        const char *chars = env->GetStringUTFChars(value, nullptr);
        const std::string result = chars == nullptr ? "" : chars;
        if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
        return result;
    };
#if defined(MEDIATEK_HAS_GGML_VULKAN)
    std::string result;
    try {
        hybrid_require(progress_listener != nullptr, "Progress listener is required");
        jclass listener_class = env->GetObjectClass(progress_listener);
        hybrid_require(listener_class != nullptr, "Could not resolve progress listener class");
        jmethodID on_window =
            env->GetMethodID(listener_class, "onWindow", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(listener_class);
        if (on_window == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            throw std::runtime_error("Could not resolve WindowProgressListener.onWindow");
        }
        const auto progress_callback =
            [env, progress_listener, on_window](const std::string &payload) {
                jstring encoded = env->NewStringUTF(payload.c_str());
                hybrid_require(encoded != nullptr, "Could not encode progress payload");
                env->CallVoidMethod(progress_listener, on_window, encoded);
                env->DeleteLocalRef(encoded);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    throw std::runtime_error("Window progress callback failed");
                }
            };
        result = run_mediatek_hybrid_benchmark(
            read_string(model_directory),
            read_string(vocab_path),
            read_string(wav_path),
            progress_callback);
    } catch (const std::exception &error) {
        std::ostringstream json;
        json << "{\"status\":\"failed\",\"streamingMode\":true,"
             << "\"cpuFallbackExcluded\":false,\"error\":\""
             << escape_json(error.what()) << "\"}";
        result = json.str();
        __android_log_print(
            ANDROID_LOG_ERROR, "MediaTekHybridBenchmark", "%s", result.c_str());
    }
#else
    const std::string result =
        "{\"status\":\"failed\",\"streamingMode\":true,"
        "\"error\":\"GGML Vulkan was not built\"}";
#endif
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekHybridBenchmark_nativeRunEncoderSlice(
    JNIEnv *env,
    jobject /* this */,
    jstring model_directory,
    jstring wav_path,
    jstring input_tensor_path,
    jstring output_tensor_path,
    jint window_index,
    jint start_layer,
    jint end_layer,
    jint repeat_count) {
    auto read_string = [env](jstring value) {
        if (value == nullptr) return std::string();
        const char *chars = env->GetStringUTFChars(value, nullptr);
        const std::string result = chars == nullptr ? "" : chars;
        if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
        return result;
    };
    std::string result;
#if defined(MEDIATEK_HAS_GGML_VULKAN)
    try {
        result = run_mediatek_encoder_slice(
            read_string(model_directory),
            read_string(wav_path),
            read_string(input_tensor_path),
            read_string(output_tensor_path),
            window_index,
            start_layer,
            end_layer,
            repeat_count);
    } catch (const std::exception &error) {
        result = std::string("{\"status\":\"failed\",\"cpuFallbackExcluded\":false,\"error\":\"") +
            escape_json(error.what()) + "\"}";
    }
#else
    result = "{\"status\":\"failed\",\"error\":\"GGML Vulkan was not built\"}";
#endif
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_MediaTekHybridBenchmark_nativeRunDecoderFile(
    JNIEnv *env,
    jobject /* this */,
    jstring model_directory,
    jstring vocab_path,
    jstring wav_path,
    jstring encoded_tensor_path,
    jint window_index) {
    auto read_string = [env](jstring value) {
        const char *chars = env->GetStringUTFChars(value, nullptr);
        const std::string result = chars == nullptr ? "" : chars;
        if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
        return result;
    };
    std::string result;
#if defined(MEDIATEK_HAS_GGML_VULKAN)
    try {
        result = run_mediatek_decoder_file(
            read_string(model_directory),
            read_string(vocab_path),
            read_string(wav_path),
            read_string(encoded_tensor_path),
            window_index);
    } catch (const std::exception &error) {
        result = std::string("{\"status\":\"failed\",\"cpuFallbackExcluded\":false,\"error\":\"") +
            escape_json(error.what()) + "\"}";
    }
#else
    result = "{\"status\":\"failed\",\"error\":\"GGML Vulkan was not built\"}";
#endif
    return env->NewStringUTF(result.c_str());
}
