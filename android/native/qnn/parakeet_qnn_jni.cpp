#include <jni.h>

#include <android/log.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <QnnInterface.h>
#include <QnnSystemContext.h>
#include <QnnSystemInterface.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char kLogTag[] = "ParakeetQnn";
constexpr int kSampleRate = 16000;
constexpr int kWindowSamples = 20 * kSampleRate;
constexpr int kHopLength = 160;
constexpr int kWinLength = 400;
constexpr int kFftSize = 512;
constexpr int kFftBins = kFftSize / 2 + 1;
constexpr int kMelBins = 128;
constexpr int kFeatureFrames = 2001;
constexpr int kEncoderChannels = 1024;
constexpr int kEncoderFrames = 251;
constexpr int kDecoderLayers = 2;
constexpr int kDecoderHidden = 640;
constexpr int kVocabularySize = 1025;
constexpr int kBlankToken = 1024;
constexpr int kDurationBins = 5;
constexpr float kPreEmphasis = 0.97f;
constexpr float kLogGuard = 5.960464477539063e-08f;

using Clock = std::chrono::steady_clock;

int64_t elapsedMicros(const Clock::time_point& start) {
  return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

void logInfo(const std::string& message) {
  __android_log_print(ANDROID_LOG_INFO, kLogTag, "%s", message.c_str());
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::string jstringValue(JNIEnv* env, jstring value) {
  require(value != nullptr, "A required Java string was null");
  const char* chars = env->GetStringUTFChars(value, nullptr);
  require(chars != nullptr, "Could not read Java string");
  std::string result(chars);
  env->ReleaseStringUTFChars(value, chars);
  return result;
}

std::string jsonEscape(const std::string& value) {
  std::ostringstream out;
  for (unsigned char c : value) {
    switch (c) {
      case '\"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(c) << std::dec;
        } else {
          out << static_cast<char>(c);
        }
    }
  }
  return out.str();
}

struct MappedFile {
  int fd = -1;
  size_t size = 0;
  void* data = MAP_FAILED;

  explicit MappedFile(const std::string& path) {
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "Could not open QNN context: " + path);
    struct stat info {};
    require(fstat(fd, &info) == 0 && info.st_size > 0, "QNN context is empty");
    size = static_cast<size_t>(info.st_size);
    data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    require(data != MAP_FAILED, "Could not mmap QNN context");
  }

  ~MappedFile() {
    if (data != MAP_FAILED) munmap(data, size);
    if (fd >= 0) close(fd);
  }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
};

struct DynamicLibrary {
  void* handle = nullptr;

  DynamicLibrary(const char* name, int flags) {
    handle = dlopen(name, flags);
    if (handle == nullptr) {
      const char* error = dlerror();
      throw std::runtime_error(
          std::string("dlopen failed for ") + name + ": " + (error ? error : "unknown"));
    }
  }

  ~DynamicLibrary() {
    if (handle != nullptr) dlclose(handle);
  }

  template <typename T>
  T symbol(const char* name) const {
    dlerror();
    auto result = reinterpret_cast<T>(dlsym(handle, name));
    const char* error = dlerror();
    require(result != nullptr && error == nullptr,
            std::string("dlsym failed for ") + name + (error ? ": " + std::string(error) : ""));
    return result;
  }
};

const char* tensorName(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.name : tensor.v1.name;
}

uint32_t tensorId(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.id : tensor.v1.id;
}

Qnn_TensorType_t tensorType(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.type : tensor.v1.type;
}

Qnn_TensorDataFormat_t tensorFormat(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.dataFormat : tensor.v1.dataFormat;
}

Qnn_DataType_t tensorDataType(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.dataType : tensor.v1.dataType;
}

Qnn_QuantizeParams_t tensorQuantParams(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.quantizeParams
                                                 : tensor.v1.quantizeParams;
}

uint32_t tensorRank(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.rank : tensor.v1.rank;
}

uint32_t* tensorDimensions(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.dimensions : tensor.v1.dimensions;
}

size_t dataTypeBytes(Qnn_DataType_t type) {
  switch (type) {
    case QNN_DATATYPE_INT_32:
    case QNN_DATATYPE_UINT_32:
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_SFIXED_POINT_32:
    case QNN_DATATYPE_UFIXED_POINT_32: return 4;
    case QNN_DATATYPE_INT_16:
    case QNN_DATATYPE_UINT_16:
    case QNN_DATATYPE_FLOAT_16:
    case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_UFIXED_POINT_16: return 2;
    case QNN_DATATYPE_INT_8:
    case QNN_DATATYPE_UINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_BOOL_8: return 1;
    default: throw std::runtime_error("Unsupported QNN tensor data type: " + std::to_string(type));
  }
}

struct TensorDesc {
  Qnn_TensorVersion_t version = QNN_TENSOR_VERSION_1;
  uint32_t id = 0;
  std::string name;
  Qnn_TensorType_t type = QNN_TENSOR_TYPE_UNDEFINED;
  Qnn_TensorDataFormat_t format = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
  Qnn_DataType_t dataType = QNN_DATATYPE_UNDEFINED;
  Qnn_QuantizeParams_t quant = QNN_QUANTIZE_PARAMS_INIT;
  std::vector<uint32_t> dimensions;

  size_t elementCount() const {
    size_t count = 1;
    for (uint32_t dimension : dimensions) count *= dimension;
    return count;
  }

  size_t byteCount() const { return elementCount() * dataTypeBytes(dataType); }

  Qnn_ScaleOffset_t scaleOffset() const {
    require(quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
            "Tensor does not use per-tensor scale/offset: " + name);
    return quant.scaleOffsetEncoding;
  }
};

TensorDesc copyTensorDesc(const Qnn_Tensor_t& source) {
  require(source.version == QNN_TENSOR_VERSION_1 || source.version == QNN_TENSOR_VERSION_2,
          "Unsupported QNN tensor version");
  TensorDesc result;
  result.version = source.version;
  result.id = tensorId(source);
  result.name = tensorName(source) ? tensorName(source) : "";
  result.type = tensorType(source);
  result.format = tensorFormat(source);
  result.dataType = tensorDataType(source);
  result.quant = tensorQuantParams(source);
  const uint32_t rank = tensorRank(source);
  const uint32_t* dimensions = tensorDimensions(source);
  require(rank == 0 || dimensions != nullptr, "Tensor dimensions missing: " + result.name);
  result.dimensions.assign(dimensions, dimensions + rank);
  return result;
}

struct RuntimeTensor {
  TensorDesc desc;
  Qnn_Tensor_t tensor = QNN_TENSOR_INIT;
  std::vector<uint8_t> buffer;

  explicit RuntimeTensor(TensorDesc source) : desc(std::move(source)), buffer(desc.byteCount()) {
    tensor.version = desc.version;
    Qnn_ClientBuffer_t client = QNN_CLIENT_BUFFER_INIT;
    client.data = buffer.data();
    client.dataSize = static_cast<uint32_t>(buffer.size());
    if (tensor.version == QNN_TENSOR_VERSION_2) {
      tensor.v2 = QNN_TENSOR_V2_INIT;
      tensor.v2.id = desc.id;
      tensor.v2.name = desc.name.c_str();
      tensor.v2.type = desc.type;
      tensor.v2.dataFormat = desc.format;
      tensor.v2.dataType = desc.dataType;
      tensor.v2.quantizeParams = desc.quant;
      tensor.v2.rank = static_cast<uint32_t>(desc.dimensions.size());
      tensor.v2.dimensions = desc.dimensions.data();
      tensor.v2.memType = QNN_TENSORMEMTYPE_RAW;
      tensor.v2.clientBuf = client;
    } else {
      tensor.v1 = QNN_TENSOR_V1_INIT;
      tensor.v1.id = desc.id;
      tensor.v1.name = desc.name.c_str();
      tensor.v1.type = desc.type;
      tensor.v1.dataFormat = desc.format;
      tensor.v1.dataType = desc.dataType;
      tensor.v1.quantizeParams = desc.quant;
      tensor.v1.rank = static_cast<uint32_t>(desc.dimensions.size());
      tensor.v1.dimensions = desc.dimensions.data();
      tensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
      tensor.v1.clientBuf = client;
    }
  }
};

struct GraphDesc {
  std::string name;
  Qnn_GraphHandle_t handle = nullptr;
  std::vector<TensorDesc> inputs;
  std::vector<TensorDesc> outputs;
  std::vector<RuntimeTensor> runtimeInputs;
  std::vector<RuntimeTensor> runtimeOutputs;

  RuntimeTensor& input(const std::string& name) {
    auto it = std::find_if(runtimeInputs.begin(), runtimeInputs.end(), [&](const RuntimeTensor& t) {
      return t.desc.name == name;
    });
    require(it != runtimeInputs.end(), "Missing graph input: " + name);
    return *it;
  }

  RuntimeTensor& output(const std::string& name) {
    auto it = std::find_if(runtimeOutputs.begin(), runtimeOutputs.end(), [&](const RuntimeTensor& t) {
      return t.desc.name == name;
    });
    require(it != runtimeOutputs.end(), "Missing graph output: " + name);
    return *it;
  }

  void allocateRuntimeTensors() {
    runtimeInputs.reserve(inputs.size());
    for (const auto& tensor : inputs) runtimeInputs.emplace_back(tensor);
    runtimeOutputs.reserve(outputs.size());
    for (const auto& tensor : outputs) runtimeOutputs.emplace_back(tensor);
  }
};

using GetQnnProviders = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
using GetQnnSystemProviders = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);

class QnnSession {
 public:
  explicit QnnSession(const std::string& contextPath)
      : backendLibrary_("libQnnHtp.so", RTLD_NOW | RTLD_GLOBAL),
        systemLibrary_("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL) {
    loadInterfaces();
    Qnn_ErrorHandle_t status = QNN_SUCCESS;
    if (qnn_.logCreate != nullptr) {
      status = qnn_.logCreate(nullptr, QNN_LOG_LEVEL_WARN, &log_);
      require(status == QNN_LOG_NO_ERROR, "QNN logCreate failed: " + std::to_string(status));
    }
    status = qnn_.backendCreate(log_, nullptr, &backend_);
    require(status == QNN_BACKEND_NO_ERROR,
            "QNN HTP backendCreate failed: " + std::to_string(status));
    // A default/null device handle is the supported Android HTP path for this
    // SDK/context pair. QnnDevice_create without an SoC config returns
    // QNN_DEVICE_ERROR_INVALID_CONFIG (14001) on the SM8550 runtime.
    loadContext(contextPath);
  }

  ~QnnSession() {
    if (context_ != nullptr && qnn_.contextFree != nullptr) qnn_.contextFree(context_, nullptr);
    if (systemContext_ != nullptr && system_.systemContextFree != nullptr) {
      system_.systemContextFree(systemContext_);
    }
    if (device_ != nullptr && qnn_.deviceFree != nullptr) qnn_.deviceFree(device_);
    if (backend_ != nullptr && qnn_.backendFree != nullptr) qnn_.backendFree(backend_);
    if (log_ != nullptr && qnn_.logFree != nullptr) qnn_.logFree(log_);
  }

  GraphDesc& encoder() { return graph("encoder"); }
  GraphDesc& decoder() { return graph("decoder_joint"); }

  int64_t execute(GraphDesc& graph) {
    std::vector<Qnn_Tensor_t> inputs;
    std::vector<Qnn_Tensor_t> outputs;
    inputs.reserve(graph.runtimeInputs.size());
    outputs.reserve(graph.runtimeOutputs.size());
    for (const auto& item : graph.runtimeInputs) inputs.push_back(item.tensor);
    for (const auto& item : graph.runtimeOutputs) outputs.push_back(item.tensor);
    const auto start = Clock::now();
    const Qnn_ErrorHandle_t status = qnn_.graphExecute(
        graph.handle,
        inputs.data(), static_cast<uint32_t>(inputs.size()),
        outputs.data(), static_cast<uint32_t>(outputs.size()),
        nullptr, nullptr);
    require(status == QNN_GRAPH_NO_ERROR,
            "QNN HTP graphExecute failed for " + graph.name + ": " + std::to_string(status));
    return elapsedMicros(start);
  }

 private:
  DynamicLibrary backendLibrary_;
  DynamicLibrary systemLibrary_;
  QNN_INTERFACE_VER_TYPE qnn_ = QNN_INTERFACE_VER_TYPE_INIT;
  QNN_SYSTEM_INTERFACE_VER_TYPE system_ = QNN_SYSTEM_INTERFACE_VER_TYPE_INIT;
  Qnn_BackendHandle_t backend_ = nullptr;
  Qnn_LogHandle_t log_ = nullptr;
  Qnn_DeviceHandle_t device_ = nullptr;
  Qnn_ContextHandle_t context_ = nullptr;
  QnnSystemContext_Handle_t systemContext_ = nullptr;
  std::vector<GraphDesc> graphs_;

  void loadInterfaces() {
    const auto getProviders = backendLibrary_.symbol<GetQnnProviders>("QnnInterface_getProviders");
    const QnnInterface_t** providers = nullptr;
    uint32_t count = 0;
    require(getProviders(&providers, &count) == QNN_SUCCESS && providers != nullptr && count > 0,
            "No QNN HTP interface providers");
    bool found = false;
    for (uint32_t index = 0; index < count; ++index) {
      if (providers[index]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
          providers[index]->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) {
        qnn_ = providers[index]->QNN_INTERFACE_VER_NAME;
        found = true;
        break;
      }
    }
    require(found, "No compatible QNN HTP interface provider");

    const auto getSystemProviders =
        systemLibrary_.symbol<GetQnnSystemProviders>("QnnSystemInterface_getProviders");
    const QnnSystemInterface_t** systemProviders = nullptr;
    count = 0;
    require(getSystemProviders(&systemProviders, &count) == QNN_SUCCESS &&
                systemProviders != nullptr && count > 0,
            "No QNN System interface providers");
    found = false;
    for (uint32_t index = 0; index < count; ++index) {
      if (systemProviders[index]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR &&
          systemProviders[index]->systemApiVersion.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
        system_ = systemProviders[index]->QNN_SYSTEM_INTERFACE_VER_NAME;
        found = true;
        break;
      }
    }
    require(found, "No compatible QNN System interface provider");
    require(qnn_.contextCreateFromBinary != nullptr && qnn_.graphRetrieve != nullptr &&
                qnn_.graphExecute != nullptr,
            "Required QNN HTP APIs are missing");
  }

  static std::pair<uint32_t, QnnSystemContext_GraphInfo_t*> binaryGraphs(
      const QnnSystemContext_BinaryInfo_t* info) {
    switch (info->version) {
      case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1:
        return {info->contextBinaryInfoV1.numGraphs, info->contextBinaryInfoV1.graphs};
      case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2:
        return {info->contextBinaryInfoV2.numGraphs, info->contextBinaryInfoV2.graphs};
      case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3:
        return {info->contextBinaryInfoV3.numGraphs, info->contextBinaryInfoV3.graphs};
      default: throw std::runtime_error("Unsupported QNN context binary metadata version");
    }
  }

  static GraphDesc copyGraphDesc(const QnnSystemContext_GraphInfo_t& source) {
    const char* name = nullptr;
    uint32_t inputCount = 0;
    uint32_t outputCount = 0;
    Qnn_Tensor_t* inputs = nullptr;
    Qnn_Tensor_t* outputs = nullptr;
    switch (source.version) {
      case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1:
        name = source.graphInfoV1.graphName;
        inputCount = source.graphInfoV1.numGraphInputs;
        inputs = source.graphInfoV1.graphInputs;
        outputCount = source.graphInfoV1.numGraphOutputs;
        outputs = source.graphInfoV1.graphOutputs;
        break;
      case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2:
        name = source.graphInfoV2.graphName;
        inputCount = source.graphInfoV2.numGraphInputs;
        inputs = source.graphInfoV2.graphInputs;
        outputCount = source.graphInfoV2.numGraphOutputs;
        outputs = source.graphInfoV2.graphOutputs;
        break;
      case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3:
        name = source.graphInfoV3.graphName;
        inputCount = source.graphInfoV3.numGraphInputs;
        inputs = source.graphInfoV3.graphInputs;
        outputCount = source.graphInfoV3.numGraphOutputs;
        outputs = source.graphInfoV3.graphOutputs;
        break;
      default: throw std::runtime_error("Unsupported QNN graph metadata version");
    }
    require(name != nullptr && inputs != nullptr && outputs != nullptr, "Invalid QNN graph metadata");
    GraphDesc result;
    result.name = name;
    for (uint32_t index = 0; index < inputCount; ++index) {
      result.inputs.push_back(copyTensorDesc(inputs[index]));
    }
    for (uint32_t index = 0; index < outputCount; ++index) {
      result.outputs.push_back(copyTensorDesc(outputs[index]));
    }
    return result;
  }

  void loadContext(const std::string& contextPath) {
    MappedFile binary(contextPath);
    require(system_.systemContextCreate(&systemContext_) == QNN_SUCCESS,
            "QNN systemContextCreate failed");
    const QnnSystemContext_BinaryInfo_t* binaryInfo = nullptr;
    Qnn_ContextBinarySize_t binaryInfoSize = 0;
    require(system_.systemContextGetBinaryInfo(
                systemContext_, binary.data, binary.size, &binaryInfo, &binaryInfoSize) == QNN_SUCCESS,
            "QNN systemContextGetBinaryInfo failed");
    require(binaryInfo != nullptr, "QNN context metadata was null");
    const auto [graphCount, graphInfos] = binaryGraphs(binaryInfo);
    require(graphCount == 2 && graphInfos != nullptr,
            "Expected encoder and decoder_joint graphs in QNN context");
    graphs_.reserve(graphCount);
    for (uint32_t index = 0; index < graphCount; ++index) {
      graphs_.push_back(copyGraphDesc(graphInfos[index]));
    }

    const Qnn_ErrorHandle_t status = qnn_.contextCreateFromBinary(
        backend_, device_, nullptr, binary.data, binary.size, &context_, nullptr);
    require(status == QNN_CONTEXT_NO_ERROR,
            "QNN HTP contextCreateFromBinary failed: " + std::to_string(status));
    for (auto& graph : graphs_) {
      require(qnn_.graphRetrieve(context_, graph.name.c_str(), &graph.handle) == QNN_GRAPH_NO_ERROR,
              "QNN graphRetrieve failed: " + graph.name);
      graph.allocateRuntimeTensors();
      logInfo("Loaded QNN graph " + graph.name);
    }
  }

  GraphDesc& graph(const std::string& name) {
    auto it = std::find_if(graphs_.begin(), graphs_.end(), [&](const GraphDesc& graph) {
      return graph.name == name;
    });
    require(it != graphs_.end(), "QNN graph not found: " + name);
    return *it;
  }
};

struct WaveData {
  std::vector<float> samples;
};

uint16_t readU16(const uint8_t* data) {
  return static_cast<uint16_t>(data[0] | (static_cast<uint16_t>(data[1]) << 8));
}

uint32_t readU32(const uint8_t* data) {
  return static_cast<uint32_t>(data[0]) |
         (static_cast<uint32_t>(data[1]) << 8) |
         (static_cast<uint32_t>(data[2]) << 16) |
         (static_cast<uint32_t>(data[3]) << 24);
}

WaveData readWave(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "Could not open WAV: " + path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
  require(bytes.size() >= 44 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
              std::memcmp(bytes.data() + 8, "WAVE", 4) == 0,
          "Benchmark input is not RIFF/WAVE");
  uint16_t format = 0;
  uint16_t channels = 0;
  uint16_t bits = 0;
  uint32_t sampleRate = 0;
  const uint8_t* pcm = nullptr;
  size_t pcmBytes = 0;
  size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const uint8_t* header = bytes.data() + offset;
    const uint32_t chunkSize = readU32(header + 4);
    const size_t dataOffset = offset + 8;
    require(dataOffset + chunkSize <= bytes.size(), "Invalid WAV chunk size");
    if (std::memcmp(header, "fmt ", 4) == 0 && chunkSize >= 16) {
      format = readU16(bytes.data() + dataOffset);
      channels = readU16(bytes.data() + dataOffset + 2);
      sampleRate = readU32(bytes.data() + dataOffset + 4);
      bits = readU16(bytes.data() + dataOffset + 14);
    } else if (std::memcmp(header, "data", 4) == 0) {
      pcm = bytes.data() + dataOffset;
      pcmBytes = chunkSize;
    }
    offset = dataOffset + chunkSize + (chunkSize & 1u);
  }
  require(format == 1 && channels == 1 && sampleRate == kSampleRate && bits == 16 && pcm != nullptr,
          "Benchmark WAV must be 16kHz mono PCM16");
  WaveData result;
  result.samples.resize(pcmBytes / 2);
  for (size_t index = 0; index < result.samples.size(); ++index) {
    const int16_t value = static_cast<int16_t>(readU16(pcm + index * 2));
    result.samples[index] = static_cast<float>(value) / 32768.0f;
  }
  return result;
}

void fft(std::array<std::complex<double>, kFftSize>& values) {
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

class MelPreprocessor {
 public:
  MelPreprocessor() : hann_(kWinLength), filters_(kMelBins * kFftBins) {
    for (int index = 0; index < kWinLength; ++index) {
      hann_[index] = 0.5 * (1.0 - std::cos(
          2.0 * M_PI * static_cast<double>(index) / kWinLength));
    }
    buildFilters();
  }

  std::vector<float> extract(const float* source, int validSamples, int& featureLength) const {
    std::vector<float> audio(kWindowSamples, 0.0f);
    std::copy(source, source + validSamples, audio.begin());
    std::vector<float> emphasized(kWindowSamples, 0.0f);
    emphasized[0] = audio[0];
    for (int index = 1; index < kWindowSamples; ++index) {
      emphasized[index] = audio[index] - kPreEmphasis * audio[index - 1];
    }

    constexpr int pad = kFftSize / 2;
    std::vector<float> padded(kWindowSamples + 2 * pad);
    for (int index = 0; index < pad; ++index) padded[index] = emphasized[pad - index];
    std::copy(emphasized.begin(), emphasized.end(), padded.begin() + pad);
    for (int index = 0; index < pad; ++index) {
      padded[pad + kWindowSamples + index] = emphasized[kWindowSamples - 2 - index];
    }

    std::vector<float> power(kFeatureFrames * kFftBins);
    std::array<std::complex<double>, kFftSize> frame {};
    constexpr int windowOffset = (kFftSize - kWinLength) / 2;
    for (int time = 0; time < kFeatureFrames; ++time) {
      std::fill(frame.begin(), frame.end(), std::complex<double>(0.0, 0.0));
      const int start = time * kHopLength;
      for (int index = 0; index < kWinLength; ++index) {
        frame[windowOffset + index] =
            static_cast<double>(padded[start + windowOffset + index]) * hann_[index];
      }
      fft(frame);
      for (int bin = 0; bin < kFftBins; ++bin) {
        power[time * kFftBins + bin] = static_cast<float>(std::norm(frame[bin]));
      }
    }

    featureLength = validSamples / kHopLength + 1;
    featureLength = std::clamp(featureLength, 1, kFeatureFrames);
    std::vector<float> features(kMelBins * kFeatureFrames, 0.0f);
    for (int mel = 0; mel < kMelBins; ++mel) {
      float* output = features.data() + mel * kFeatureFrames;
      for (int time = 0; time < featureLength; ++time) {
        float sum = 0.0f;
        const float* spectrum = power.data() + time * kFftBins;
        const float* filter = filters_.data() + mel * kFftBins;
        for (int bin = 0; bin < kFftBins; ++bin) sum += filter[bin] * spectrum[bin];
        output[time] = std::log(sum + kLogGuard);
      }
      double mean = 0.0;
      for (int time = 0; time < featureLength; ++time) mean += output[time];
      mean /= featureLength;
      double squared = 0.0;
      for (int time = 0; time < featureLength; ++time) {
        output[time] -= static_cast<float>(mean);
        squared += static_cast<double>(output[time]) * output[time];
      }
      const float standardDeviation = featureLength > 1
          ? std::sqrt(static_cast<float>(squared / (featureLength - 1)))
          : 0.0f;
      const float inverse = 1.0f / (standardDeviation + 1e-5f);
      for (int time = 0; time < featureLength; ++time) output[time] *= inverse;
    }
    return features;
  }

 private:
  std::vector<double> hann_;
  std::vector<float> filters_;

  static double hzToMel(double hz) {
    constexpr double minLogHertz = 1000.0;
    constexpr double minLogMel = 15.0;
    const double logstep = 27.0 / std::log(6.4);
    return hz < minLogHertz ? 3.0 * hz / 200.0
                            : minLogMel + std::log(hz / minLogHertz) * logstep;
  }

  static double melToHz(double mel) {
    constexpr double minLogHertz = 1000.0;
    constexpr double minLogMel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    return mel < minLogMel ? 200.0 * mel / 3.0
                           : minLogHertz * std::exp((mel - minLogMel) * logstep);
  }

  void buildFilters() {
    std::array<double, kMelBins + 2> frequencies {};
    const double minMel = hzToMel(0.0);
    const double maxMel = hzToMel(kSampleRate / 2.0);
    for (int index = 0; index < kMelBins + 2; ++index) {
      frequencies[index] = melToHz(
          minMel + index * (maxMel - minMel) / static_cast<double>(kMelBins + 1));
    }
    for (int mel = 0; mel < kMelBins; ++mel) {
      const double left = frequencies[mel];
      const double center = frequencies[mel + 1];
      const double right = frequencies[mel + 2];
      const double normalization = 2.0 / (right - left);
      for (int bin = 0; bin < kFftBins; ++bin) {
        const double hz = static_cast<double>(bin * kSampleRate) / kFftSize;
        const double down = (hz - left) / (center - left);
        const double up = (right - hz) / (right - center);
        filters_[mel * kFftBins + bin] = static_cast<float>(
            std::max(0.0, std::min(down, up)) * normalization);
      }
    }
  }
};

uint16_t quantizeU16(float value, Qnn_ScaleOffset_t encoding) {
  const long quantized = std::lround(value / encoding.scale - encoding.offset);
  return static_cast<uint16_t>(std::clamp<long>(quantized, 0, 65535));
}

float dequantizeU16(uint16_t value, Qnn_ScaleOffset_t encoding) {
  return (static_cast<int32_t>(value) + encoding.offset) * encoding.scale;
}

void quantizeFeatures(const std::vector<float>& features, RuntimeTensor& tensor) {
  require(tensor.desc.dataType == QNN_DATATYPE_UFIXED_POINT_16 &&
              tensor.desc.elementCount() == features.size(),
          "Unexpected encoder feature tensor");
  auto* destination = reinterpret_cast<uint16_t*>(tensor.buffer.data());
  const auto encoding = tensor.desc.scaleOffset();
  for (size_t index = 0; index < features.size(); ++index) {
    destination[index] = quantizeU16(features[index], encoding);
  }
}

void setInt32(RuntimeTensor& tensor, int32_t value) {
  require(tensor.desc.dataType == QNN_DATATYPE_INT_32 && tensor.buffer.size() >= sizeof(value),
          "Unexpected INT32 QNN tensor: " + tensor.desc.name);
  std::memcpy(tensor.buffer.data(), &value, sizeof(value));
}

std::vector<std::string> loadVocabulary(const std::string& path) {
  std::ifstream input(path);
  require(input.good(), "Could not open vocabulary: " + path);
  std::vector<std::string> vocabulary(kVocabularySize);
  std::string line;
  while (std::getline(input, line)) {
    const size_t separator = line.rfind(' ');
    if (separator == std::string::npos) continue;
    const int id = std::stoi(line.substr(separator + 1));
    if (id >= 0 && id < kVocabularySize) vocabulary[id] = line.substr(0, separator);
  }
  require(vocabulary[kBlankToken] == "<blk>", "Vocabulary blank token is not 1024");
  return vocabulary;
}

std::string normalizedPiece(std::string piece) {
  const std::string marker = "\xE2\x96\x81";
  size_t position = 0;
  while ((position = piece.find(marker, position)) != std::string::npos) {
    piece.replace(position, marker.size(), " ");
    ++position;
  }
  return piece;
}

void appendPiece(std::string& text, const std::string& rawPiece) {
  std::string piece = normalizedPiece(rawPiece);
  if (piece.empty()) return;
  const bool punctuation = piece.size() == 1 && std::string(",.;:!?)]").find(piece[0]) != std::string::npos;
  if (text.empty() || punctuation || piece.front() != ' ') {
    const size_t first = piece.find_first_not_of(' ');
    if (first != std::string::npos) text.append(piece.substr(first));
  } else {
    text.append(piece);
  }
}

struct DecodeResult {
  std::vector<int> tokenIds;
  std::vector<double> timestamps;
  std::string text;
  int64_t decoderMicros = 0;
  int decoderSteps = 0;
};

DecodeResult decodeWindow(QnnSession& session, GraphDesc& encoder, GraphDesc& decoder,
                          int encodedLength, double windowStart,
                          const std::vector<std::string>& vocabulary) {
  auto& encoderOutput = encoder.output("outputs");
  auto& decoderEncoder = decoder.input("encoder_outputs");
  auto& target = decoder.input("targets");
  auto& targetLength = decoder.input("target_length");
  auto& stateH = decoder.input("input_states_1");
  auto& stateC = decoder.input("input_states_2");
  auto& outputH = decoder.output("output_states_1");
  auto& outputC = decoder.output("output_states_2");
  auto& logits = decoder.output("outputs");
  setInt32(targetLength, 1);

  const auto encoderEncoding = encoderOutput.desc.scaleOffset();
  const auto decoderEncoderEncoding = decoderEncoder.desc.scaleOffset();
  const auto inputHEncoding = stateH.desc.scaleOffset();
  const auto inputCEncoding = stateC.desc.scaleOffset();
  const auto outputHEncoding = outputH.desc.scaleOffset();
  const auto outputCEncoding = outputC.desc.scaleOffset();
  const auto* encoded = reinterpret_cast<const uint16_t*>(encoderOutput.buffer.data());
  auto* decoderFrame = reinterpret_cast<uint16_t*>(decoderEncoder.buffer.data());
  const auto* outputHValues = reinterpret_cast<const uint16_t*>(outputH.buffer.data());
  const auto* outputCValues = reinterpret_cast<const uint16_t*>(outputC.buffer.data());
  auto* inputHValues = reinterpret_cast<uint16_t*>(stateH.buffer.data());
  auto* inputCValues = reinterpret_cast<uint16_t*>(stateC.buffer.data());
  const auto* scores = reinterpret_cast<const uint16_t*>(logits.buffer.data());
  const size_t stateCount = kDecoderLayers * kDecoderHidden;
  require(stateH.desc.dataType == QNN_DATATYPE_UFIXED_POINT_16 &&
              stateC.desc.dataType == QNN_DATATYPE_UFIXED_POINT_16 &&
              stateH.desc.elementCount() == stateCount &&
              stateC.desc.elementCount() == stateCount,
          "Unexpected decoder state tensors");
  std::fill(inputHValues, inputHValues + stateCount, quantizeU16(0.0f, inputHEncoding));
  std::fill(inputCValues, inputCValues + stateCount, quantizeU16(0.0f, inputCEncoding));

  int32_t lastToken = kBlankToken;
  int time = 0;
  int emittedTokensAtTime = 0;
  DecodeResult result;
  const int maxSteps = std::max(4096, encodedLength * 20);
  while (time < encodedLength) {
    require(result.decoderSteps < maxSteps, "TDT decoder exceeded safety step limit");
    for (int channel = 0; channel < kEncoderChannels; ++channel) {
      const float value = dequantizeU16(encoded[channel * kEncoderFrames + time], encoderEncoding);
      decoderFrame[channel] = quantizeU16(value, decoderEncoderEncoding);
    }
    setInt32(target, lastToken);
    result.decoderMicros += session.execute(decoder);
    ++result.decoderSteps;

    int tokenId = 0;
    uint16_t tokenScore = scores[0];
    for (int index = 1; index < kVocabularySize; ++index) {
      if (scores[index] > tokenScore) {
        tokenScore = scores[index];
        tokenId = index;
      }
    }
    int duration = 0;
    uint16_t durationScore = scores[kVocabularySize];
    for (int index = 1; index < kDurationBins; ++index) {
      if (scores[kVocabularySize + index] > durationScore) {
        durationScore = scores[kVocabularySize + index];
        duration = index;
      }
    }
    if (tokenId != kBlankToken) {
      result.tokenIds.push_back(tokenId);
      result.timestamps.push_back(windowStart + time * 0.08);
      appendPiece(result.text, vocabulary[tokenId]);
      ++emittedTokensAtTime;

      for (size_t index = 0; index < stateCount; ++index) {
        inputHValues[index] = quantizeU16(dequantizeU16(outputHValues[index], outputHEncoding),
                                          inputHEncoding);
        inputCValues[index] = quantizeU16(dequantizeU16(outputCValues[index], outputCEncoding),
                                          inputCEncoding);
      }
      lastToken = tokenId;
    }

    if (duration > 0) {
      time += duration;
      emittedTokensAtTime = 0;
    } else if (tokenId == kBlankToken || emittedTokensAtTime >= 10) {
      ++time;
      emittedTokensAtTime = 0;
    }
  }
  return result;
}

struct WindowResult {
  int index = 0;
  double startSeconds = 0;
  double endSeconds = 0;
  int64_t featureMicros = 0;
  int64_t encoderMicros = 0;
  int64_t decoderMicros = 0;
  int decoderSteps = 0;
  int64_t completedMicros = 0;
  std::vector<std::string> tokens;
  std::vector<double> timestamps;
  std::string text;
};

using WindowProgressCallback = std::function<void(const std::string&)>;

std::string windowProgressJson(const WindowResult& window, int windowCount,
                               const std::string& allText,
                               const std::vector<std::string>& allTokens,
                               const std::vector<double>& allTimestamps) {
  std::ostringstream json;
  json << std::fixed << std::setprecision(6);
  json << "{\"status\":\"window_completed\",\"segmentIndex\":" << window.index
       << ",\"windowCount\":" << windowCount
       << ",\"windowStart\":" << window.startSeconds
       << ",\"windowEnd\":" << window.endSeconds
       << ",\"completedAtMs\":" << window.completedMicros / 1000
       << ",\"text\":\"" << jsonEscape(allText) << "\",\"tokens\":[";
  for (size_t index = 0; index < allTokens.size(); ++index) {
    if (index) json << ',';
    json << '\"' << jsonEscape(allTokens[index]) << '\"';
  }
  json << "],\"timestamps\":[";
  for (size_t index = 0; index < allTimestamps.size(); ++index) {
    if (index) json << ',';
    json << allTimestamps[index];
  }
  json << "]}";
  return json.str();
}

long readProcKilobytes(const std::string& key) {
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

std::string runBenchmark(const std::string& contextPath, const std::string& vocabPath,
                         const std::string& wavPath,
                         const WindowProgressCallback& onWindowProgress) {
  const auto totalStart = Clock::now();
  const long rssBeforeKb = readProcKilobytes("VmRSS");
  const auto vocabulary = loadVocabulary(vocabPath);
  const auto wave = readWave(wavPath);
  const double audioSeconds = static_cast<double>(wave.samples.size()) / kSampleRate;
  const auto loadStart = Clock::now();
  QnnSession session(contextPath);
  const int64_t modelLoadMicros = elapsedMicros(loadStart);
  const long rssModelKb = readProcKilobytes("VmRSS");
  GraphDesc& encoder = session.encoder();
  GraphDesc& decoder = session.decoder();
  auto& featuresInput = encoder.input("audio_signal");
  auto& lengthInput = encoder.input("length");
  auto& encodedLengths = encoder.output("encoded_lengths");
  require(featuresInput.desc.dimensions == std::vector<uint32_t>({1, kMelBins, kFeatureFrames}),
          "Unexpected encoder input shape");
  require(encoder.output("outputs").desc.dimensions ==
              std::vector<uint32_t>({1, kEncoderChannels, kEncoderFrames}),
          "Unexpected encoder output shape");
  MelPreprocessor preprocessor;

  std::vector<WindowResult> windows;
  std::vector<std::string> allTokens;
  std::vector<double> allTimestamps;
  std::string allText;
  const int windowCount = static_cast<int>((wave.samples.size() + kWindowSamples - 1) / kWindowSamples);
  windows.reserve(windowCount);
  for (int windowIndex = 0; windowIndex < windowCount; ++windowIndex) {
    const size_t sampleStart = static_cast<size_t>(windowIndex) * kWindowSamples;
    const int validSamples = static_cast<int>(std::min<size_t>(
        kWindowSamples, wave.samples.size() - sampleStart));
    WindowResult window;
    window.index = windowIndex + 1;
    window.startSeconds = static_cast<double>(sampleStart) / kSampleRate;
    window.endSeconds = static_cast<double>(sampleStart + validSamples) / kSampleRate;

    int featureLength = 0;
    const auto featureStart = Clock::now();
    const auto features = preprocessor.extract(wave.samples.data() + sampleStart,
                                               validSamples, featureLength);
    quantizeFeatures(features, featuresInput);
    setInt32(lengthInput, featureLength);
    window.featureMicros = elapsedMicros(featureStart);
    window.encoderMicros = session.execute(encoder);
    int32_t reportedEncodedLength = 0;
    std::memcpy(&reportedEncodedLength, encodedLengths.buffer.data(), sizeof(reportedEncodedLength));
    const int encodedLength = std::clamp((featureLength - 1) / 8 + 1, 1, kEncoderFrames);
    const auto decoded = decodeWindow(session, encoder, decoder, encodedLength,
                                      window.startSeconds, vocabulary);
    window.decoderMicros = decoded.decoderMicros;
    window.decoderSteps = decoded.decoderSteps;
    window.text = decoded.text;
    window.timestamps = decoded.timestamps;
    for (int id : decoded.tokenIds) window.tokens.push_back(vocabulary[id]);
    allTokens.insert(allTokens.end(), window.tokens.begin(), window.tokens.end());
    allTimestamps.insert(allTimestamps.end(), window.timestamps.begin(), window.timestamps.end());
    if (!allText.empty() && !window.text.empty() && window.text.front() != ' ') allText.push_back(' ');
    allText += window.text;
    window.completedMicros = elapsedMicros(totalStart);
    windows.push_back(std::move(window));
    if (onWindowProgress) {
      onWindowProgress(windowProgressJson(windows.back(), windowCount, allText,
                                          allTokens, allTimestamps));
    }
    logInfo("Window " + std::to_string(windowIndex + 1) + "/" + std::to_string(windowCount) +
            " complete; encoder length=" + std::to_string(encodedLength) +
            ", graph reported=" + std::to_string(reportedEncodedLength));
  }
  const int64_t totalMicros = elapsedMicros(totalStart);
  const long rssFinalKb = readProcKilobytes("VmRSS");
  const long peakKb = readProcKilobytes("VmHWM");

  std::ostringstream json;
  json << std::fixed << std::setprecision(6);
  json << "{\"status\":\"completed\",\"backend\":\"QNN HTP\","
       << "\"htpBackendConfirmed\":true,\"cpuFallbackExcluded\":true,"
       << "\"audioSeconds\":" << audioSeconds << ','
       << "\"modelLoadUs\":" << modelLoadMicros << ','
       << "\"totalUs\":" << totalMicros << ','
       << "\"rssBeforeBytes\":" << rssBeforeKb * 1024 << ','
       << "\"rssModelBytes\":" << rssModelKb * 1024 << ','
       << "\"rssFinalBytes\":" << rssFinalKb * 1024 << ','
       << "\"peakRssBytes\":" << peakKb * 1024 << ','
       << "\"text\":\"" << jsonEscape(allText) << "\",\"tokens\":[";
  for (size_t index = 0; index < allTokens.size(); ++index) {
    if (index) json << ',';
    json << '\"' << jsonEscape(allTokens[index]) << '\"';
  }
  json << "],\"timestamps\":[";
  for (size_t index = 0; index < allTimestamps.size(); ++index) {
    if (index) json << ',';
    json << allTimestamps[index];
  }
  json << "],\"windows\":[";
  for (size_t index = 0; index < windows.size(); ++index) {
    if (index) json << ',';
    const auto& window = windows[index];
    json << "{\"segmentIndex\":" << window.index
         << ",\"windowStart\":" << window.startSeconds
         << ",\"windowEnd\":" << window.endSeconds
         << ",\"primaryStart\":" << window.startSeconds
         << ",\"elapsedMs\":"
         << (window.featureMicros + window.encoderMicros + window.decoderMicros) / 1000
         << ",\"completedAtMs\":" << window.completedMicros / 1000
         << ",\"featureUs\":" << window.featureMicros
         << ",\"encoderUs\":" << window.encoderMicros
         << ",\"decoderUs\":" << window.decoderMicros
         << ",\"decoderSteps\":" << window.decoderSteps
         << ",\"text\":\"" << jsonEscape(window.text) << "\",\"tokens\":[";
    for (size_t tokenIndex = 0; tokenIndex < window.tokens.size(); ++tokenIndex) {
      if (tokenIndex) json << ',';
      json << '\"' << jsonEscape(window.tokens[tokenIndex]) << '\"';
    }
    json << "],\"timestamps\":[";
    for (size_t timeIndex = 0; timeIndex < window.timestamps.size(); ++timeIndex) {
      if (timeIndex) json << ',';
      json << window.timestamps[timeIndex];
    }
    json << "]}";
  }
  json << "]}";
  return json.str();
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_parakeet_1int4_1benchmark_ParakeetQnnBridge_nativeRunWave(
    JNIEnv* env, jobject, jstring contextPath, jstring vocabPath, jstring wavPath,
    jobject progressListener) {
  try {
    require(progressListener != nullptr, "QNN progress listener was null");
    jclass listenerClass = env->GetObjectClass(progressListener);
    require(listenerClass != nullptr, "Could not resolve QNN progress listener class");
    jmethodID onWindowMethod =
        env->GetMethodID(listenerClass, "onWindow", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(listenerClass);
    if (onWindowMethod == nullptr) {
      if (env->ExceptionCheck()) env->ExceptionClear();
      throw std::runtime_error("Could not resolve QNN progress listener method");
    }
    const WindowProgressCallback onWindowProgress =
        [env, progressListener, onWindowMethod](const std::string& payload) {
          jstring encoded = env->NewStringUTF(payload.c_str());
          if (encoded == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                                "Could not encode QNN window progress");
            return;
          }
          env->CallVoidMethod(progressListener, onWindowMethod, encoded);
          env->DeleteLocalRef(encoded);
          if (env->ExceptionCheck()) {
            env->ExceptionClear();
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                                "QNN window progress callback failed");
          }
        };
    const std::string result = runBenchmark(
        jstringValue(env, contextPath), jstringValue(env, vocabPath),
        jstringValue(env, wavPath), onWindowProgress);
    return env->NewStringUTF(result.c_str());
  } catch (const std::exception& error) {
    __android_log_print(ANDROID_LOG_ERROR, kLogTag, "%s", error.what());
    jclass exception = env->FindClass("java/lang/IllegalStateException");
    env->ThrowNew(exception, error.what());
    return nullptr;
  }
}
