#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void *crispasr_session_open_with_params(const char *model_path,
                                        const char *backend,
                                        const void *params);
const char *crispasr_session_backend(void *session);
void *crispasr_session_transcribe(void *session, const float *samples,
                                  int32_t sample_count);
int32_t crispasr_session_result_n_segments(void *result);
const char *crispasr_session_result_segment_text(void *result, int32_t index);
int32_t crispasr_session_result_segment_t0(void *result, int32_t index);
int32_t crispasr_session_result_segment_t1(void *result, int32_t index);
void crispasr_session_result_free(void *result);
void crispasr_session_close(void *session);
}

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

long ReadStatusKb(const char *key) {
  std::ifstream status("/proc/self/status");
  std::string name;
  long value = -1;
  std::string unit;
  while (status >> name >> value >> unit) {
    if (name == key) return value;
    status.ignore(4096, '\n');
  }
  return -1;
}

std::vector<float> ReadFloat32File(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) return {};
  const std::streamsize bytes = input.tellg();
  if (bytes <= 0 || bytes % static_cast<std::streamsize>(sizeof(float)) != 0) {
    return {};
  }
  input.seekg(0);
  std::vector<float> samples(static_cast<size_t>(bytes) / sizeof(float));
  input.read(reinterpret_cast<char *>(samples.data()), bytes);
  return input ? samples : std::vector<float>{};
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf PCM_F32.raw [threads] [runs]\n",
                 argv[0]);
    return 2;
  }

  const int threads = argc >= 4 ? std::stoi(argv[3]) : 8;
  const int runs = argc >= 5 ? std::stoi(argv[4]) : 3;
  const std::vector<float> samples = ReadFloat32File(argv[2]);
  if (samples.empty()) {
    std::fprintf(stderr, "failed to read float32 PCM: %s\n", argv[2]);
    return 3;
  }

  // crispasr_open_params_v2: six active int32 fields plus six reserved.
  int32_t params[12] = {};
  params[0] = 2;
  params[1] = threads;
  params[2] = 0;   // CPU-only.
  params[3] = 0;   // Quiet logs.
  params[4] = 0;   // Flash attention is irrelevant for this CTC backend.
  params[5] = 0;   // No GPU layers.

  std::printf("CPU_PROBE samples=%zu audio_seconds=%.3f threads=%d runs=%d "
              "rss_before_kb=%ld\n",
              samples.size(), samples.size() / 16000.0, threads, runs,
              ReadStatusKb("VmRSS:"));

  const auto load_start = Clock::now();
  void *session = crispasr_session_open_with_params(
      argv[1], "fastconformer-ctc", params);
  const double load_ms = ElapsedMs(load_start);
  if (session == nullptr) {
    std::fprintf(stderr, "failed to open FastConformer CTC model\n");
    return 4;
  }
  std::printf("CPU_PROBE backend=%s load_ms=%.3f rss_loaded_kb=%ld\n",
              crispasr_session_backend(session), load_ms,
              ReadStatusKb("VmRSS:"));

  for (int run = 0; run < runs; ++run) {
    const auto predict_start = Clock::now();
    void *result = crispasr_session_transcribe(
        session, samples.data(), static_cast<int32_t>(samples.size()));
    const double predict_ms = ElapsedMs(predict_start);
    if (result == nullptr) {
      std::fprintf(stderr, "transcribe failed on run %d\n", run);
      crispasr_session_close(session);
      return 5;
    }

    const int32_t segment_count =
        crispasr_session_result_n_segments(result);
    std::printf("CPU_PROBE run=%d predict_ms=%.3f segments=%d rss_kb=%ld "
                "hwm_kb=%ld\n",
                run, predict_ms, segment_count, ReadStatusKb("VmRSS:"),
                ReadStatusKb("VmHWM:"));
    for (int32_t i = 0; i < segment_count; ++i) {
      const char *text = crispasr_session_result_segment_text(result, i);
      std::printf("CPU_PROBE segment=%d t0=%d t1=%d text=%s\n", i,
                  crispasr_session_result_segment_t0(result, i),
                  crispasr_session_result_segment_t1(result, i),
                  text == nullptr ? "" : text);
    }
    crispasr_session_result_free(result);
  }

  crispasr_session_close(session);
  std::printf("CPU_PROBE closed rss_kb=%ld hwm_kb=%ld\n",
              ReadStatusKb("VmRSS:"), ReadStatusKb("VmHWM:"));
  return 0;
}
