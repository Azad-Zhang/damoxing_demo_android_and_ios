# Android ARM64 Vulkan native baseline

This project packages an Android-only CrispASR 0.8.25 Vulkan backend for
`arm64-v8a`. iOS keeps its existing CPU implementation and model.

## Provenance

- CrispASR commit: `6e5bf7ff1de640617726c93a017fd7df855874c4`
- ggml commit: `a0f7289df00020cf50200f970c9c3ec91107984c`
- Android NDK: `28.2.13676358`
- Android ABI: `arm64-v8a`
- Android platform: `android-28`
- Build type: `Release`
- `GGML_VULKAN=ON`
- Shader compiler used for the checked-in library: `glslc 2026.3`

The source changes required by the packaged libraries are recorded in
`patches/crispasr-0.8.25-android-vulkan.patch`.
Because the patch uses zero-context hunks to keep embedded patch whitespace
clean, apply it with `git apply --unidiff-zero <patch-file>`.

The Gradle packaging rules exclude Flutter's 32-bit ARM and x86_64 engine
artifacts so the resulting APK cannot be installed as a partially supported
non-ARM64 build.

## Runtime contract

- Android requests the `vulkan` backend explicitly.
- An unavailable Vulkan backend is an initialization error; it must not
  silently become a CPU benchmark.
- The CPU backend remains present with one helper thread because the ggml
  scheduler requires a CPU backend as its final backend.
- `using preferred GPU backend` and `compute backend: Vulkan` only confirm
  initialization. A device passes only after the first transcription window
  returns text without shader-link or compute-pipeline errors.

## Known device result

Xiaomi 13 (`2211133C`), Adreno 740, driver `0676.67`: Vulkan initializes and
ordinary F32 pipelines compile, but the driver rejects ggml quantized matmul
pipelines. This device is therefore a known failure for the current generic
baseline, not evidence that all Android Vulkan devices fail.
