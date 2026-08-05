# Qualcomm QNN / HTP Android path

This worktree replaces the legacy Android GGUF/Vulkan inference path with an
Android-only Qualcomm QNN 2.47 HTP implementation. iOS is unchanged.

## Build setup

Install QAIRT outside the repository and expose it while building:

```sh
export QNN_SDK_ROOT=/absolute/path/to/qairt/2.47.0.260601
export QNN_HTP_ARCH=v73
flutter build apk --release
```

The build stages the ARM64 QNN System/HTP libraries, the matching HTP stub,
and the selected Hexagon skeleton. `QNN_HTP_ARCH` defaults to `v73` for
SM8550. SDK binaries and license files must not be committed.

Android declares the vendor `libcdsprpc.so` library in the manifest and sets
`ADSP_LIBRARY_PATH` before loading the HTP stub. The app refuses CPU or Vulkan
inference fallback. Vulkan messages from Flutter Impeller are UI rendering,
not ASR execution.

## Public source model

The Android context is generated from the public, login-free Hugging Face
repository [`istupakov/parakeet-tdt-0.6b-v2-onnx`](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx)
(CC BY 4.0). It has the 1025-token English vocabulary expected by the native
TDT decoder.

`prepare_encoder_calibration.py` creates 35 non-overlapping real-audio encoder
windows and `prepare_decoder_calibration.py` rolls the exported
encoder/decoder to capture 128 representative recurrent states. The ONNX
decoder LSTMs are expanded with `rewrite_decoder_lstm.py` before conversion.

For the encoder, first dump a fully calibrated W8/A16 encoding JSON. Then run
`make_ffn_w4_overrides.py` with that JSON and convert again with
`--weights_bitwidth 4 --use_per_row_quantization`. The generated override
retains calibrated W8 encodings for every non-FFN parameter and deliberately
omits the 96 FastConformer FFN MatMul weights, so only those weights inherit
the converter-default W4 setting. Do not hand-build FFN min/max encodings from
the raw weights: that produced a faster context on the benchmark device but
degraded WER from about 4.19% to 17.79%.

For HTP v73, do not use the converter's `--pack_4_bit_weights` option. Keep the
W4 values in the compatible 8-bit tensor container and enable
`weights_packing` in `htp_graph_config.json`; HTP then packs eligible weights
while finalizing the SM8550 context. A pre-packed `QNN_DATATYPE_SFIXED_POINT_4`
model is rejected by the v73 backend.

## Model deployment

The converted mixed-precision context is intentionally not packaged in the
APK. Deploy these files into:

```text
/data/user/0/com.example.parakeet_int4_benchmark/files/qnn_models/parakeet-tdt-0.6b-v2/
  parakeet_mixed_ffn_w4_decoder_explicit_w8a16.bin.SM8550.bin
  vocab.txt
```

The context contains two graphs, `encoder` and `decoder_joint`. A single
native session retrieves both graphs once, runs 20-second windows on HTP, and
performs WAV decoding, NeMo-compatible Mel preprocessing, quantization, and
TDT greedy decoding in C++.

## Verified SM8550 result

- Device: Xiaomi 2211133C / SM8550 / HTP v73
- Audio: 689.284 seconds
- Total extraction: 38.814 seconds in the latest release rerun
- Native QNN time: 38.523 seconds
- RTF: about 0.0563
- WER: about 4.19%
- HTP graph execution confirmed; CPU/Vulkan fallback excluded
- Context: 443,494,400 bytes, SHA-256
  `d9313cd9fa36c6f8992eb6e34028cb39346c373ef56b394688a752018f66e031`

The context is loaded with a file-backed `mmap` and released after the native
session. Context deserialization temporarily raises peak RSS because QAIRT
needs both binary pages and the live HTP context; steady-state RSS falls after
the session is freed.
