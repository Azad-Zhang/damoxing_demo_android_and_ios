import 'dart:convert';
import 'dart:ffi';

typedef _SetEnvNative =
    Int32 Function(Pointer<Char> name, Pointer<Char> value, Int32 overwrite);
typedef _SetEnvDart =
    int Function(Pointer<Char> name, Pointer<Char> value, int overwrite);
typedef _MallocNative = Pointer<Void> Function(IntPtr size);
typedef _MallocDart = Pointer<Void> Function(int size);
typedef _FreeNative = Void Function(Pointer<Void> pointer);
typedef _FreeDart = void Function(Pointer<Void> pointer);

final class _NativeEnvironment {
  _NativeEnvironment()
    : _setEnv = DynamicLibrary.process()
          .lookupFunction<_SetEnvNative, _SetEnvDart>('setenv'),
      _malloc = DynamicLibrary.process()
          .lookupFunction<_MallocNative, _MallocDart>('malloc'),
      _free = DynamicLibrary.process().lookupFunction<_FreeNative, _FreeDart>(
        'free',
      );

  final _SetEnvDart _setEnv;
  final _MallocDart _malloc;
  final _FreeDart _free;

  Pointer<Char> _toNativeUtf8(String value) {
    final bytes = utf8.encode(value);
    final pointer = _malloc(bytes.length + 1).cast<Uint8>();
    final buffer = pointer.asTypedList(bytes.length + 1);
    buffer.setRange(0, bytes.length, bytes);
    buffer[bytes.length] = 0;
    return pointer.cast<Char>();
  }

  void set(String name, String value) {
    final nativeName = _toNativeUtf8(name);
    final nativeValue = _toNativeUtf8(value);
    try {
      final result = _setEnv(nativeName, nativeValue, 1);
      if (result != 0) {
        throw StateError('setenv failed for $name with status $result');
      }
    } finally {
      _free(nativeName.cast<Void>());
      _free(nativeValue.cast<Void>());
    }
  }
}

/// Copies selected `--dart-define` values into the native process environment
/// before CrispASR is initialized. Empty values are ignored, so production
/// builds retain the native defaults.
void configureNativeBenchmarkEnvironment() {
  const values = <String, String>{
    'CRISPASR_PARAKEET_PROFILE': String.fromEnvironment(
      'CRISPASR_PARAKEET_PROFILE',
    ),
    'CRISPASR_PARAKEET_BENCH': String.fromEnvironment(
      'CRISPASR_PARAKEET_BENCH',
    ),
    'CRISPASR_PARAKEET_PROFILE_WINDOWS': String.fromEnvironment(
      'CRISPASR_PARAKEET_PROFILE_WINDOWS',
    ),
    'CRISPASR_PARAKEET_DEVICE_FACTS': String.fromEnvironment(
      'CRISPASR_PARAKEET_DEVICE_FACTS',
    ),
    'CRISPASR_PARAKEET_DIAGNOSTICS_OUT': String.fromEnvironment(
      'CRISPASR_PARAKEET_DIAGNOSTICS_OUT',
    ),
    'CRISPASR_PARAKEET_LOAD_TIMING': String.fromEnvironment(
      'CRISPASR_PARAKEET_LOAD_TIMING',
    ),
    'CRISPASR_GGUF_MMAP': String.fromEnvironment('CRISPASR_GGUF_MMAP'),
    'CRISPASR_PARAKEET_REPACK': String.fromEnvironment(
      'CRISPASR_PARAKEET_REPACK',
    ),
    'CRISPASR_PARAKEET_FFN_Q4_0': String.fromEnvironment(
      'CRISPASR_PARAKEET_FFN_Q4_0',
    ),
    'CRISPASR_PARAKEET_ATTN_Q4_0': String.fromEnvironment(
      'CRISPASR_PARAKEET_ATTN_Q4_0',
    ),
    'CRISPASR_PARAKEET_AFFINITY': String.fromEnvironment(
      'CRISPASR_PARAKEET_AFFINITY',
    ),
    'CRISPASR_PARAKEET_MEM_DIAG': String.fromEnvironment(
      'CRISPASR_PARAKEET_MEM_DIAG',
    ),
    'CRISPASR_FC_INPLACE': String.fromEnvironment('CRISPASR_FC_INPLACE'),
    'CRISPASR_FC_PREENC_DW_DIRECT': String.fromEnvironment(
      'CRISPASR_FC_PREENC_DW_DIRECT',
    ),
    'CRISPASR_FC_FUSED_QKV': String.fromEnvironment(
      'CRISPASR_FC_FUSED_QKV',
    ),
    'CRISPASR_PARAKEET_QKV_Q4_0': String.fromEnvironment(
      'CRISPASR_PARAKEET_QKV_Q4_0',
    ),
    'CRISPASR_PARAKEET_GGML_DECODE': String.fromEnvironment(
      'CRISPASR_PARAKEET_GGML_DECODE',
    ),
    'CRISPASR_PARAKEET_MEM_POLICY': String.fromEnvironment(
      'CRISPASR_PARAKEET_MEM_POLICY',
    ),
    'CRISPASR_PARAKEET_STREAM_CHUNK': String.fromEnvironment(
      'CRISPASR_PARAKEET_STREAM_CHUNK',
    ),
    'CRISPASR_PARAKEET_STREAM_OVERLAP': String.fromEnvironment(
      'CRISPASR_PARAKEET_STREAM_OVERLAP',
    ),
    'OMP_NUM_THREADS': String.fromEnvironment('OMP_NUM_THREADS'),
    'OMP_PROC_BIND': String.fromEnvironment('OMP_PROC_BIND'),
    'OMP_PLACES': String.fromEnvironment('OMP_PLACES'),
    'GOMP_CPU_AFFINITY': String.fromEnvironment('GOMP_CPU_AFFINITY'),
  };

  final configured = values.entries.where((entry) => entry.value.isNotEmpty);
  if (configured.isEmpty) return;

  final environment = _NativeEnvironment();
  for (final entry in configured) {
    environment.set(entry.key, entry.value);
  }
}
