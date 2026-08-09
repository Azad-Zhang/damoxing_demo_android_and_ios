package com.example.parakeet_int4_benchmark

import android.content.res.AssetManager
import android.os.Build
import android.os.Bundle
import android.system.Os
import android.util.Log
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileOutputStream
import org.json.JSONObject

class MainActivity : FlutterActivity() {
    private var qnnProgressSink: EventChannel.EventSink? = null
    private var qnnProgressRequestId: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        // Keep the external 20 s + 2 s window policy unchanged while using
        // the low-memory CPU path already validated on HarmonyOS. These are
        // process-wide native runtime switches and must be set before Dart
        // opens libcrispasr in the decode isolate.
        mapOf(
            "CRISPASR_PARAKEET_REPACK" to "1",
            "CRISPASR_PARAKEET_FFN_Q4_0" to "1",
            "CRISPASR_PARAKEET_QKV_Q4_0" to "1",
            "CRISPASR_FC_PREENC_DW_DIRECT" to "1",
            "CRISPASR_PARAKEET_GGML_DECODE" to "1",
        ).forEach { (name, value) -> Os.setenv(name, value, false) }
        super.onCreate(savedInstanceState)
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        EventChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            "parakeet_asr/qnn_progress",
        ).setStreamHandler(
            object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    qnnProgressRequestId = arguments as? String
                    qnnProgressSink = events
                }

                override fun onCancel(arguments: Any?) {
                    qnnProgressRequestId = null
                    qnnProgressSink = null
                }
            },
        )
        if (intent.getBooleanExtra("probeMediaTekNpu", false)) {
            Thread {
                val probe = MediaTekNpuProbe.run()
                Log.i("MediaTekNpuProbe", JSONObject(probe).toString())
            }.start()
        }
        if (intent.getBooleanExtra("probeMediaTekTflite", false)) {
            Thread {
                val model = File(
                    applicationContext.filesDir,
                    "mediatek_models/encoder-block-00-basic_float16.tflite",
                )
                try {
                    val probe = MediaTekTfliteProbe.run(model)
                    Log.i("MediaTekTfliteProbe", JSONObject(probe).toString())
                } catch (error: Throwable) {
                    Log.e("MediaTekTfliteProbe", "Explicit TFLite probe failed", error)
                }
            }.start()
        }
        if (intent.getBooleanExtra("probeMediaTekHybrid", false)) {
            Thread {
                val model = intent.getStringExtra("mediatekHybridModelPath")?.let(::File)
                    ?: File(
                        applicationContext.filesDir,
                        "mediatek_models/ffn1-2d_full_integer_quant.tflite",
                    )
                try {
                    val probe = MediaTekHybridProbe.run(model)
                    Log.i("MediaTekHybridProbe", JSONObject(probe).toString())
                } catch (error: Throwable) {
                    Log.e("MediaTekHybridProbe", "Hybrid probe failed", error)
                }
            }.start()
        }
        if (intent.getBooleanExtra("runMediaTekHybridWave", false)) {
            Thread {
                try {
                    val modelDirectory = requireNotNull(
                        intent.getStringExtra("mediatekModelDirectory"),
                    )
                    val vocabPath = requireNotNull(intent.getStringExtra("mediatekVocabPath"))
                    val wavPath = requireNotNull(intent.getStringExtra("mediatekWavPath"))
                    val outputPath = requireNotNull(intent.getStringExtra("mediatekOutputPath"))
                    val json = MediaTekHybridBenchmark.runWave(
                        modelDirectory,
                        vocabPath,
                        wavPath,
                    )
                    File(outputPath).apply {
                        parentFile?.mkdirs()
                        writeText(json)
                    }
                    Log.i("MediaTekHybridBenchmark", "Result written to $outputPath")
                } catch (error: Throwable) {
                    Log.e("MediaTekHybridBenchmark", "End-to-end benchmark failed", error)
                }
            }.start()
        }
        if (intent.getBooleanExtra("runMediaTekHybridWaveStreaming", false)) {
            Thread {
                try {
                    val modelDirectory = requireNotNull(
                        intent.getStringExtra("mediatekModelDirectory"),
                    )
                    val vocabPath = requireNotNull(intent.getStringExtra("mediatekVocabPath"))
                    val wavPath = requireNotNull(intent.getStringExtra("mediatekWavPath"))
                    val outputPath = requireNotNull(intent.getStringExtra("mediatekOutputPath"))
                    val json = MediaTekHybridBenchmark.runWaveStreaming(
                        modelDirectory,
                        vocabPath,
                        wavPath,
                        WindowProgressListener { payload ->
                            Log.i("MediaTekHybridStreaming", payload)
                        },
                    )
                    File(outputPath).apply {
                        parentFile?.mkdirs()
                        writeText(json)
                    }
                    Log.i("MediaTekHybridStreaming", "Result written to $outputPath")
                } catch (error: Throwable) {
                    Log.e("MediaTekHybridStreaming", "Streaming benchmark failed", error)
                }
            }.start()
        }
        if (intent.getBooleanExtra("runMediaTekEncoderSlice", false)) {
            Thread {
                try {
                    val summaryPath = requireNotNull(intent.getStringExtra("mediatekSummaryPath"))
                    val json = MediaTekHybridBenchmark.runEncoderSlice(
                        modelDirectory = requireNotNull(
                            intent.getStringExtra("mediatekModelDirectory"),
                        ),
                        wavPath = intent.getStringExtra("mediatekWavPath").orEmpty(),
                        inputTensorPath = intent.getStringExtra("mediatekInputTensorPath").orEmpty(),
                        outputTensorPath = requireNotNull(
                            intent.getStringExtra("mediatekOutputTensorPath"),
                        ),
                        windowIndex = intent.getIntExtra("mediatekWindowIndex", -1),
                        startLayer = intent.getIntExtra("mediatekStartLayer", -1),
                        endLayer = intent.getIntExtra("mediatekEndLayer", -1),
                        repeatCount = intent.getIntExtra("mediatekRepeatCount", 1),
                    )
                    File(summaryPath).apply {
                        parentFile?.mkdirs()
                        writeText(json)
                    }
                    Log.i("MediaTekHybridWorker", "Encoder slice result written to $summaryPath")
                } catch (error: Throwable) {
                    Log.e("MediaTekHybridWorker", "Encoder slice failed", error)
                }
            }.start()
        }
        if (intent.getBooleanExtra("runMediaTekDecoderFile", false)) {
            Thread {
                try {
                    val summaryPath = requireNotNull(intent.getStringExtra("mediatekSummaryPath"))
                    val json = MediaTekHybridBenchmark.runDecoderFile(
                        modelDirectory = requireNotNull(
                            intent.getStringExtra("mediatekModelDirectory"),
                        ),
                        vocabPath = requireNotNull(intent.getStringExtra("mediatekVocabPath")),
                        wavPath = requireNotNull(intent.getStringExtra("mediatekWavPath")),
                        encodedTensorPath = requireNotNull(
                            intent.getStringExtra("mediatekInputTensorPath"),
                        ),
                        windowIndex = intent.getIntExtra("mediatekWindowIndex", -1),
                    )
                    File(summaryPath).apply {
                        parentFile?.mkdirs()
                        writeText(json)
                    }
                    Log.i("MediaTekHybridWorker", "Decoder result written to $summaryPath")
                } catch (error: Throwable) {
                    Log.e("MediaTekHybridWorker", "Decoder worker failed", error)
                }
            }.start()
        }
        MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            "parakeet_asr/benchmark",
        ).setMethodCallHandler { call, result ->
            when (call.method) {
                "getBenchmarkContext" -> result.success(
                    mapOf(
                        "platform" to "Android",
                        "deviceName" to listOf(Build.MANUFACTURER, Build.MODEL)
                            .distinct()
                            .joinToString(" "),
                    ),
                )
                "copyAssetToFile" -> copyAssetToFile(
                    call.argument<String>("assetPath"),
                    call.argument<String>("androidAssetPath"),
                    call.argument<String>("outputPath"),
                    result,
                )
                "getMediaTekHybridDeploymentInfo" -> result.success(
                    mediaTekHybridDeploymentInfo(),
                )
                "prepareMediaTekHybridEngine" -> Thread {
                    try {
                        val json = MediaTekHybridBenchmark.prepareWaveStreaming(
                            modelDirectory = requireNotNull(
                                call.argument<String>("modelDirectory"),
                            ),
                            vocabPath = requireNotNull(call.argument<String>("vocabPath")),
                            wavPath = requireNotNull(call.argument<String>("wavPath")),
                        )
                        runOnUiThread { result.success(json) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error(
                                "mediatek_hybrid_prepare_failed",
                                error.message,
                                error.toString(),
                            )
                        }
                    }
                }.start()
                "runMediaTekHybridWaveBenchmark" -> Thread {
                    try {
                        val modelDirectory = requireNotNull(
                            call.argument<String>("modelDirectory"),
                        )
                        val vocabPath = requireNotNull(call.argument<String>("vocabPath"))
                        val wavPath = requireNotNull(call.argument<String>("wavPath"))
                        val requestId = requireNotNull(call.argument<String>("requestId"))
                        val json = MediaTekHybridBenchmark.runWaveStreaming(
                            modelDirectory,
                            vocabPath,
                            wavPath,
                            WindowProgressListener { payload ->
                                runOnUiThread {
                                    if (qnnProgressRequestId == requestId) {
                                        qnnProgressSink?.success(payload)
                                    }
                                }
                            },
                        )
                        runOnUiThread { result.success(json) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error(
                                "mediatek_hybrid_inference_failed",
                                error.message,
                                error.toString(),
                            )
                        }
                    }
                }.start()
                "probeQnnHtp" -> Thread {
                    try {
                        val probe = QnnHtpProbe.run(applicationContext)
                        runOnUiThread { result.success(probe) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error("qnn_probe_failed", error.message, error.toString())
                        }
                    }
                }.start()
                "probeMediaTekNpu" -> Thread {
                    try {
                        val probe = MediaTekNpuProbe.run()
                        runOnUiThread { result.success(probe) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error(
                                "mediatek_npu_probe_failed",
                                error.message,
                                error.toString(),
                            )
                        }
                    }
                }.start()
                "probeMediaTekTflite" -> Thread {
                    try {
                        val requestedPath = call.argument<String>("modelPath")
                        val model = requestedPath?.let(::File) ?: File(
                            applicationContext.filesDir,
                            "mediatek_models/encoder-block-00-basic_float16.tflite",
                        )
                        val probe = MediaTekTfliteProbe.run(model)
                        runOnUiThread { result.success(probe) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error(
                                "mediatek_tflite_probe_failed",
                                error.message,
                                error.toString(),
                            )
                        }
                    }
                }.start()
                "probeMediaTekHybrid" -> Thread {
                    try {
                        val requestedPath = call.argument<String>("modelPath")
                        val model = requestedPath?.let(::File) ?: File(
                            applicationContext.filesDir,
                            "mediatek_models/ffn1-2d_full_integer_quant.tflite",
                        )
                        val probe = MediaTekHybridProbe.run(model)
                        runOnUiThread { result.success(probe) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error(
                                "mediatek_hybrid_probe_failed",
                                error.message,
                                error.toString(),
                            )
                        }
                    }
                }.start()
                "getQnnDeploymentInfo" -> result.success(
                    ParakeetQnnBridge.deploymentInfo(applicationContext),
                )
                "runQnnWaveBenchmark" -> Thread {
                    try {
                        val contextPath = requireNotNull(call.argument<String>("contextPath"))
                        val vocabPath = requireNotNull(call.argument<String>("vocabPath"))
                        val wavPath = requireNotNull(call.argument<String>("wavPath"))
                        val requestId = requireNotNull(call.argument<String>("requestId"))
                        val json = ParakeetQnnBridge.runWave(
                            applicationContext,
                            contextPath,
                            vocabPath,
                            wavPath,
                            WindowProgressListener { payload ->
                                runOnUiThread {
                                    if (qnnProgressRequestId == requestId) {
                                        qnnProgressSink?.success(payload)
                                    }
                                }
                            },
                        )
                        runOnUiThread { result.success(json) }
                    } catch (error: Throwable) {
                        runOnUiThread {
                            result.error("qnn_inference_failed", error.message, error.toString())
                        }
                    }
                }.start()
                else -> result.notImplemented()
            }
        }
    }

    private fun mediaTekHybridDeploymentInfo(): Map<String, Any> {
        val root = File(applicationContext.filesDir, "mediatek_hybrid")
        val preferredNames = listOf(
            "parakeet-tdt-0.6b-v2-mediatek-int8",
            "parakeet-tdt-0.6b-v2-attention-fused-fc-int8-w0-exp3-layer0-decoder-int8",
        )
        val directory = preferredNames
            .map { File(root, it) }
            .firstOrNull { candidate ->
                File(candidate, "vocab.txt").isFile &&
                    File(candidate, "preencode_float_static_v2_float32.tflite").isFile &&
                    File(candidate, "decoder_joint_embedding_input_float32.tflite").isFile &&
                    (0 until 24).all { layer ->
                        File(
                            candidate,
                            "layer${layer.toString().padStart(2, '0')}_hybrid_static_float32.tflite",
                        ).isFile
                    }
            } ?: File(root, preferredNames.first())
        val vocab = File(directory, "vocab.txt")
        val ready = vocab.isFile &&
            File(directory, "preencode_float_static_v2_float32.tflite").isFile &&
            File(directory, "decoder_joint_embedding_input_float32.tflite").isFile &&
            File(directory, "decoder_embedding_float32.bin").isFile &&
            (0 until 24).all { layer ->
                File(
                    directory,
                    "layer${layer.toString().padStart(2, '0')}_hybrid_static_float32.tflite",
                ).isFile
            }
        val modelBytes = directory.listFiles()
            ?.filter { file ->
                file.isFile && (file.extension == "tflite" || file.extension == "bin")
            }
            ?.sumOf(File::length)
            ?: 0L
        return mapOf(
            "ready" to ready,
            "directory" to directory.absolutePath,
            "vocabPath" to vocab.absolutePath,
            "modelBytes" to modelBytes,
        )
    }

    private fun copyAssetToFile(
        assetPath: String?,
        androidAssetPath: String?,
        outputPath: String?,
        result: MethodChannel.Result,
    ) {
        if ((assetPath.isNullOrBlank() && androidAssetPath.isNullOrBlank()) || outputPath.isNullOrBlank()) {
            result.error("invalid_arguments", "an asset path and outputPath are required", null)
            return
        }

        Thread {
            try {
                val target = File(outputPath).canonicalFile
                val filesRoot = applicationContext.filesDir.canonicalFile
                require(target.path.startsWith(filesRoot.path + File.separator)) {
                    "Output must stay inside the app files directory"
                }
                if (target.isFile && target.length() > 0L) {
                    runOnUiThread { result.success(target.path) }
                    return@Thread
                }

                target.parentFile?.mkdirs()
                val temporary = File(target.path + ".part")
                temporary.delete()
                val assetKey = androidAssetPath?.takeIf { it.isNotBlank() }
                    ?: FlutterInjector.instance().flutterLoader().getLookupKeyForAsset(assetPath!!)
                applicationContext.assets.open(assetKey, AssetManager.ACCESS_STREAMING).use { input ->
                    FileOutputStream(temporary).use { output ->
                        input.copyTo(output, 1024 * 1024)
                        output.fd.sync()
                    }
                }
                check(temporary.renameTo(target)) { "Could not finalize copied model asset" }
                runOnUiThread { result.success(target.path) }
            } catch (error: Throwable) {
                runOnUiThread {
                    result.error("asset_copy_failed", error.message, error.toString())
                }
            }
        }.start()
    }
}
