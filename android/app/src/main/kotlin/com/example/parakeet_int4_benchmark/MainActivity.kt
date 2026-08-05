package com.example.parakeet_int4_benchmark

import android.content.res.AssetManager
import android.os.Build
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
        Thread {
            val probe = QnnHtpProbe.run(applicationContext)
            Log.i("QnnHtpProbe", JSONObject(probe).toString())
        }.start()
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
