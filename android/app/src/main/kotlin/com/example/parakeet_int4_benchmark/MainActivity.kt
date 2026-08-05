package com.example.parakeet_int4_benchmark

import android.content.res.AssetManager
import android.os.Build
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileOutputStream

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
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
