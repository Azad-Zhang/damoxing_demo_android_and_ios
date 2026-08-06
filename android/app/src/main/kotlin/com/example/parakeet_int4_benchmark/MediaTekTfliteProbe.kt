package com.example.parakeet_int4_benchmark

import java.io.File
import org.json.JSONObject

internal object MediaTekTfliteProbe {
    private val nativeLoaded: Boolean by lazy {
        try {
            System.loadLibrary("mediatek_nnapi")
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun run(modelFile: File): Map<String, Any?> {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        require(modelFile.isFile && modelFile.length() > 0L) {
            "TFLite probe model is missing: ${modelFile.absolutePath}"
        }
        return MediaTekNpuProbe.jsonObjectToMap(
            JSONObject(nativeProbeJson(modelFile.absolutePath)),
        )
    }

    private external fun nativeProbeJson(modelPath: String): String
}
