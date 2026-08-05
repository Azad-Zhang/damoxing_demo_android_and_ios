package com.example.parakeet_int4_benchmark

import android.content.Context
import android.system.Os
import java.io.File

internal fun interface WindowProgressListener {
    fun onWindow(payload: String)
}

internal object ParakeetQnnBridge {
    private const val contextFileName =
        "parakeet_mixed_ffn_w4_decoder_explicit_w8a16.bin.SM8550.bin"
    private const val vocabFileName = "vocab.txt"

    private val nativeLoaded: Boolean by lazy {
        try {
            System.loadLibrary("parakeet_qnn")
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun deploymentInfo(context: Context): Map<String, Any?> {
        val directory = File(
            context.filesDir,
            "qnn_models/parakeet-tdt-0.6b-v2",
        ).apply { mkdirs() }
        val contextFile = File(directory, contextFileName)
        val vocabFile = File(directory, vocabFileName)
        return linkedMapOf(
            "directory" to directory.absolutePath,
            "contextPath" to contextFile.absolutePath,
            "contextExists" to contextFile.isFile,
            "contextBytes" to if (contextFile.isFile) contextFile.length() else 0L,
            "vocabPath" to vocabFile.absolutePath,
            "vocabExists" to vocabFile.isFile,
            "nativeBridgeLoaded" to nativeLoaded,
        )
    }

    fun runWave(
        context: Context,
        contextPath: String,
        vocabPath: String,
        wavPath: String,
        progressListener: WindowProgressListener,
    ): String {
        check(nativeLoaded) { "libparakeet_qnn.so could not be loaded" }
        val nativeLibraryDirectory = context.applicationInfo.nativeLibraryDir
        Os.setenv(
            "ADSP_LIBRARY_PATH",
            "$nativeLibraryDirectory;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp",
            true,
        )
        System.loadLibrary("cdsprpc")
        System.loadLibrary("QnnHtpV73Stub")
        return nativeRunWave(contextPath, vocabPath, wavPath, progressListener)
    }

    private external fun nativeRunWave(
        contextPath: String,
        vocabPath: String,
        wavPath: String,
        progressListener: WindowProgressListener,
    ): String
}
