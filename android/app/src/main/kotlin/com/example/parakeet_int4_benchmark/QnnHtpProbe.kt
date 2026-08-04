package com.example.parakeet_int4_benchmark

import android.content.Context
import android.os.Build
import java.io.File

internal object QnnHtpProbe {
    private data class LoadResult(
        val loaded: Boolean,
        val error: String?,
    )

    fun run(context: Context): Map<String, Any?> {
        val nativeLibraryDirectory = File(context.applicationInfo.nativeLibraryDir)
        val packagedLibraries = nativeLibraryDirectory
            .listFiles()
            .orEmpty()
            .filter { it.isFile && it.name.startsWith("libQnn") && it.name.endsWith(".so") }
            .map { it.name }
            .sorted()

        val qnnSystem = load("QnnSystem")
        val qnnHtp = load("QnnHtp")
        val qnnHtpPrepare = if (packagedLibraries.contains("libQnnHtpPrepare.so")) {
            load("QnnHtpPrepare")
        } else {
            LoadResult(loaded = false, error = "not_packaged_optional")
        }
        val skeletonLibraries = packagedLibraries.filter {
            it.contains("Skel", ignoreCase = true)
        }
        val stubLibraries = packagedLibraries.filter {
            it.contains("Stub", ignoreCase = true)
        }

        val status = when {
            !packagedLibraries.contains("libQnnSystem.so") ||
                !packagedLibraries.contains("libQnnHtp.so") -> "sdk_missing"
            !qnnSystem.loaded || !qnnHtp.loaded -> "runtime_load_failed"
            skeletonLibraries.isEmpty() -> "htp_skeleton_missing"
            else -> "runtime_libraries_loaded"
        }

        return linkedMapOf(
            "status" to status,
            "manufacturer" to Build.MANUFACTURER,
            "model" to Build.MODEL,
            "socModel" to if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else "unknown",
            "supportedAbis" to Build.SUPPORTED_ABIS.toList(),
            "nativeLibraryDir" to nativeLibraryDirectory.absolutePath,
            "packagedQnnLibraries" to packagedLibraries,
            "htpSkeletonLibraries" to skeletonLibraries,
            "htpStubLibraries" to stubLibraries,
            "qnnSystemLoaded" to qnnSystem.loaded,
            "qnnSystemError" to qnnSystem.error,
            "qnnHtpLoaded" to qnnHtp.loaded,
            "qnnHtpError" to qnnHtp.error,
            "qnnHtpPrepareLoaded" to qnnHtpPrepare.loaded,
            "qnnHtpPrepareError" to qnnHtpPrepare.error,
            // Loading the shared objects is not proof that a graph executed on HTP.
            "htpBackendConfirmed" to false,
            "parakeetInferenceConfirmed" to false,
            "cpuFallbackExcluded" to false,
        )
    }

    private fun load(libraryName: String): LoadResult = try {
        System.loadLibrary(libraryName)
        LoadResult(loaded = true, error = null)
    } catch (error: Throwable) {
        LoadResult(loaded = false, error = error.message ?: error.toString())
    }
}
