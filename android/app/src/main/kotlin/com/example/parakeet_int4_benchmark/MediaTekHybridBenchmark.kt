package com.example.parakeet_int4_benchmark

internal object MediaTekHybridBenchmark {
    private val nativeLoaded: Boolean by lazy {
        try {
            System.loadLibrary("mediatek_nnapi")
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun runWave(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
    ): String {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        return nativeRunWave(modelDirectory, vocabPath, wavPath)
    }

    fun runWaveStreaming(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
        progressListener: WindowProgressListener,
    ): String {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        return nativeRunWaveStreaming(
            modelDirectory,
            vocabPath,
            wavPath,
            progressListener,
        )
    }

    fun prepareWaveStreaming(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
    ): String {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        return nativePrepareWaveStreaming(modelDirectory, vocabPath, wavPath)
    }

    fun runEncoderSlice(
        modelDirectory: String,
        wavPath: String,
        inputTensorPath: String,
        outputTensorPath: String,
        windowIndex: Int,
        startLayer: Int,
        endLayer: Int,
        repeatCount: Int,
    ): String {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        return nativeRunEncoderSlice(
            modelDirectory,
            wavPath,
            inputTensorPath,
            outputTensorPath,
            windowIndex,
            startLayer,
            endLayer,
            repeatCount,
        )
    }

    fun runDecoderFile(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
        encodedTensorPath: String,
        windowIndex: Int,
    ): String {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        return nativeRunDecoderFile(
            modelDirectory,
            vocabPath,
            wavPath,
            encodedTensorPath,
            windowIndex,
        )
    }

    private external fun nativeRunWave(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
    ): String

    private external fun nativeRunWaveStreaming(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
        progressListener: WindowProgressListener,
    ): String

    private external fun nativePrepareWaveStreaming(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
    ): String

    private external fun nativeRunEncoderSlice(
        modelDirectory: String,
        wavPath: String,
        inputTensorPath: String,
        outputTensorPath: String,
        windowIndex: Int,
        startLayer: Int,
        endLayer: Int,
        repeatCount: Int,
    ): String

    private external fun nativeRunDecoderFile(
        modelDirectory: String,
        vocabPath: String,
        wavPath: String,
        encodedTensorPath: String,
        windowIndex: Int,
    ): String
}
