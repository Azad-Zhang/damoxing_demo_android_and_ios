package com.example.parakeet_int4_benchmark

import org.json.JSONArray
import org.json.JSONObject

internal object MediaTekNpuProbe {
    private val nativeLoaded: Boolean by lazy {
        try {
            System.loadLibrary("mediatek_nnapi")
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun run(): Map<String, Any?> {
        check(nativeLoaded) { "libmediatek_nnapi.so could not be loaded" }
        return jsonObjectToMap(JSONObject(nativeProbeJson()))
    }

    internal fun jsonObjectToMap(value: JSONObject): Map<String, Any?> = buildMap {
        val keys = value.keys()
        while (keys.hasNext()) {
            val key = keys.next()
            put(key, jsonValue(value.get(key)))
        }
    }

    private fun jsonValue(value: Any?): Any? = when (value) {
        JSONObject.NULL -> null
        is JSONObject -> jsonObjectToMap(value)
        is JSONArray -> List(value.length()) { index -> jsonValue(value.get(index)) }
        else -> value
    }

    private external fun nativeProbeJson(): String
}
