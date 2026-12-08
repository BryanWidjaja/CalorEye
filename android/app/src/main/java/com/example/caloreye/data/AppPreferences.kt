package com.example.caloreye.data

import android.content.Context

class AppPreferences(context: Context) {
    companion object {
        private const val PREFS_NAME = "caloreye_prefs"
        private const val KEY_SERVER_URL = "server_url"
        private const val KEY_USE_ON_DEVICE = "use_on_device"
        const val DEFAULT_SERVER_URL = "http://10.0.2.2:8000"
    }

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun isOnDeviceMode(): Boolean {
        return prefs.getBoolean(KEY_USE_ON_DEVICE, true)
    }

    fun getServerUrl(): String {
        return prefs.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL) ?: DEFAULT_SERVER_URL
    }

    fun saveSettings(useOnDevice: Boolean, rawServerUrl: String) {
        prefs.edit()
            .putBoolean(KEY_USE_ON_DEVICE, useOnDevice)
            .putString(KEY_SERVER_URL, normalizeBaseUrl(rawServerUrl))
            .apply()
    }

    fun normalizeBaseUrl(rawUrl: String): String {
        val trimmed = rawUrl.trim().trimEnd('/')

        if (trimmed.isEmpty()) {
            return DEFAULT_SERVER_URL
        }

        if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
            return trimmed
        }

        return "http://$trimmed"
    }
}
