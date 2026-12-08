package com.example.caloreye.network

import android.graphics.Bitmap
import com.example.caloreye.data.ImageLoader
import com.example.caloreye.data.MealAnalysisJson
import com.example.caloreye.ml.MealAnalyzer
import com.example.caloreye.model.MealAnalysis
import java.io.DataOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets
import java.util.UUID

class ServerMealAnalyzer(
        private val baseUrlProvider: () -> String
) : MealAnalyzer {
    companion object {
        private const val TIMEOUT_MS = 30_000
        private const val HTTP_OK_START = 200
        private const val HTTP_OK_END = 299
    }

    override fun analyze(bitmap: Bitmap): MealAnalysis {
        val imageBytes = ImageLoader.encodeJpeg(bitmap)

        return analyzeBytes(baseUrlProvider(), imageBytes, "plate.jpg", true)
    }

    fun analyzeBytes(
            baseUrl: String,
            imageBytes: ByteArray,
            fileName: String,
            includeMask: Boolean = true
    ): MealAnalysis {
        val cleanUrl = baseUrl.trim().trimEnd('/')
        val boundary = "----CalorEyeBoundary${UUID.randomUUID()}"
        val endpoint = URL("$cleanUrl/analyze?include_mask=$includeMask")
        val connection = endpoint.openConnection() as HttpURLConnection

        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = TIMEOUT_MS
            connection.readTimeout = TIMEOUT_MS
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")

            DataOutputStream(connection.outputStream).use { output ->
                output.writeBytes("--$boundary\r\n")
                output.writeBytes(
                    "Content-Disposition: form-data; name=\"image\"; filename=\"$fileName\"\r\n"
                )
                output.writeBytes("Content-Type: image/jpeg\r\n\r\n")
                output.write(imageBytes)
                output.writeBytes("\r\n--$boundary--\r\n")
                output.flush()
            }

            val statusCode = connection.responseCode
            val body = readStream(connection, statusCode)

            if (statusCode < HTTP_OK_START || statusCode > HTTP_OK_END) {
                throw ApiException(statusCode, "Server returned HTTP $statusCode: $body")
            }

            return MealAnalysisJson.parse(body)
        } finally {
            connection.disconnect()
        }
    }

    private fun readStream(connection: HttpURLConnection, statusCode: Int): String {
        val stream: InputStream?

        if (statusCode in HTTP_OK_START..HTTP_OK_END) {
            stream = connection.inputStream
        } else {
            stream = connection.errorStream
        }

        if (stream == null) {
            return ""
        }

        return stream.bufferedReader(StandardCharsets.UTF_8).use { reader ->
            reader.readText()
        }
    }
}
