package com.example.caloreye

import com.example.caloreye.data.MiniJson
import java.awt.image.BufferedImage
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.imageio.ImageIO

object GoldenTestLoader {
    fun loadText(relativePath: String): String {
        val stream = GoldenTestLoader::class.java.classLoader?.getResourceAsStream(relativePath)
            ?: throw IllegalStateException("Missing test resource: $relativePath")

        return stream.bufferedReader(Charsets.UTF_8).use { reader -> reader.readText() }
    }

    fun loadBytes(relativePath: String): ByteArray {
        val stream = GoldenTestLoader::class.java.classLoader?.getResourceAsStream(relativePath)
            ?: throw IllegalStateException("Missing test resource: $relativePath")

        return stream.use { input -> input.readBytes() }
    }

    fun loadFloat32Bin(relativePath: String): FloatArray {
        val bytes = loadBytes(relativePath)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val array = FloatArray(buffer.remaining())
        buffer.get(array)

        return array
    }

    fun loadRgbPixels(relativePath: String): Triple<IntArray, Int, Int> {
        val stream = GoldenTestLoader::class.java.classLoader?.getResourceAsStream(relativePath)
            ?: throw IllegalStateException("Missing test image: $relativePath")
        val image: BufferedImage = stream.use { input -> ImageIO.read(input) }
        val width = image.width
        val height = image.height
        val pixels = IntArray(width * height)
        image.getRGB(0, 0, width, height, pixels, 0, width)

        return Triple(pixels, width, height)
    }

    @Suppress("UNCHECKED_CAST")
    fun loadJsonMap(relativePath: String): Map<String, Any?> {
        return MiniJson(loadText(relativePath)).readValue() as Map<String, Any?>
    }

    fun resolveRepoFile(relativeFromRepoRoot: String): File {
        var dir: File? = File(System.getProperty("user.dir"))

        while (dir != null) {
            val candidate = File(dir, relativeFromRepoRoot)

            if (candidate.exists()) {
                return candidate
            }

            dir = dir.parentFile
        }

        throw IllegalStateException("Could not find $relativeFromRepoRoot from ${System.getProperty("user.dir")}")
    }
}
