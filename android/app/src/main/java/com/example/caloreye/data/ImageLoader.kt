package com.example.caloreye.data

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import java.io.ByteArrayOutputStream

object ImageLoader {
    private const val MAX_SIDE_PX = 1600
    private const val JPEG_QUALITY = 90
    private const val ROTATE_90 = 90f
    private const val ROTATE_180 = 180f
    private const val ROTATE_270 = 270f

    fun loadBitmap(contentResolver: ContentResolver, uri: Uri): Bitmap {
        val rawBytes = contentResolver.openInputStream(uri)?.use { stream ->
            stream.readBytes()
        } ?: throw IllegalArgumentException("Could not read selected image")

        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
            ?: throw IllegalArgumentException("Unreadable image file")
        val upright = applyExifRotation(decoded, rawBytes)

        return scaleDownIfNeeded(upright)
    }

    fun encodeJpeg(bitmap: Bitmap): ByteArray {
        val output = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, output)

        return output.toByteArray()
    }

    private fun applyExifRotation(bitmap: Bitmap, rawBytes: ByteArray): Bitmap {
        val exif = ExifInterface(rawBytes.inputStream())
        val orientation = exif.getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL
        )
        val degrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> ROTATE_90
            ExifInterface.ORIENTATION_ROTATE_180 -> ROTATE_180
            ExifInterface.ORIENTATION_ROTATE_270 -> ROTATE_270
            else -> 0f
        }

        if (degrees == 0f) {
            return bitmap
        }

        val matrix = Matrix()
        matrix.postRotate(degrees)

        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun scaleDownIfNeeded(bitmap: Bitmap): Bitmap {
        val maxSide = maxOf(bitmap.width, bitmap.height)

        if (maxSide <= MAX_SIDE_PX) {
            return bitmap
        }

        val scale = MAX_SIDE_PX.toFloat() / maxSide.toFloat()
        val targetWidth = Math.round(bitmap.width * scale)
        val targetHeight = Math.round(bitmap.height * scale)

        return Bitmap.createScaledBitmap(bitmap, targetWidth, targetHeight, true)
    }
}
