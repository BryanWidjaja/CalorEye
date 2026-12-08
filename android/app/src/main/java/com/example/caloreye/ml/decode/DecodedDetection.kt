package com.example.caloreye.ml.decode

data class DecodedDetection(
        val boxXyxy: FloatArray,
        val score: Float,
        val classId: Int,
        val anchorIndex: Int,
        val mask: ByteArray,
        val maskWidth: Int,
        val maskHeight: Int
)
