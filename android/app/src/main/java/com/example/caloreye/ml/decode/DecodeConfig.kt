package com.example.caloreye.ml.decode

data class DecodeConfig(
        val classCount: Int,
        val scoreThreshold: Float,
        val nmsIouThreshold: Float,
        val maxDetections: Int,
        val maskIouThreshold: Float,
        val containmentThreshold: Float,
        val boxIouGuard: Float,
        val maxItems: Int,
        val inputSize: Int,
        val stageTwoSize: Int
)
