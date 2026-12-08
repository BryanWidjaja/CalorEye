package com.example.caloreye.ml.runner

data class StageOneRawOutput(
        val detections: FloatArray,
        val detShape: IntArray,
        val prototypes: FloatArray,
        val protoShape: IntArray
)
