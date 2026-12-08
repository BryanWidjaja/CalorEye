package com.example.caloreye.ml.runner

interface StageOneRunner {
    fun run(inputNchw: FloatArray, inputShape: IntArray): StageOneRawOutput
    fun close()
}
