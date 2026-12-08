package com.example.caloreye.ml.runner

interface StageTwoRunner {
    fun run(inputNchw: FloatArray, inputShape: IntArray): FloatArray
    fun close()
}
