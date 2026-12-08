package com.example.caloreye.ml.runner

import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor

class ExecuTorchStageOneRunner(modelPath: String) : StageOneRunner {
    private val module: Module = Module.load(modelPath)

    override fun run(inputNchw: FloatArray, inputShape: IntArray): StageOneRawOutput {
        val longShape = LongArray(inputShape.size) { index -> inputShape[index].toLong() }
        val inputTensor = Tensor.fromBlob(inputNchw, longShape)
        val outputs = module.forward(EValue.from(inputTensor))
        val detTensor = outputs[0].toTensor()
        val protoTensor = outputs[1].toTensor()

        return StageOneRawOutput(
            detections = detTensor.dataAsFloatArray,
            detShape = detTensor.shape().map { dim -> dim.toInt() }.toIntArray(),
            prototypes = protoTensor.dataAsFloatArray,
            protoShape = protoTensor.shape().map { dim -> dim.toInt() }.toIntArray()
        )
    }

    override fun close() {
        module.destroy()
    }
}
