package com.example.caloreye.ml.runner

import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor

class ExecuTorchStageTwoRunner(modelPath: String) : StageTwoRunner {
    private val module: Module = Module.load(modelPath)

    override fun run(inputNchw: FloatArray, inputShape: IntArray): FloatArray {
        val longShape = LongArray(inputShape.size) { index -> inputShape[index].toLong() }
        val inputTensor = Tensor.fromBlob(inputNchw, longShape)
        val outputs = module.forward(EValue.from(inputTensor))

        return outputs[0].toTensor().dataAsFloatArray
    }

    override fun close() {
        module.destroy()
    }
}
