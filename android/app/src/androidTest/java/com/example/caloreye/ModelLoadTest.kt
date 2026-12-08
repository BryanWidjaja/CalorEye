package com.example.caloreye

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor

@RunWith(AndroidJUnit4::class)
class ModelLoadTest {
    @Test
    fun stageOneAndStageTwoPteLoadAndReturnExpectedShapes() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val bundleDir = File(context.filesDir, "bundle_test")
        bundleDir.mkdirs()

        val s1Path = copyAsset(context, "bundle/stage_one.pte", File(bundleDir, "stage_one.pte"))
        val s2Path = copyAsset(context, "bundle/stage_two.pte", File(bundleDir, "stage_two.pte"))

        val s1Module = Module.load(s1Path)
        val s1Input = Tensor.fromBlob(FloatArray(1 * 3 * 640 * 640), longArrayOf(1, 3, 640, 640))
        val s1Outputs = s1Module.forward(EValue.from(s1Input))
        assertEquals(2, s1Outputs.size)
        val detTensor = s1Outputs[0].toTensor()
        val protoTensor = s1Outputs[1].toTensor()
        assertArrayEquals(longArrayOf(1, 37, 8400), detTensor.shape())
        assertArrayEquals(longArrayOf(1, 32, 160, 160), protoTensor.shape())
        s1Module.destroy()

        val s2Module = Module.load(s2Path)
        val s2Input = Tensor.fromBlob(FloatArray(1 * 3 * 224 * 224), longArrayOf(1, 3, 224, 224))
        val s2Outputs = s2Module.forward(EValue.from(s2Input))
        assertEquals(1, s2Outputs.size)
        val logitsTensor = s2Outputs[0].toTensor()
        assertArrayEquals(longArrayOf(1, 107), logitsTensor.shape())
        s2Module.destroy()
    }

    private fun copyAsset(
            context: android.content.Context,
            assetPath: String,
            targetFile: File
    ): String {
        context.assets.open(assetPath).use { input ->
            targetFile.outputStream().use { output ->
                input.copyTo(output)
            }
        }

        return targetFile.absolutePath
    }
}
