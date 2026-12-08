package com.example.caloreye

import com.example.caloreye.ml.preprocess.ImagePreprocessor
import kotlin.math.abs
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PreprocessorTest {
    private val preprocessor = ImagePreprocessor()

    @Suppress("UNCHECKED_CAST")
    @Test
    fun stageOneAndStageTwoInputsMatchPythonGoldensWithinTolerance() {
        val index = GoldenTestLoader.loadJsonMap("goldens/index.json")
        val cases = index["cases"] as List<Map<String, Any?>>
        var maxStageOneDiff = 0.0
        var maxStageTwoDiff = 0.0

        for (entry in cases) {
            val caseName = entry["case"].toString()
            val golden = GoldenTestLoader.loadJsonMap("goldens/$caseName.json")
            val imageFile = golden["image_file"].toString()
            val (pixels, width, height) = GoldenTestLoader.loadRgbPixels("goldens/$imageFile")

            val (s1Input, letterbox) = preprocessor.prepareStageOneInput(pixels, width, height)
            val expectedLb = golden["letterbox"] as Map<String, Any?>
            assertEquals((expectedLb["resized_width_px"] as Number).toInt(), letterbox.resizedWidthPx)
            assertEquals((expectedLb["resized_height_px"] as Number).toInt(), letterbox.resizedHeightPx)
            assertEquals((expectedLb["pad_left_px"] as Number).toInt(), letterbox.padLeftPx)
            assertEquals((expectedLb["pad_top_px"] as Number).toInt(), letterbox.padTopPx)
            assertEquals((expectedLb["scale"] as Number).toDouble(), letterbox.scale.toDouble(), 1e-6)

            val s1Golden = golden["stage_one_input"] as Map<String, Any?>
            val s1Indices = s1Golden["sample_indices"] as List<Number>
            val s1Values = s1Golden["sample_values"] as List<Number>

            for (pos in s1Indices.indices) {
                val idx = s1Indices[pos].toInt()
                val diff = abs(s1Input[idx].toDouble() - s1Values[pos].toDouble())

                if (diff > maxStageOneDiff) {
                    maxStageOneDiff = diff
                }
            }

            val detections = golden["decoded_detections"] as List<Map<String, Any?>>
            val expectedCrops = golden["crop_boxes"] as List<List<Number>>
            val s2Goldens = golden["stage_two_inputs"] as List<Map<String, Any?>>

            for (detIdx in detections.indices) {
                val rawBox = detections[detIdx]["box_xyxy"] as List<Number>
                val box = FloatArray(4) { i -> rawBox[i].toFloat() }
                val cropBox = preprocessor.cropBoxWithMargin(box, width, height)
                val expectedCrop = IntArray(4) { i -> expectedCrops[detIdx][i].toInt() }
                assertArrayEquals("Crop box mismatch on $caseName[$detIdx]", expectedCrop, cropBox)

                val s2Input = preprocessor.prepareStageTwoInput(pixels, width, height, cropBox)
                val s2Indices = s2Goldens[detIdx]["sample_indices"] as List<Number>
                val s2Values = s2Goldens[detIdx]["sample_values"] as List<Number>

                for (pos in s2Indices.indices) {
                    val idx = s2Indices[pos].toInt()
                    val diff = abs(s2Input[idx].toDouble() - s2Values[pos].toDouble())

                    if (diff > maxStageTwoDiff) {
                        maxStageTwoDiff = diff
                    }
                }
            }
        }

        val oneLsbStageOne = (1.0 / 255.0) + 1e-6
        val oneLsbStageTwo = (2.0 / 255.0) + 1e-6
        assertTrue("Max Stage 1 diff $maxStageOneDiff exceeded 1 LSB ($oneLsbStageOne)", maxStageOneDiff <= oneLsbStageOne)
        assertTrue("Max Stage 2 diff $maxStageTwoDiff exceeded 1 LSB ($oneLsbStageTwo)", maxStageTwoDiff <= oneLsbStageTwo)
    }
}
