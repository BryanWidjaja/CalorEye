package com.example.caloreye

import com.example.caloreye.ml.decode.DecodeConfig
import com.example.caloreye.ml.decode.YoloMaskDecoder
import com.example.caloreye.ml.preprocess.ImagePreprocessor
import com.example.caloreye.ml.runner.StageOneRawOutput
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StageOneDecoderTest {
    private val preprocessor = ImagePreprocessor()
    private val decoder = YoloMaskDecoder()

    @Suppress("UNCHECKED_CAST")
    @Test
    fun decodeStageOneMatchesPythonGoldensWithinTolerances() {
        val index = GoldenTestLoader.loadJsonMap("goldens/index.json")
        val cases = index["cases"] as List<Map<String, Any?>>
        val config = DecodeConfig(
            classCount = 1,
            scoreThreshold = 0.05f,
            nmsIouThreshold = 0.7f,
            maxDetections = 300,
            maskIouThreshold = 0.8f,
            containmentThreshold = 0.9f,
            boxIouGuard = 0.5f,
            maxItems = 12,
            inputSize = 640,
            stageTwoSize = 224
        )

        for (entry in cases) {
            val caseName = entry["case"].toString()
            val golden = GoldenTestLoader.loadJsonMap("goldens/$caseName.json")
            val width = (golden["image_width"] as Number).toInt()
            val height = (golden["image_height"] as Number).toInt()
            val letterbox = preprocessor.calculateLetterbox(width, height)

            val rawInfo = golden["stage_one_raw"] as Map<String, Any?>
            val detShape = (rawInfo["det_shape"] as List<Number>).map { v -> v.toInt() }.toIntArray()
            val protoShape = (rawInfo["proto_shape"] as List<Number>).map { v -> v.toInt() }.toIntArray()
            val rawDet = GoldenTestLoader.loadFloat32Bin("goldens/${rawInfo["det_file"]}")
            val rawProto = GoldenTestLoader.loadFloat32Bin("goldens/${rawInfo["proto_file"]}")

            val decoded = decoder.decode(
                StageOneRawOutput(rawDet, detShape, rawProto, protoShape),
                letterbox,
                config
            )
            val kept = decoded.sortedByDescending { det -> det.score }.take(config.maxItems)
            val expectedList = golden["decoded_detections"] as List<Map<String, Any?>>
            assertEquals("Detection count mismatch on $caseName", expectedList.size, kept.size)

            for (detIdx in kept.indices) {
                val actual = kept[detIdx]
                val expected = expectedList[detIdx]
                val expectedBox = (expected["box_xyxy"] as List<Number>).map { v -> v.toFloat() }

                for (coordIdx in 0 until 4) {
                    val err = abs(actual.boxXyxy[coordIdx] - expectedBox[coordIdx])
                    assertTrue("Box error $err > 1.0 px on $caseName[$detIdx]", err <= 1.0f)
                }

                assertEquals((expected["score"] as Number).toDouble(), actual.score.toDouble(), 1e-4)

                val sampleIndices = expected["mask_sample_indices"] as List<Number>
                val sampleBits = expected["mask_sample_bits"] as List<Number>
                var intersection = 0
                var union = 0

                for (pos in sampleIndices.indices) {
                    val actualBit = if (actual.mask[sampleIndices[pos].toInt()] != 0.toByte()) 1 else 0
                    val expectedBit = sampleBits[pos].toInt()

                    if (actualBit == 1 && expectedBit == 1) {
                        intersection += 1
                    }

                    if (actualBit == 1 || expectedBit == 1) {
                        union += 1
                    }
                }

                val iou = if (union == 0) 1.0 else intersection.toDouble() / union.toDouble()
                assertTrue("Mask IoU $iou < 0.95 on $caseName[$detIdx]", iou >= 0.95)
            }
        }
    }
}
