package com.example.caloreye

import com.example.caloreye.data.NutritionCatalog
import com.example.caloreye.ml.BundleLoader
import com.example.caloreye.ml.OnDeviceMealAnalyzer
import com.example.caloreye.ml.runner.StageOneRawOutput
import com.example.caloreye.ml.runner.StageOneRunner
import com.example.caloreye.ml.runner.StageTwoRunner
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OnDevicePipelineTest {
    @Suppress("UNCHECKED_CAST")
    @Test
    fun onDeviceMealAnalyzerMatchesGoldenResultsAcrossAllSixImages() {
        val labelSpace = BundleLoader.parseLabelSpace(
            GoldenTestLoader.resolveRepoFile("data/models/baseline-v3-wide/label_space.json")
                .readText(Charsets.UTF_8)
        )
        val policy = BundleLoader.parsePolicy(
            GoldenTestLoader.resolveRepoFile("data/models/baseline-v3-wide/policy.json")
                .readText(Charsets.UTF_8)
        )
        val decodeConfig = BundleLoader.parseDecodeConfig(
            GoldenTestLoader.resolveRepoFile("android/app/src/main/assets/bundle/decode.json")
                .readText(Charsets.UTF_8)
        )
        val nutritionCatalog = NutritionCatalog(
            GoldenTestLoader.resolveRepoFile("backend/data/nutrition_v1.csv")
                .readText(Charsets.UTF_8)
        )

        val index = GoldenTestLoader.loadJsonMap("goldens/index.json")
        val cases = index["cases"] as List<Map<String, Any?>>

        for (entry in cases) {
            val caseName = entry["case"].toString()
            val golden = GoldenTestLoader.loadJsonMap("goldens/$caseName.json")
            val rawInfo = golden["stage_one_raw"] as Map<String, Any?>
            val detShape = (rawInfo["det_shape"] as List<Number>).map { v -> v.toInt() }.toIntArray()
            val protoShape = (rawInfo["proto_shape"] as List<Number>).map { v -> v.toInt() }.toIntArray()
            val rawDet = GoldenTestLoader.loadFloat32Bin("goldens/${rawInfo["det_file"]}")
            val rawProto = GoldenTestLoader.loadFloat32Bin("goldens/${rawInfo["proto_file"]}")
            val logitsList = golden["stage_two_logits"] as List<List<Number>>

            var s2Cursor = 0
            val s1Runner = object : StageOneRunner {
                override fun run(inputNchw: FloatArray, inputShape: IntArray): StageOneRawOutput {
                    return StageOneRawOutput(rawDet, detShape, rawProto, protoShape)
                }

                override fun close() {}
            }
            val s2Runner = object : StageTwoRunner {
                override fun run(inputNchw: FloatArray, inputShape: IntArray): FloatArray {
                    val row = logitsList[s2Cursor]
                    s2Cursor += 1

                    return row.map { v -> v.toFloat() }.toFloatArray()
                }

                override fun close() {}
            }

            val analyzer = OnDeviceMealAnalyzer(
                stageOneRunner = s1Runner,
                stageTwoRunner = s2Runner,
                nutritionCatalog = nutritionCatalog,
                labelSpace = labelSpace,
                policyConfig = policy,
                decodeConfig = decodeConfig
            )

            val imageFile = golden["image_file"].toString()
            val (pixels, imgWidth, imgHeight) = GoldenTestLoader.loadRgbPixels("goldens/$imageFile")
            val actual = analyzer.analyzePixels(pixels, imgWidth, imgHeight)
            val expectedDemo = golden["demo_result"] as Map<String, Any?>
            val expectedItems = expectedDemo["items"] as List<Map<String, Any?>>
            assertEquals("Item count mismatch on $caseName", expectedItems.size, actual.items.size)

            for (itemIdx in expectedItems.indices) {
                val expectedItem = expectedItems[itemIdx]
                val actualItem = actual.items[itemIdx]
                assertEquals("Label mismatch on $caseName[$itemIdx]", expectedItem["label"], actualItem.label)
                val expectedKcal = (expectedItem["kcal"] as? Number)?.toDouble()

                if (expectedKcal == null) {
                    assertEquals(null, actualItem.kcal)
                } else {
                    val diff = abs((actualItem.kcal ?: -1.0) - expectedKcal)
                    assertTrue("Kcal diff $diff > 0.5 on $caseName[$itemIdx]", diff <= 0.5)
                }
            }
        }
    }
}
