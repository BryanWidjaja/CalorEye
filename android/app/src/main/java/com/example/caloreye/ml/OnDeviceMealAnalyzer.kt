package com.example.caloreye.ml

import android.graphics.Bitmap
import com.example.caloreye.data.NutritionCatalog
import com.example.caloreye.ml.decode.DecodeConfig
import com.example.caloreye.ml.decode.DecodedDetection
import com.example.caloreye.ml.decode.MaskContourExtractor
import com.example.caloreye.ml.decode.YoloMaskDecoder
import com.example.caloreye.ml.policy.ClassificationPolicy
import com.example.caloreye.ml.policy.LabelSpace
import com.example.caloreye.ml.policy.PolicyConfig
import com.example.caloreye.ml.preprocess.ImagePreprocessor
import com.example.caloreye.ml.runner.StageOneRunner
import com.example.caloreye.ml.runner.StageTwoRunner
import com.example.caloreye.model.DetectedFood
import com.example.caloreye.model.DishCandidate
import com.example.caloreye.model.MealAnalysis
import com.example.caloreye.model.NutritionSummary
import kotlin.math.roundToInt

class OnDeviceMealAnalyzer(
        private val stageOneRunner: StageOneRunner,
        private val stageTwoRunner: StageTwoRunner,
        private val nutritionCatalog: NutritionCatalog,
        private val labelSpace: LabelSpace,
        private val policyConfig: PolicyConfig,
        private val decodeConfig: DecodeConfig
) : MealAnalyzer {
    companion object {
        private const val TOP_K_COUNT = 3
        private const val SCORE_ROUND_FACTOR = 10000.0
        private const val NANOS_PER_MS = 1_000_000.0
        private const val CHANNEL_COUNT = 3
    }

    private val preprocessor = ImagePreprocessor()
    private val decoder = YoloMaskDecoder()
    private val policy = ClassificationPolicy()

    override fun analyze(bitmap: Bitmap): MealAnalysis {
        val width = bitmap.width
        val height = bitmap.height
        val rgbPixels = IntArray(width * height)
        bitmap.getPixels(rgbPixels, 0, width, 0, 0, width, height)

        return analyzePixels(rgbPixels, width, height)
    }

    fun analyzePixels(rgbPixels: IntArray, width: Int, height: Int): MealAnalysis {
        val startedTotalNs = System.nanoTime()
        val (stageOneInput, letterbox) = preprocessor.prepareStageOneInput(rgbPixels, width, height)
        val startedStageOneNs = System.nanoTime()
        val rawOutput = stageOneRunner.run(
            stageOneInput,
            intArrayOf(1, CHANNEL_COUNT, decodeConfig.inputSize, decodeConfig.inputSize)
        )
        val stageOneMs = (System.nanoTime() - startedStageOneNs) / NANOS_PER_MS
        val kept = decoder.decode(rawOutput, letterbox, decodeConfig)
            .sortedByDescending { detection -> detection.score }
            .take(decodeConfig.maxItems)

        val startedStageTwoNs = System.nanoTime()
        val items = classifyDetections(kept, rgbPixels, width, height)
        val stageTwoMs = (System.nanoTime() - startedStageTwoNs) / NANOS_PER_MS
        val totalMs = (System.nanoTime() - startedTotalNs) / NANOS_PER_MS

        return MealAnalysis(
            imageWidth = width,
            imageHeight = height,
            items = items,
            total = NutritionSummary.fromItems(items),
            modelVersions = mapOf(
                "stage_one" to "yolo26n-seg",
                "stage_two" to "efficientnet-b0-wide"
            ),
            timingMs = mapOf(
                "stage1" to NutritionSummary.roundOneDecimal(stageOneMs),
                "stage2" to NutritionSummary.roundOneDecimal(stageTwoMs),
                "total" to NutritionSummary.roundOneDecimal(totalMs)
            )
        )
    }

    private fun classifyDetections(
            kept: List<DecodedDetection>,
            rgbPixels: IntArray,
            width: Int,
            height: Int
    ): List<DetectedFood> {
        val items = mutableListOf<DetectedFood>()

        for ((itemId, detection) in kept.withIndex()) {
            val cropBox = preprocessor.cropBoxWithMargin(detection.boxXyxy, width, height)
            val stageTwoInput = preprocessor.prepareStageTwoInput(rgbPixels, width, height, cropBox)
            val logits = stageTwoRunner.run(
                stageTwoInput,
                intArrayOf(1, CHANNEL_COUNT, decodeConfig.stageTwoSize, decodeConfig.stageTwoSize)
            )
            items.add(buildDetectedFood(itemId, detection, logits))
        }

        return items
    }

    private fun buildDetectedFood(
            itemId: Int,
            detection: DecodedDetection,
            logits: FloatArray
    ): DetectedFood {
        val probs = policy.applyTemperature(logits, policyConfig.temperature)
        val ranked = probs.indices.sortedByDescending { index -> probs[index] }.take(TOP_K_COUNT)
        val top3 = ranked.map { index ->
            val labelClass = labelSpace.classes[index]
            DishCandidate(
                classId = labelClass.classId,
                label = labelClass.nameId,
                score = roundScore(probs[index].toDouble())
            )
        }
        val polygon = MaskContourExtractor.extractLargestPolygon(
            detection.mask,
            detection.maskWidth,
            detection.maskHeight
        )
        val baseFood = DetectedFood(
            itemId = itemId,
            box = detection.boxXyxy.toList(),
            maskPolygon = polygon,
            classId = top3[0].classId,
            label = top3[0].label,
            labelEn = top3[0].label,
            score = top3[0].score,
            top3 = top3,
            kcal = null,
            grams = null,
            proteinG = null,
            carbsG = null,
            fatG = null,
            nutritionStatus = "missing",
            isNotFood = false
        )

        return nutritionCatalog.applyCandidate(baseFood, top3[0])
    }

    private fun roundScore(value: Double): Double {
        return (value * SCORE_ROUND_FACTOR).roundToInt() / SCORE_ROUND_FACTOR
    }
}
