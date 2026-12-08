package com.example.caloreye.ml

import android.content.Context
import com.example.caloreye.data.MiniJson
import com.example.caloreye.data.NutritionCatalog
import com.example.caloreye.ml.decode.DecodeConfig
import com.example.caloreye.ml.policy.LabelClass
import com.example.caloreye.ml.policy.LabelSpace
import com.example.caloreye.ml.policy.PolicyConfig
import com.example.caloreye.ml.runner.ExecuTorchStageOneRunner
import com.example.caloreye.ml.runner.ExecuTorchStageTwoRunner
import java.io.File

object BundleLoader {
    private const val BUNDLE_ASSET_DIR = "bundle"
    private const val NANOS_PER_MS = 1_000_000.0

    fun load(context: Context): LoadedBundle {
        val startedNs = System.nanoTime()
        val bundleDir = File(context.filesDir, BUNDLE_ASSET_DIR)
        bundleDir.mkdirs()

        val stageOnePath = copyAssetIfNeeded(
            context,
            "$BUNDLE_ASSET_DIR/stage_one.pte",
            File(bundleDir, "stage_one.pte")
        )
        val stageTwoPath = copyAssetIfNeeded(
            context,
            "$BUNDLE_ASSET_DIR/stage_two.pte",
            File(bundleDir, "stage_two.pte")
        )

        val labelSpace = parseLabelSpace(readAssetText(context, "$BUNDLE_ASSET_DIR/label_space.json"))
        val policy = parsePolicy(readAssetText(context, "$BUNDLE_ASSET_DIR/policy.json"))
        val decodeConfig = parseDecodeConfig(readAssetText(context, "$BUNDLE_ASSET_DIR/decode.json"))
        val nutritionCatalog = NutritionCatalog(readAssetText(context, "$BUNDLE_ASSET_DIR/nutrition.csv"))

        val analyzer = OnDeviceMealAnalyzer(
            stageOneRunner = ExecuTorchStageOneRunner(stageOnePath),
            stageTwoRunner = ExecuTorchStageTwoRunner(stageTwoPath),
            nutritionCatalog = nutritionCatalog,
            labelSpace = labelSpace,
            policyConfig = policy,
            decodeConfig = decodeConfig
        )
        val loadMs = (System.nanoTime() - startedNs) / NANOS_PER_MS

        return LoadedBundle(analyzer, nutritionCatalog, loadMs)
    }

    @Suppress("UNCHECKED_CAST")
    fun parseLabelSpace(jsonText: String): LabelSpace {
        val root = MiniJson(jsonText).readValue() as Map<String, Any?>
        val rawClasses = root["classes"] as List<Map<String, Any?>>
        val parsed = rawClasses.map { entry ->
            LabelClass(
                s2Index = (entry["s2_index"] as Number).toInt(),
                classId = entry["class_id"].toString(),
                nameId = entry["name_id"].toString(),
                admitted = entry["admitted"] as Boolean,
                groupId = entry["group_id"]?.toString() ?: ""
            )
        }.sortedBy { item -> item.s2Index }

        return LabelSpace(
            mode = root["mode"].toString(),
            classes = parsed,
            notFoodIndex = (root["not_food_index"] as Number).toInt()
        )
    }

    @Suppress("UNCHECKED_CAST")
    fun parsePolicy(jsonText: String): PolicyConfig {
        val root = MiniJson(jsonText).readValue() as Map<String, Any?>

        return PolicyConfig(
            temperature = (root["temperature"] as Number).toFloat(),
            tauItemLow = (root["tau_item_low"] as Number).toFloat(),
            tauItem = (root["tau_item"] as Number).toFloat(),
            tauNf = (root["tau_nf"] as Number).toFloat(),
            tauDish = (root["tau_dish"] as? Number)?.toFloat(),
            tauGroup = (root["tau_group"] as Number).toFloat(),
            maxItems = (root["max_items"] as Number).toInt()
        )
    }

    @Suppress("UNCHECKED_CAST")
    fun parseDecodeConfig(jsonText: String): DecodeConfig {
        val root = MiniJson(jsonText).readValue() as Map<String, Any?>
        val stageOneMap = root["stage_one"] as Map<String, Any?>
        val stageTwoMap = root["stage_two"] as Map<String, Any?>

        return DecodeConfig(
            classCount = (stageOneMap["class_count"] as Number).toInt(),
            scoreThreshold = (stageOneMap["score_threshold"] as Number).toFloat(),
            nmsIouThreshold = (stageOneMap["nms_iou_threshold"] as Number).toFloat(),
            maxDetections = (stageOneMap["max_detections"] as Number).toInt(),
            maskIouThreshold = (stageOneMap["mask_iou_threshold"] as Number).toFloat(),
            containmentThreshold = (stageOneMap["containment_threshold"] as Number).toFloat(),
            boxIouGuard = (stageOneMap["box_iou_guard"] as Number).toFloat(),
            maxItems = (stageOneMap["max_items"] as Number).toInt(),
            inputSize = (stageOneMap["input_size"] as Number).toInt(),
            stageTwoSize = (stageTwoMap["input_size"] as Number).toInt()
        )
    }

    private fun readAssetText(context: Context, assetPath: String): String {
        return context.assets.open(assetPath).bufferedReader(Charsets.UTF_8).use { reader ->
            reader.readText()
        }
    }

    private fun copyAssetIfNeeded(
            context: Context,
            assetPath: String,
            targetFile: File
    ): String {
        if (targetFile.exists() && targetFile.length() > 0L) {
            return targetFile.absolutePath
        }

        val assetBytes = context.assets.open(assetPath).use { stream ->
            stream.readBytes()
        }
        targetFile.writeBytes(assetBytes)

        return targetFile.absolutePath
    }
}
