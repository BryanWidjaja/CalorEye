package com.example.caloreye.data

import com.example.caloreye.model.DetectedFood
import com.example.caloreye.model.DishCandidate
import com.example.caloreye.model.MealAnalysis
import com.example.caloreye.model.NutritionSummary
import java.util.Locale

object MealAnalysisJson {
    private const val PERCENT_SCALE = 100

    @Suppress("UNCHECKED_CAST")
    fun parse(jsonText: String): MealAnalysis {
        val root = MiniJson(jsonText).readValue() as Map<String, Any?>
        val rawItems = root["items"] as? List<Map<String, Any?>> ?: emptyList()
        val items = mutableListOf<DetectedFood>()

        for (itemMap in rawItems) {
            items.add(parseItem(itemMap))
        }

        val totalMap = root["total"] as? Map<String, Any?> ?: emptyMap()
        val total = NutritionSummary(
            kcal = asDouble(totalMap["kcal"]) ?: 0.0,
            proteinG = asDouble(totalMap["protein_g"]) ?: 0.0,
            carbsG = asDouble(totalMap["carbs_g"]) ?: 0.0,
            fatG = asDouble(totalMap["fat_g"]) ?: 0.0,
            itemsWithoutKcal = asInt(totalMap["items_without_kcal"]) ?: 0
        )

        return MealAnalysis(
            imageWidth = asInt(root["image_width"]) ?: 0,
            imageHeight = asInt(root["image_height"]) ?: 0,
            items = items,
            total = total,
            modelVersions = parseStringMap(root["model_versions"] as? Map<String, Any?>),
            timingMs = parseDoubleMap(root["timing_ms"] as? Map<String, Any?>)
        )
    }

    fun toJson(analysis: MealAnalysis): String {
        val serializedItems = mutableListOf<String>()

        for (item in analysis.items) {
            serializedItems.add(serializeItem(item))
        }

        val total = analysis.total
        val totalJson = (
            "{\"kcal\":${total.kcal},\"protein_g\":${total.proteinG}," +
                "\"carbs_g\":${total.carbsG},\"fat_g\":${total.fatG}," +
                "\"items_without_kcal\":${total.itemsWithoutKcal}}"
            )
        val timingPairs = mutableListOf<String>()

        for ((key, value) in analysis.timingMs) {
            timingPairs.add("\"$key\":$value")
        }

        val itemsArray = serializedItems.joinToString(",")
        val timingBody = timingPairs.joinToString(",")

        return (
            "{\"image_width\":${analysis.imageWidth},\"image_height\":${analysis.imageHeight}," +
                "\"items\":[$itemsArray],\"total\":$totalJson,\"timing_ms\":{$timingBody}}"
            )
    }

    private fun serializeItem(item: DetectedFood): String {
        val boxText = item.box.joinToString(",")
        val candidateStrings = mutableListOf<String>()

        for (candidate in item.top3) {
            candidateStrings.add(
                "{\"class_id\":\"${candidate.classId}\",\"label\":\"${candidate.label}\",\"score\":${candidate.score}}"
            )
        }

        val top3Text = candidateStrings.joinToString(",")

        return (
            "{\"item_id\":${item.itemId},\"box\":[$boxText],\"class_id\":\"${item.classId}\"," +
                "\"label\":\"${item.label}\",\"label_en\":\"${item.labelEn}\",\"score\":${item.score}," +
                "\"top3\":[$top3Text],\"kcal\":${item.kcal},\"grams\":${item.grams}," +
                "\"protein_g\":${item.proteinG},\"carbs_g\":${item.carbsG},\"fat_g\":${item.fatG}," +
                "\"nutrition_status\":\"${item.nutritionStatus}\",\"is_unknown\":${item.isNotFood}}"
            )
    }

    fun formatTotalSummary(total: NutritionSummary): String {
        val base = String.format(
            Locale.US,
            "%.0f kcal  |  P %.1fg  C %.1fg  F %.1fg",
            total.kcal,
            total.proteinG,
            total.carbsG,
            total.fatG
        )

        if (total.itemsWithoutKcal > 0) {
            return "$base (${total.itemsWithoutKcal} unknown)"
        }

        return base
    }

    fun formatItemSummary(item: DetectedFood): String {
        if (item.isNotFood) {
            return "Low confidence or non-food"
        }

        if (item.kcal == null) {
            return "Nutrition unknown"
        }

        val gramsText: String

        if (item.grams != null) {
            gramsText = String.format(Locale.US, "~%.0fg", item.grams)
        } else {
            gramsText = "est."
        }

        return String.format(Locale.US, "%s  |  %.0f kcal", gramsText, item.kcal)
    }

    fun formatConfidencePercent(score: Double): String {
        val percent = Math.round(score * PERCENT_SCALE)

        return "$percent%"
    }

    @Suppress("UNCHECKED_CAST")
    private fun parseItem(itemMap: Map<String, Any?>): DetectedFood {
        val boxRaw = itemMap["box"] as? List<Any?> ?: emptyList()
        val box = mutableListOf<Float>()

        for (coord in boxRaw) {
            val number = asDouble(coord)

            if (number != null) {
                box.add(number.toFloat())
            }
        }

        val polyRaw = itemMap["mask_polygon"] as? List<List<Any?>> ?: emptyList()
        val polygon = mutableListOf<List<Float>>()

        for (pair in polyRaw) {
            val coordX = (asDouble(pair.getOrNull(0)) ?: 0.0).toFloat()
            val coordY = (asDouble(pair.getOrNull(1)) ?: 0.0).toFloat()
            polygon.add(listOf(coordX, coordY))
        }

        val top3Raw = itemMap["top3"] as? List<Map<String, Any?>> ?: emptyList()
        val top3 = mutableListOf<DishCandidate>()

        for (entry in top3Raw) {
            top3.add(
                DishCandidate(
                    classId = entry["class_id"]?.toString() ?: "",
                    label = entry["label"]?.toString() ?: "",
                    score = asDouble(entry["score"]) ?: 0.0
                )
            )
        }

        return DetectedFood(
            itemId = asInt(itemMap["item_id"]) ?: 0,
            box = box,
            maskPolygon = polygon,
            classId = itemMap["class_id"]?.toString() ?: "",
            label = itemMap["label"]?.toString() ?: "unknown",
            labelEn = itemMap["label_en"]?.toString() ?: "",
            score = asDouble(itemMap["score"]) ?: 0.0,
            top3 = top3,
            kcal = asDouble(itemMap["kcal"]),
            grams = asDouble(itemMap["grams"]),
            proteinG = asDouble(itemMap["protein_g"]),
            carbsG = asDouble(itemMap["carbs_g"]),
            fatG = asDouble(itemMap["fat_g"]),
            nutritionStatus = itemMap["nutrition_status"]?.toString() ?: "missing",
            isNotFood = itemMap["is_unknown"] as? Boolean ?: false
        )
    }

    private fun parseStringMap(source: Map<String, Any?>?): Map<String, String> {
        if (source == null) {
            return emptyMap()
        }

        val result = linkedMapOf<String, String>()

        for ((key, value) in source) {
            result[key] = value?.toString() ?: ""
        }

        return result
    }

    private fun parseDoubleMap(source: Map<String, Any?>?): Map<String, Double> {
        if (source == null) {
            return emptyMap()
        }

        val result = linkedMapOf<String, Double>()

        for ((key, value) in source) {
            result[key] = asDouble(value) ?: 0.0
        }

        return result
    }

    private fun asDouble(value: Any?): Double? {
        if (value is Number) {
            return value.toDouble()
        }

        return null
    }

    private fun asInt(value: Any?): Int? {
        if (value is Number) {
            return value.toInt()
        }

        return null
    }
}
