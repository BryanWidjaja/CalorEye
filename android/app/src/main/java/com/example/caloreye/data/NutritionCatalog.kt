package com.example.caloreye.data

import com.example.caloreye.model.DetectedFood
import com.example.caloreye.model.DishCandidate
import com.example.caloreye.model.NutritionEntry
import com.example.caloreye.model.NutritionSummary

class NutritionCatalog(csvText: String) {
    companion object {
        private const val GRAMS_PER_HUNDRED = 100.0
        private const val STATUS_MISSING = "missing"
        private const val NOT_FOOD_CLASS_ID = "bukan_makanan"
        private const val MIN_CSV_COLUMNS = 10
        private const val COL_CLASS_ID = 0
        private const val COL_NAME_ID = 1
        private const val COL_NAME_EN = 2
        private const val COL_KCAL = 3
        private const val COL_PROTEIN = 4
        private const val COL_CARBS = 5
        private const val COL_FAT = 6
        private const val COL_PORTION = 7
        private const val COL_STATUS = 8
        private const val COL_SOURCE = 9
    }

    private val entries = mutableMapOf<String, NutritionEntry>()

    init {
        val lines = mutableListOf<String>()

        for (rawLine in csvText.lineSequence()) {
            if (rawLine.isNotBlank()) {
                lines.add(rawLine)
            }
        }

        for (index in 1 until lines.size) {
            val cols = parseCsvLine(lines[index])

            if (cols.size < MIN_CSV_COLUMNS) {
                continue
            }

            val classId = cols[COL_CLASS_ID].trim()
            entries[classId] = NutritionEntry(
                classId = classId,
                nameId = cols[COL_NAME_ID].trim(),
                nameEn = cols[COL_NAME_EN].trim(),
                kcalPer100g = cols[COL_KCAL].trim().toDoubleOrNull(),
                proteinGPer100g = cols[COL_PROTEIN].trim().toDoubleOrNull(),
                carbsGPer100g = cols[COL_CARBS].trim().toDoubleOrNull(),
                fatGPer100g = cols[COL_FAT].trim().toDoubleOrNull(),
                defaultPortionG = cols[COL_PORTION].trim().toDoubleOrNull(),
                status = cols[COL_STATUS].trim(),
                source = cols[COL_SOURCE].trim()
            )
        }
    }

    fun lookup(classId: String): NutritionEntry? {
        return entries[classId]
    }

    fun applyCandidate(item: DetectedFood, choice: DishCandidate): DetectedFood {
        if (choice.classId == NOT_FOOD_CLASS_ID) {
            return item.copy(
                classId = choice.classId,
                label = choice.label,
                labelEn = choice.label,
                score = choice.score,
                kcal = null,
                grams = null,
                proteinG = null,
                carbsG = null,
                fatG = null,
                nutritionStatus = STATUS_MISSING,
                isNotFood = true
            )
        }

        val entry = lookup(choice.classId)
        val grams = entry?.defaultPortionG
        val kcal = scaleMacro(entry?.kcalPer100g, grams)
        var status = STATUS_MISSING

        if (entry != null && kcal != null) {
            status = entry.status
        }

        return item.copy(
            classId = choice.classId,
            label = choice.label,
            labelEn = entry?.nameEn ?: choice.label,
            score = choice.score,
            kcal = kcal,
            grams = grams,
            proteinG = scaleMacro(entry?.proteinGPer100g, grams),
            carbsG = scaleMacro(entry?.carbsGPer100g, grams),
            fatG = scaleMacro(entry?.fatGPer100g, grams),
            nutritionStatus = status,
            isNotFood = false
        )
    }

    private fun scaleMacro(per100g: Double?, grams: Double?): Double? {
        if (per100g == null || grams == null) {
            return null
        }

        return NutritionSummary.roundOneDecimal(per100g * grams / GRAMS_PER_HUNDRED)
    }

    private fun parseCsvLine(line: String): List<String> {
        val fields = mutableListOf<String>()
        val current = StringBuilder()
        var isInsideQuotes = false

        for (character in line) {
            if (character == '"') {
                isInsideQuotes = !isInsideQuotes
            } else if (character == ',' && !isInsideQuotes) {
                fields.add(current.toString())
                current.setLength(0)
            } else {
                current.append(character)
            }
        }

        fields.add(current.toString())

        return fields
    }
}
