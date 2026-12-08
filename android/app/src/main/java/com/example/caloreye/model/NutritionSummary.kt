package com.example.caloreye.model

import kotlin.math.roundToInt

data class NutritionSummary(
        val kcal: Double,
        val proteinG: Double,
        val carbsG: Double,
        val fatG: Double,
        val itemsWithoutKcal: Int
) {
    companion object {
        private const val ROUND_FACTOR = 10.0

        fun fromItems(items: List<DetectedFood>): NutritionSummary {
            var kcalSum = 0.0
            var proteinSum = 0.0
            var carbsSum = 0.0
            var fatSum = 0.0
            var missingCount = 0

            for (item in items) {
                if (item.kcal == null) {
                    missingCount += 1
                } else {
                    kcalSum += item.kcal
                }

                proteinSum += item.proteinG ?: 0.0
                carbsSum += item.carbsG ?: 0.0
                fatSum += item.fatG ?: 0.0
            }

            return NutritionSummary(
                kcal = roundOneDecimal(kcalSum),
                proteinG = roundOneDecimal(proteinSum),
                carbsG = roundOneDecimal(carbsSum),
                fatG = roundOneDecimal(fatSum),
                itemsWithoutKcal = missingCount
            )
        }

        fun roundOneDecimal(value: Double): Double {
            return (value * ROUND_FACTOR).roundToInt() / ROUND_FACTOR
        }
    }
}
