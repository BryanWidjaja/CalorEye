package com.example.caloreye.model

data class DetectedFood(
        val itemId: Int,
        val box: List<Float>,
        val maskPolygon: List<List<Float>>,
        val classId: String,
        val label: String,
        val labelEn: String,
        val score: Double,
        val top3: List<DishCandidate>,
        val kcal: Double?,
        val grams: Double?,
        val proteinG: Double?,
        val carbsG: Double?,
        val fatG: Double?,
        val nutritionStatus: String,
        val isNotFood: Boolean
)
