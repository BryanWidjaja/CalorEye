package com.example.caloreye.model

data class MealAnalysis(
        val imageWidth: Int,
        val imageHeight: Int,
        val items: List<DetectedFood>,
        val total: NutritionSummary,
        val modelVersions: Map<String, String>,
        val timingMs: Map<String, Double>
)
