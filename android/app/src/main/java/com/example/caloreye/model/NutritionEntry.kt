package com.example.caloreye.model

data class NutritionEntry(
        val classId: String,
        val nameId: String,
        val nameEn: String,
        val kcalPer100g: Double?,
        val proteinGPer100g: Double?,
        val carbsGPer100g: Double?,
        val fatGPer100g: Double?,
        val defaultPortionG: Double?,
        val status: String,
        val source: String
)
