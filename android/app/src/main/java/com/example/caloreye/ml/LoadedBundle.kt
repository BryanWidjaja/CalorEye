package com.example.caloreye.ml

import com.example.caloreye.data.NutritionCatalog

data class LoadedBundle(
        val analyzer: OnDeviceMealAnalyzer,
        val nutritionCatalog: NutritionCatalog,
        val loadMs: Double
)
