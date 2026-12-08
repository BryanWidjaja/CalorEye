package com.example.caloreye.ml

import android.graphics.Bitmap
import com.example.caloreye.model.MealAnalysis

interface MealAnalyzer {
    fun analyze(bitmap: Bitmap): MealAnalysis
}
