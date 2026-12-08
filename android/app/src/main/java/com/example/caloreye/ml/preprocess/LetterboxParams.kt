package com.example.caloreye.ml.preprocess

data class LetterboxParams(
        val originalWidthPx: Int,
        val originalHeightPx: Int,
        val inputWidthPx: Int,
        val inputHeightPx: Int,
        val resizedWidthPx: Int,
        val resizedHeightPx: Int,
        val padLeftPx: Int,
        val padTopPx: Int,
        val scale: Float
)
