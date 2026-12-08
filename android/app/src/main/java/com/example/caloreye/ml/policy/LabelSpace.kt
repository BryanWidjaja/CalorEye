package com.example.caloreye.ml.policy

data class LabelSpace(
        val mode: String,
        val classes: List<LabelClass>,
        val notFoodIndex: Int
)
