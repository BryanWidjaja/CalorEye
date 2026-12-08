package com.example.caloreye.ml.policy

data class PolicyConfig(
        val temperature: Float,
        val tauItemLow: Float,
        val tauItem: Float,
        val tauNf: Float,
        val tauDish: Float?,
        val tauGroup: Float,
        val maxItems: Int
)
