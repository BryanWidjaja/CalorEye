package com.example.caloreye.ml.policy

data class PolicyDecision(
        val state: String,
        val classId: String?,
        val chips: List<String>,
        val confidence: Float
)
