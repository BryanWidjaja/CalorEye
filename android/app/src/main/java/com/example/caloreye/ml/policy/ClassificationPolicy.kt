package com.example.caloreye.ml.policy

import kotlin.math.exp

class ClassificationPolicy {
    companion object {
        private const val CHIP_LIMIT = 3
        const val STATE_PREFILL = "prefill"
        const val STATE_CONFIRM = "confirm"
        const val STATE_SEARCH = "search"
        const val STATE_HIDE = "hide"
    }

    fun applyTemperature(logits: FloatArray, temperature: Float): FloatArray {
        val scaled = DoubleArray(logits.size)
        var maxVal = Double.NEGATIVE_INFINITY

        for (index in logits.indices) {
            val value = logits[index].toDouble() / temperature.toDouble()
            scaled[index] = value

            if (value > maxVal) {
                maxVal = value
            }
        }

        val probs = FloatArray(logits.size)
        var sum = 0.0
        val exps = DoubleArray(logits.size)

        for (index in scaled.indices) {
            val expVal = exp(scaled[index] - maxVal)
            exps[index] = expVal
            sum += expVal
        }

        for (index in exps.indices) {
            probs[index] = (exps[index] / sum).toFloat()
        }

        return probs
    }

    fun decide(
            stageOneScore: Float,
            probabilities: FloatArray,
            labelSpace: LabelSpace,
            policy: PolicyConfig
    ): PolicyDecision {
        val topIndex = findArgMax(probabilities)
        val topProb = probabilities[topIndex]
        val topClass = labelSpace.classes[topIndex]
        val isNotFoodTop = topIndex == labelSpace.notFoodIndex
        val isConfidentNotFood = isNotFoodTop && topProb >= policy.tauNf
        val isTopAdmitted = topClass.admitted && !isNotFoodTop

        if (isConfidentNotFood && stageOneScore < policy.tauItem) {
            return PolicyDecision(STATE_HIDE, topClass.classId, emptyList(), topProb)
        }

        if (policy.tauDish != null && isTopAdmitted && topProb >= policy.tauDish) {
            return PolicyDecision(STATE_PREFILL, topClass.classId, listOf(topClass.classId), topProb)
        }

        val confirmDecision = tryGroupConfirm(probabilities, labelSpace, policy)

        if (confirmDecision != null) {
            return confirmDecision
        }

        var searchClassId: String? = topClass.classId

        if (isNotFoodTop) {
            searchClassId = null
        }

        return PolicyDecision(STATE_SEARCH, searchClassId, emptyList(), topProb)
    }

    private fun tryGroupConfirm(
            probabilities: FloatArray,
            labelSpace: LabelSpace,
            policy: PolicyConfig
    ): PolicyDecision? {
        val admittedIndices = mutableListOf<Int>()

        for ((index, labelClass) in labelSpace.classes.withIndex()) {
            if (labelClass.admitted && index != labelSpace.notFoodIndex) {
                admittedIndices.add(index)
            }
        }

        if (admittedIndices.isEmpty()) {
            return null
        }

        var bestAdmitted = admittedIndices[0]

        for (index in admittedIndices) {
            if (probabilities[index] > probabilities[bestAdmitted]) {
                bestAdmitted = index
            }
        }

        val family = familyKey(labelSpace.classes[bestAdmitted])
        val members = admittedIndices.filter { index -> familyKey(labelSpace.classes[index]) == family }
        var groupProb = 0f

        for (index in members) {
            groupProb += probabilities[index]
        }

        if (groupProb < policy.tauGroup) {
            return null
        }

        val chips = members
            .sortedByDescending { index -> probabilities[index] }
            .take(CHIP_LIMIT)
            .map { index -> labelSpace.classes[index].classId }

        return PolicyDecision(STATE_CONFIRM, chips[0], chips, groupProb)
    }

    private fun findArgMax(probabilities: FloatArray): Int {
        var topIndex = 0

        for (index in 1 until probabilities.size) {
            if (probabilities[index] > probabilities[topIndex]) {
                topIndex = index
            }
        }

        return topIndex
    }

    private fun familyKey(labelClass: LabelClass): String {
        if (labelClass.groupId.isNotEmpty()) {
            return "group:${labelClass.groupId}"
        }

        return "class:${labelClass.classId}"
    }
}
