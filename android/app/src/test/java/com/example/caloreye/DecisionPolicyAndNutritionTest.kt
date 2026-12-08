package com.example.caloreye

import com.example.caloreye.data.NutritionCatalog
import com.example.caloreye.ml.BundleLoader
import com.example.caloreye.ml.policy.ClassificationPolicy
import com.example.caloreye.ml.policy.LabelClass
import com.example.caloreye.ml.policy.LabelSpace
import com.example.caloreye.ml.policy.PolicyConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class DecisionPolicyAndNutritionTest {
    private val policy = ClassificationPolicy()

    @Suppress("UNCHECKED_CAST")
    @Test
    fun policyGoldensMatchExactly() {
        val root = GoldenTestLoader.loadJsonMap("goldens/policy_v1.json")
        val labelSpaceMap = root["label_space"] as Map<String, Any?>
        val rawClasses = labelSpaceMap["classes"] as List<Map<String, Any?>>
        val classes = rawClasses.map { row ->
            LabelClass(
                s2Index = (row["s2_index"] as Number).toInt(),
                classId = row["class_id"].toString(),
                nameId = row["name_id"].toString(),
                admitted = row["admitted"] as Boolean,
                groupId = row["group_id"]?.toString() ?: ""
            )
        }
        val labelSpace = LabelSpace(
            mode = labelSpaceMap["mode"].toString(),
            classes = classes,
            notFoodIndex = (labelSpaceMap["not_food_index"] as Number).toInt()
        )
        val rawPolicies = root["policies"] as Map<String, Map<String, Any?>>
        val policies = rawPolicies.mapValues { (_, p) ->
            PolicyConfig(
                temperature = (p["temperature"] as Number).toFloat(),
                tauItemLow = (p["tau_item_low"] as Number).toFloat(),
                tauItem = (p["tau_item"] as Number).toFloat(),
                tauNf = (p["tau_nf"] as Number).toFloat(),
                tauDish = (p["tau_dish"] as? Number)?.toFloat(),
                tauGroup = (p["tau_group"] as Number).toFloat(),
                maxItems = 12
            )
        }
        val cases = root["cases"] as List<Map<String, Any?>>

        for (testCase in cases) {
            val name = testCase["name"].toString()
            val policyCfg = policies[testCase["policy"].toString()]!!
            val s1 = (testCase["s1"] as Number).toFloat()
            val probs = (testCase["probabilities"] as List<Number>).map { v -> v.toFloat() }.toFloatArray()
            val expected = testCase["expected"] as Map<String, Any?>

            val actual = policy.decide(s1, probs, labelSpace, policyCfg)

            assertEquals("State mismatch on $name", expected["state"], actual.state)
            assertEquals("Class mismatch on $name", expected["class_id"], actual.classId)
            assertEquals("Chips mismatch on $name", expected["chips"], actual.chips)
            assertEquals(
                "Confidence mismatch on $name",
                (expected["confidence"] as Number).toDouble(),
                actual.confidence.toDouble(),
                1e-5
            )
        }
    }

    @Test
    fun nutritionCatalogReadsShippedCsvAndBundleConfigs() {
        val csvFile = GoldenTestLoader.resolveRepoFile("backend/data/nutrition_v1.csv")
        val catalog = NutritionCatalog(csvFile.readText(Charsets.UTF_8))

        val rendang = catalog.lookup("39")
        assertNotNull(rendang)
        assertEquals(193.0, rendang!!.kcalPer100g!!, 0.01)
        assertEquals(100.0, rendang.defaultPortionG!!, 0.01)

        val klepon = catalog.lookup("99")
        assertNotNull(klepon)
        assertNull(klepon!!.kcalPer100g)
        assertEquals("missing", klepon.status)

        val labelSpaceFile = GoldenTestLoader.resolveRepoFile("data/models/baseline-v3-wide/label_space.json")
        val labelSpace = BundleLoader.parseLabelSpace(labelSpaceFile.readText(Charsets.UTF_8))
        assertEquals(107, labelSpace.classes.size)
    }
}
