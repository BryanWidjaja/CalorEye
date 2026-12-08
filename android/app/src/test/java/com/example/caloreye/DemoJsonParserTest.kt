package com.example.caloreye

import com.example.caloreye.data.MealAnalysisJson
import com.example.caloreye.model.NutritionSummary
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DemoJsonParserTest {
    @Test
    fun parseReadsItemsAndTotals() {
        val payload = """
            {
              "image_width": 800,
              "image_height": 600,
              "items": [
                {
                  "item_id": 0,
                  "box": [10.0, 20.0, 200.0, 220.0],
                  "mask_polygon": [[10.0, 20.0], [200.0, 20.0], [200.0, 220.0]],
                  "class_id": "39",
                  "label": "Rendang daging",
                  "label_en": "beef rendang",
                  "score": 0.84,
                  "top3": [
                    {"class_id": "39", "label": "Rendang daging", "score": 0.84},
                    {"class_id": "55", "label": "Semur daging", "score": 0.10},
                    {"class_id": "5", "label": "Ayam goreng", "score": 0.06}
                  ],
                  "kcal": 193.0,
                  "grams": 100.0,
                  "protein_g": 22.6,
                  "carbs_g": 7.8,
                  "fat_g": 7.9,
                  "nutrition_status": "[provisional]",
                  "is_unknown": false
                },
                {
                  "item_id": 1,
                  "box": [300.0, 100.0, 400.0, 200.0],
                  "mask_polygon": [],
                  "class_id": "unknown",
                  "label": "unknown",
                  "label_en": "unknown",
                  "score": 0.12,
                  "top3": [],
                  "kcal": null,
                  "grams": null,
                  "protein_g": null,
                  "carbs_g": null,
                  "fat_g": null,
                  "nutrition_status": "unknown",
                  "is_unknown": true
                }
              ],
              "total": {
                "kcal": 193.0,
                "protein_g": 22.6,
                "carbs_g": 7.8,
                "fat_g": 7.9,
                "items_without_kcal": 1
              },
              "model_versions": {"segmenter": "sam3", "classifier": "siglip2-base-384"},
              "timing_ms": {"total": 420.5}
            }
        """.trimIndent()

        val analysis = MealAnalysisJson.parse(payload)

        assertEquals(800, analysis.imageWidth)
        assertEquals(2, analysis.items.size)
        assertEquals("Rendang daging", analysis.items[0].label)
        assertFalse(analysis.items[0].isNotFood)
        assertTrue(analysis.items[1].isNotFood)
        assertNull(analysis.items[1].kcal)
        assertEquals(193.0, analysis.total.kcal, 0.01)
        assertEquals(1, analysis.total.itemsWithoutKcal)
    }

    @Test
    fun formatTotalSummaryIncludesMacrosAndUnknownCount() {
        val total = NutritionSummary(
            kcal = 450.0,
            proteinG = 28.5,
            carbsG = 42.0,
            fatG = 14.2,
            itemsWithoutKcal = 1
        )

        val formatted = MealAnalysisJson.formatTotalSummary(total)

        assertEquals("450 kcal  |  P 28.5g  C 42.0g  F 14.2g (1 unknown)", formatted)
    }
}
