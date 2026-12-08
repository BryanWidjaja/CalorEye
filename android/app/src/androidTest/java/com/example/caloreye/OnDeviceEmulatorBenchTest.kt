package com.example.caloreye

import android.graphics.BitmapFactory
import android.os.Debug
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.caloreye.data.MealAnalysisJson
import com.example.caloreye.ml.BundleLoader
import java.io.File
import java.util.Locale
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class OnDeviceEmulatorBenchTest {
    @Test
    fun benchmarkTwentyRunsAndSaveGoldenSamples() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val loaded = BundleLoader.load(context)
        val inputDir = File("/data/local/tmp/caloreye_goldens")
        val outDir = File("/sdcard/Download/caloreye_bench")
        outDir.mkdirs()

        val imageFiles = inputDir.listFiles { file -> file.name.endsWith(".png") }
            ?.sortedBy { file -> file.name }
            ?: emptyList()
        assertTrue("Expected pushed golden PNGs in ${inputDir.absolutePath}", imageFiles.isNotEmpty())

        val totalTimes = mutableListOf<Double>()
        val stageOneTimes = mutableListOf<Double>()
        val stageTwoTimes = mutableListOf<Double>()
        var peakNativeMb = 0.0

        for ((index, imageFile) in imageFiles.withIndex()) {
            val bitmap = BitmapFactory.decodeFile(imageFile.absolutePath)
            val analysis = loaded.analyzer.analyze(bitmap)
            File(outDir, "sample_${index + 1}_result.json").writeText(
                MealAnalysisJson.toJson(analysis),
                Charsets.UTF_8
            )
        }

        val benchRuns = 20

        for (runIdx in 0 until benchRuns) {
            val file = imageFiles[runIdx % imageFiles.size]
            val bitmap = BitmapFactory.decodeFile(file.absolutePath)
            val analysis = loaded.analyzer.analyze(bitmap)
            stageOneTimes.add(analysis.timingMs["stage1"] ?: 0.0)
            stageTwoTimes.add(analysis.timingMs["stage2"] ?: 0.0)
            totalTimes.add(analysis.timingMs["total"] ?: 0.0)
            val nativeMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)

            if (nativeMb > peakNativeMb) {
                peakNativeMb = nativeMb
            }
        }

        val sortedTotals = totalTimes.sorted()
        val p50 = sortedTotals[sortedTotals.size / 2]
        val p95 = sortedTotals[(sortedTotals.size * 95) / 100]
        val timingJson = String.format(
            Locale.US,
            """
            {
              "environment": "emulator (Medium_Phone, not representative of S21 FE)",
              "runs": %d,
              "model_load_ms": %.1f,
              "stage1_mean_ms": %.1f,
              "stage2_mean_ms": %.1f,
              "total_p50_ms": %.1f,
              "total_p95_ms": %.1f,
              "peak_native_heap_mb": %.1f
            }
            """.trimIndent(),
            benchRuns,
            loaded.loadMs,
            stageOneTimes.average(),
            stageTwoTimes.average(),
            p50,
            p95,
            peakNativeMb
        )
        File(outDir, "phone_timing.json").writeText(timingJson, Charsets.UTF_8)
    }
}
