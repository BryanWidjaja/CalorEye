package com.example.caloreye

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.constraintlayout.widget.ConstraintLayout
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import androidx.transition.TransitionManager
import com.example.caloreye.data.AppPreferences
import com.example.caloreye.data.ImageLoader
import com.example.caloreye.ml.BundleLoader
import com.example.caloreye.ml.LoadedBundle
import com.example.caloreye.model.MealAnalysis
import com.example.caloreye.network.ApiException
import com.example.caloreye.network.ServerMealAnalyzer
import com.example.caloreye.ui.FoodItemAdapter
import com.example.caloreye.ui.FoodOverlayView
import com.example.caloreye.utils.applySystemBarsPadding
import com.google.android.material.button.MaterialButton
import java.io.File
import java.net.SocketTimeoutException
import java.util.Locale
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {
    companion object {
        private const val SHEET_MARGIN_TOP_COLLAPSED_DP = 16
        private const val SHEET_SWIPE_THRESHOLD_PX = 48f
        private const val NOT_FOOD_CLASS_ID = "bukan_makanan"
    }

    private lateinit var prefs: AppPreferences
    private lateinit var serverAnalyzer: ServerMealAnalyzer
    private val inferenceDispatcher = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private var loadedBundle: LoadedBundle? = null
    private lateinit var startContainer: View
    private lateinit var startSpinner: ProgressBar
    private lateinit var startStatusText: TextView
    private lateinit var resultContainer: ConstraintLayout
    private lateinit var photoFrame: View
    private lateinit var actionRow: View
    private lateinit var nutritionSheet: View
    private lateinit var overlayView: FoodOverlayView
    private lateinit var loadingSpinner: ProgressBar
    private lateinit var statusMessage: TextView
    private lateinit var itemsRecyclerView: RecyclerView

    private val itemAdapter = FoodItemAdapter()

    private var pendingPhotoUri: Uri? = null
    private var isSheetExpanded = false
    private var touchStartY = 0f

    private val choosePhotoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { selectedUri ->
        if (selectedUri != null) {
            analyzePhotoUri(selectedUri)
        }
    }

    private val takePhotoLauncher = registerForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { isCaptured ->
        val uri = pendingPhotoUri

        if (isCaptured && uri != null) {
            analyzePhotoUri(uri)
        }
    }

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            launchCamera()
        } else {
            showIdleError(getString(R.string.camera_permission_denied))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        findViewById<View>(R.id.main).applySystemBarsPadding()

        prefs = AppPreferences(applicationContext)
        serverAnalyzer = ServerMealAnalyzer { prefs.getServerUrl() }
        bindViews()

        if (prefs.isOnDeviceMode()) {
            preloadModels()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        inferenceDispatcher.close()
    }

    private fun bindViews() {
        startContainer = findViewById(R.id.startContainer)
        startSpinner = findViewById(R.id.startSpinner)
        startStatusText = findViewById(R.id.startStatusText)
        resultContainer = findViewById(R.id.resultContainer)
        photoFrame = findViewById(R.id.photoFrame)
        actionRow = findViewById(R.id.actionRow)
        nutritionSheet = findViewById(R.id.nutritionSheet)
        overlayView = findViewById(R.id.overlayView)
        loadingSpinner = findViewById(R.id.loadingSpinner)
        statusMessage = findViewById(R.id.statusMessage)
        itemsRecyclerView = findViewById(R.id.itemsRecyclerView)

        itemsRecyclerView.layoutManager = LinearLayoutManager(this)
        itemsRecyclerView.adapter = itemAdapter
        attachSheetDragGesture()

        findViewById<MaterialButton>(R.id.btnStartTakePhoto).setOnClickListener {
            onTakePhotoClicked()
        }
        findViewById<MaterialButton>(R.id.btnStartChoosePhoto).setOnClickListener {
            choosePhotoLauncher.launch("image/*")
        }
        findViewById<MaterialButton>(R.id.btnTakePhoto).setOnClickListener {
            onTakePhotoClicked()
        }
        findViewById<MaterialButton>(R.id.btnChoosePhoto).setOnClickListener {
            choosePhotoLauncher.launch("image/*")
        }
    }

    private fun attachSheetDragGesture() {
        nutritionSheet.setOnTouchListener { targetView, motionEvent ->
            handleSheetSwipe(motionEvent)

            if (motionEvent.actionMasked == MotionEvent.ACTION_UP) {
                targetView.performClick()
            }

            true
        }
        itemsRecyclerView.addOnItemTouchListener(object : RecyclerView.SimpleOnItemTouchListener() {
            override fun onInterceptTouchEvent(
                    recyclerView: RecyclerView,
                    motionEvent: MotionEvent
            ): Boolean {
                handleSheetSwipe(motionEvent)

                return false
            }
        })
    }

    private fun handleSheetSwipe(motionEvent: MotionEvent) {
        if (motionEvent.actionMasked == MotionEvent.ACTION_DOWN) {
            touchStartY = motionEvent.rawY

            return
        }

        if (motionEvent.actionMasked != MotionEvent.ACTION_MOVE) {
            return
        }

        val deltaY = motionEvent.rawY - touchStartY

        if (!isSheetExpanded && deltaY < -SHEET_SWIPE_THRESHOLD_PX) {
            setSheetExpanded(true)
            touchStartY = motionEvent.rawY
        } else if (
            isSheetExpanded &&
            deltaY > SHEET_SWIPE_THRESHOLD_PX &&
            !itemsRecyclerView.canScrollVertically(-1)
        ) {
            setSheetExpanded(false)
            touchStartY = motionEvent.rawY
        }
    }

    private fun setSheetExpanded(expanded: Boolean) {
        if (isSheetExpanded == expanded) {
            return
        }

        isSheetExpanded = expanded
        TransitionManager.beginDelayedTransition(resultContainer)

        val params = nutritionSheet.layoutParams as ConstraintLayout.LayoutParams

        if (isSheetExpanded) {
            photoFrame.visibility = View.GONE
            actionRow.visibility = View.GONE
            params.topToBottom = ConstraintLayout.LayoutParams.UNSET
            params.topToTop = ConstraintLayout.LayoutParams.PARENT_ID
            params.topMargin = 0
        } else {
            photoFrame.visibility = View.VISIBLE
            actionRow.visibility = View.VISIBLE
            params.topToTop = ConstraintLayout.LayoutParams.UNSET
            params.topToBottom = R.id.actionRow
            params.topMargin = Math.round(
                SHEET_MARGIN_TOP_COLLAPSED_DP * resources.displayMetrics.density
            )
        }

        nutritionSheet.layoutParams = params
    }

    private fun preloadModels() {
        startSpinner.visibility = View.VISIBLE
        startStatusText.visibility = View.VISIBLE
        startStatusText.text = getString(R.string.loading_models)

        lifecycleScope.launch {
            try {
                loadOnDeviceBundle()
                startStatusText.visibility = View.GONE
            } catch (error: Exception) {
                startStatusText.text = "Model load failed: ${error.message}"
            } finally {
                startSpinner.visibility = View.GONE
            }
        }
    }

    private fun showIdleError(message: String) {
        if (resultContainer.visibility == View.VISIBLE) {
            statusMessage.visibility = View.VISIBLE
            statusMessage.text = message
        } else {
            startStatusText.visibility = View.VISIBLE
            startStatusText.text = message
        }
    }

    private fun onTakePhotoClicked() {
        val permission = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)

        if (permission == PackageManager.PERMISSION_GRANTED) {
            launchCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun launchCamera() {
        val photoFile = File.createTempFile("plate_", ".jpg", cacheDir)
        val authority = "${applicationContext.packageName}.fileprovider"
        val uri = FileProvider.getUriForFile(this, authority, photoFile)
        pendingPhotoUri = uri
        takePhotoLauncher.launch(uri)
    }

    private fun analyzePhotoUri(uri: Uri) {
        setSheetExpanded(false)

        startContainer.visibility = View.GONE
        resultContainer.visibility = View.VISIBLE
        loadingSpinner.visibility = View.VISIBLE
        statusMessage.visibility = View.VISIBLE
        statusMessage.text = getString(R.string.analyzing_plate)
        itemAdapter.submitList(emptyList())

        lifecycleScope.launch {
            try {
                val bitmap = withContext(Dispatchers.IO) {
                    ImageLoader.loadBitmap(contentResolver, uri)
                }
                overlayView.setContent(bitmap, null)
                val analysis = runAnalysis(bitmap)
                showResult(bitmap, analysis)
            } catch (error: SocketTimeoutException) {
                statusMessage.text = "Request timed out after 30s."
            } catch (error: ApiException) {
                statusMessage.text = error.message ?: "Server error (${error.statusCode})"
            } catch (error: Exception) {
                statusMessage.text = "Inference failed: ${error.message}"
            } finally {
                loadingSpinner.visibility = View.GONE
            }
        }
    }

    private fun showResult(bitmap: Bitmap, analysis: MealAnalysis) {
        overlayView.setContent(bitmap, analysis)

        if (analysis.items.isEmpty()) {
            statusMessage.visibility = View.VISIBLE
            statusMessage.text = getString(R.string.no_food_found)
            itemAdapter.submitList(emptyList())

            return
        }

        val hasFoodItems = analysis.items.any { item ->
            !item.isNotFood && item.classId != NOT_FOOD_CLASS_ID
        }

        if (!hasFoodItems) {
            statusMessage.visibility = View.VISIBLE
            statusMessage.text = getString(R.string.not_food_message)
            itemAdapter.submitList(emptyList())

            return
        }

        statusMessage.visibility = View.GONE
        itemAdapter.submitList(buildNutritionRows(analysis))
    }

    private fun buildNutritionRows(analysis: MealAnalysis): List<Pair<String, String>> {
        val total = analysis.total

        return listOf(
            "Calories" to String.format(Locale.US, "%.0f kcal", total.kcal),
            "Protein" to String.format(Locale.US, "%.1f g", total.proteinG),
            "Carbs" to String.format(Locale.US, "%.1f g", total.carbsG),
            "Fat" to String.format(Locale.US, "%.1f g", total.fatG)
        )
    }

    private suspend fun runAnalysis(bitmap: Bitmap): MealAnalysis {
        if (prefs.isOnDeviceMode()) {
            val bundle = loadOnDeviceBundle()

            return withContext(inferenceDispatcher) {
                bundle.analyzer.analyze(bitmap)
            }
        }

        return withContext(Dispatchers.IO) {
            serverAnalyzer.analyze(bitmap)
        }
    }

    private suspend fun loadOnDeviceBundle(): LoadedBundle {
        val existing = loadedBundle

        if (existing != null) {
            return existing
        }

        return withContext(inferenceDispatcher) {
            val secondCheck = loadedBundle

            if (secondCheck != null) {
                return@withContext secondCheck
            }

            val loaded = BundleLoader.load(applicationContext)
            loadedBundle = loaded
            loaded
        }
    }
}
