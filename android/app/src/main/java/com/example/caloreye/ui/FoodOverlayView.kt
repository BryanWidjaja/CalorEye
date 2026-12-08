package com.example.caloreye.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import com.example.caloreye.model.DetectedFood
import com.example.caloreye.model.MealAnalysis

class FoodOverlayView @JvmOverloads constructor(
        context: Context,
        attrs: AttributeSet? = null,
        defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {
    companion object {
        private const val STROKE_WIDTH_PX = 5f
        private const val LABEL_TEXT_SIZE_PX = 32f
        private const val FILL_ALPHA = 32
        private const val MIN_POLYGON_POINTS = 3
        private const val BOX_COORDS_COUNT = 4
        private const val BOX_LEFT_IDX = 0
        private const val BOX_TOP_IDX = 1
        private const val BOX_RIGHT_IDX = 2
        private const val BOX_BOTTOM_IDX = 3
        private const val LABEL_PAD_HORIZONTAL = 18f
        private const val LABEL_PAD_LEFT = 9f
        private const val LABEL_HEIGHT = 44f
        private const val LABEL_OFFSET_Y = 48f
        private const val LABEL_BASELINE_Y = 32f
        private const val LABEL_CORNER_RADIUS = 8f
        private const val MIN_ZOOM_SCALE = 1f
        private const val MAX_ZOOM_SCALE = 4f
        private const val DOUBLE_TAP_ZOOM_SCALE = 2.5f
        private const val NOT_FOOD_CLASS_ID = "bukan_makanan"
        private val CHARCOAL_STROKE = Color.rgb(34, 34, 34)
        private val BADGE_BG_COLOR = Color.argb(220, 34, 34, 34)
    }

    private data class ViewportTransform(
            val offsetX: Float,
            val offsetY: Float,
            val scaleX: Float,
            val scaleY: Float
    )

    private var bitmap: Bitmap? = null
    private var analysis: MealAnalysis? = null
    private var zoomScale = MIN_ZOOM_SCALE
    private var panX = 0f
    private var panY = 0f
    private val imageRect = RectF()
    private val drawPath = Path()
    private val labelRect = RectF()

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val targetScale = (zoomScale * detector.scaleFactor).coerceIn(
                    MIN_ZOOM_SCALE,
                    MAX_ZOOM_SCALE
                )
                applyZoomAt(targetScale, detector.focusX, detector.focusY)
                invalidate()

                return true
            }
        }
    )

    private val gestureDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onDown(motionEvent: MotionEvent): Boolean {
                return true
            }

            override fun onScroll(
                    firstEvent: MotionEvent?,
                    currentEvent: MotionEvent,
                    distanceX: Float,
                    distanceY: Float
            ): Boolean {
                if (zoomScale <= MIN_ZOOM_SCALE) {
                    return false
                }

                panX -= distanceX
                panY -= distanceY
                clampPan()
                invalidate()

                return true
            }

            override fun onDoubleTap(motionEvent: MotionEvent): Boolean {
                if (zoomScale > MIN_ZOOM_SCALE) {
                    resetZoom()
                } else {
                    applyZoomAt(DOUBLE_TAP_ZOOM_SCALE, motionEvent.x, motionEvent.y)
                }

                invalidate()

                return true
            }
        }
    )

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = STROKE_WIDTH_PX
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val badgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = BADGE_BG_COLOR
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = LABEL_TEXT_SIZE_PX
        isFakeBoldText = true
    }

    fun setContent(imageBitmap: Bitmap?, mealAnalysis: MealAnalysis?) {
        if (imageBitmap !== bitmap) {
            resetZoom()
        }

        bitmap = imageBitmap
        analysis = mealAnalysis
        invalidate()
    }

    override fun onTouchEvent(motionEvent: MotionEvent): Boolean {
        if (bitmap == null) {
            return super.onTouchEvent(motionEvent)
        }

        scaleDetector.onTouchEvent(motionEvent)
        gestureDetector.onTouchEvent(motionEvent)

        if (motionEvent.pointerCount > 1 || zoomScale > MIN_ZOOM_SCALE || scaleDetector.isInProgress) {
            parent?.requestDisallowInterceptTouchEvent(true)
        }

        if (motionEvent.actionMasked == MotionEvent.ACTION_UP) {
            performClick()
        }

        return true
    }

    override fun performClick(): Boolean {
        return super.performClick()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val activeBitmap = bitmap ?: return

        if (width <= 0 || height <= 0) {
            return
        }

        val baseScale = computeBaseScale(activeBitmap)
        val drawnWidth = activeBitmap.width * baseScale * zoomScale
        val drawnHeight = activeBitmap.height * baseScale * zoomScale
        clampPanForSize(drawnWidth, drawnHeight)
        val offsetX = (width - drawnWidth) / 2f + panX
        val offsetY = (height - drawnHeight) / 2f + panY
        imageRect.set(offsetX, offsetY, offsetX + drawnWidth, offsetY + drawnHeight)
        canvas.drawBitmap(activeBitmap, null, imageRect, null)

        val activeAnalysis = analysis ?: return
        val transform = ViewportTransform(
            offsetX = offsetX,
            offsetY = offsetY,
            scaleX = drawnWidth / activeAnalysis.imageWidth.coerceAtLeast(1).toFloat(),
            scaleY = drawnHeight / activeAnalysis.imageHeight.coerceAtLeast(1).toFloat()
        )

        var displayIndex = 0

        for (item in activeAnalysis.items) {
            if (isNotFoodItem(item)) {
                continue
            }

            drawItemOverlay(canvas, item, displayIndex, transform)
            displayIndex += 1
        }
    }

    private fun computeBaseScale(activeBitmap: Bitmap): Float {
        return minOf(
            width.toFloat() / activeBitmap.width.toFloat(),
            height.toFloat() / activeBitmap.height.toFloat()
        )
    }

    private fun applyZoomAt(targetScale: Float, focusX: Float, focusY: Float) {
        val factor = targetScale / zoomScale
        zoomScale = targetScale
        panX += (1f - factor) * (focusX - width / 2f - panX)
        panY += (1f - factor) * (focusY - height / 2f - panY)
        clampPan()
    }

    private fun resetZoom() {
        zoomScale = MIN_ZOOM_SCALE
        panX = 0f
        panY = 0f
    }

    private fun clampPan() {
        val activeBitmap = bitmap ?: return

        if (width <= 0 || height <= 0) {
            return
        }

        val baseScale = computeBaseScale(activeBitmap)
        val drawnWidth = activeBitmap.width * baseScale * zoomScale
        val drawnHeight = activeBitmap.height * baseScale * zoomScale
        clampPanForSize(drawnWidth, drawnHeight)
    }

    private fun clampPanForSize(drawnWidth: Float, drawnHeight: Float) {
        val maxPanX = maxOf(0f, (drawnWidth - width) / 2f)
        val maxPanY = maxOf(0f, (drawnHeight - height) / 2f)
        panX = panX.coerceIn(-maxPanX, maxPanX)
        panY = panY.coerceIn(-maxPanY, maxPanY)
    }

    private fun isNotFoodItem(item: DetectedFood): Boolean {
        return item.isNotFood || item.classId == NOT_FOOD_CLASS_ID
    }

    private fun drawItemOverlay(
            canvas: Canvas,
            item: DetectedFood,
            index: Int,
            transform: ViewportTransform
    ) {
        strokePaint.color = CHARCOAL_STROKE
        fillPaint.color = Color.argb(
            FILL_ALPHA,
            Color.red(CHARCOAL_STROKE),
            Color.green(CHARCOAL_STROKE),
            Color.blue(CHARCOAL_STROKE)
        )

        if (item.maskPolygon.size >= MIN_POLYGON_POINTS) {
            drawMaskPolygon(canvas, item.maskPolygon, transform)
        } else if (item.box.size == BOX_COORDS_COUNT) {
            drawBoundingBox(canvas, item.box, transform)
        }

        if (item.box.size == BOX_COORDS_COUNT) {
            drawLabelBadge(canvas, item, index, transform)
        }
    }

    private fun drawMaskPolygon(
            canvas: Canvas,
            polygon: List<List<Float>>,
            transform: ViewportTransform
    ) {
        drawPath.reset()
        val first = polygon[0]
        drawPath.moveTo(
            transform.offsetX + first[0] * transform.scaleX,
            transform.offsetY + first[1] * transform.scaleY
        )

        for (pointIndex in 1 until polygon.size) {
            val point = polygon[pointIndex]
            drawPath.lineTo(
                transform.offsetX + point[0] * transform.scaleX,
                transform.offsetY + point[1] * transform.scaleY
            )
        }

        drawPath.close()
        canvas.drawPath(drawPath, fillPaint)
        canvas.drawPath(drawPath, strokePaint)
    }

    private fun drawBoundingBox(
            canvas: Canvas,
            box: List<Float>,
            transform: ViewportTransform
    ) {
        val left = transform.offsetX + box[BOX_LEFT_IDX] * transform.scaleX
        val top = transform.offsetY + box[BOX_TOP_IDX] * transform.scaleY
        val right = transform.offsetX + box[BOX_RIGHT_IDX] * transform.scaleX
        val bottom = transform.offsetY + box[BOX_BOTTOM_IDX] * transform.scaleY
        canvas.drawRect(left, top, right, bottom, fillPaint)
        canvas.drawRect(left, top, right, bottom, strokePaint)
    }

    private fun drawLabelBadge(
            canvas: Canvas,
            item: DetectedFood,
            index: Int,
            transform: ViewportTransform
    ) {
        val tag = "#${index + 1} ${item.label}"
        val textWidth = textPaint.measureText(tag)
        val maxLeft = (imageRect.right - textWidth - LABEL_PAD_HORIZONTAL).coerceAtLeast(transform.offsetX)
        val maxTop = (imageRect.bottom - LABEL_OFFSET_Y).coerceAtLeast(transform.offsetY)
        val left = (transform.offsetX + item.box[BOX_LEFT_IDX] * transform.scaleX).coerceIn(transform.offsetX, maxLeft)
        val top = (transform.offsetY + item.box[BOX_TOP_IDX] * transform.scaleY).coerceIn(transform.offsetY, maxTop)
        labelRect.set(left, top, left + textWidth + LABEL_PAD_HORIZONTAL, top + LABEL_HEIGHT)
        canvas.drawRoundRect(labelRect, LABEL_CORNER_RADIUS, LABEL_CORNER_RADIUS, badgePaint)
        canvas.drawText(tag, left + LABEL_PAD_LEFT, top + LABEL_BASELINE_Y, textPaint)
    }
}
