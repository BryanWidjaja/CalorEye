package com.example.caloreye.ml.preprocess

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.roundToInt

class ImagePreprocessor {
    companion object {
        private const val INPUT_SIZE = 640
        private const val LETTERBOX_FILL = 114
        private const val ROUNDING_BIAS = 0.1
        private const val PIXEL_SCALE = 255.0f
        private const val STAGE_TWO_SIZE = 224
        private const val STAGE_TWO_PADDING = 128
        private const val STAGE_TWO_MEAN = 0.5f
        private const val STAGE_TWO_STD = 0.5f
        private const val CROP_MARGIN_FRACTION = 0.2f
        private const val COEF_SCALE = 2048
        private const val ROUND_BIAS = 1 shl 21
        private const val SHIFT_BITS = 22
        private const val RED_SHIFT = 16
        private const val GREEN_SHIFT = 8
        private const val BLUE_SHIFT = 0
        private const val BYTE_MASK = 0xFF
        private const val CHANNEL_COUNT = 3
        private const val BOX_LEFT_INDEX = 0
        private const val BOX_TOP_INDEX = 1
        private const val BOX_RIGHT_INDEX = 2
        private const val BOX_BOTTOM_INDEX = 3
    }

    private data class AxisSamples(
            val startIndices: IntArray,
            val endIndices: IntArray,
            val startWeights: IntArray,
            val endWeights: IntArray
    )

    private data class BilinearQuad(
            val topLeft: Int,
            val topRight: Int,
            val bottomLeft: Int,
            val bottomRight: Int
    )

    private data class BilinearWeights(
            val weightX0: Int,
            val weightX1: Int,
            val weightY0: Int,
            val weightY1: Int
    )

    fun calculateLetterbox(originalWidthPx: Int, originalHeightPx: Int): LetterboxParams {
        val scale = min(
            INPUT_SIZE.toDouble() / originalWidthPx.toDouble(),
            INPUT_SIZE.toDouble() / originalHeightPx.toDouble()
        )
        val resizedWidthPx = (originalWidthPx * scale).roundToInt()
        val resizedHeightPx = (originalHeightPx * scale).roundToInt()
        val horizontalPadding = (INPUT_SIZE - resizedWidthPx) / 2.0
        val verticalPadding = (INPUT_SIZE - resizedHeightPx) / 2.0

        return LetterboxParams(
            originalWidthPx = originalWidthPx,
            originalHeightPx = originalHeightPx,
            inputWidthPx = INPUT_SIZE,
            inputHeightPx = INPUT_SIZE,
            resizedWidthPx = resizedWidthPx,
            resizedHeightPx = resizedHeightPx,
            padLeftPx = (horizontalPadding - ROUNDING_BIAS).roundToInt(),
            padTopPx = (verticalPadding - ROUNDING_BIAS).roundToInt(),
            scale = scale.toFloat()
        )
    }

    fun prepareStageOneInput(
            rgbPixels: IntArray,
            width: Int,
            height: Int
    ): Pair<FloatArray, LetterboxParams> {
        val params = calculateLetterbox(width, height)
        val resized = resizeBilinearRgb(
            rgbPixels,
            width,
            height,
            params.resizedWidthPx,
            params.resizedHeightPx
        )
        val planeSize = INPUT_SIZE * INPUT_SIZE
        val nchw = FloatArray(CHANNEL_COUNT * planeSize)
        nchw.fill(LETTERBOX_FILL.toFloat() / PIXEL_SCALE)
        copyLetterboxPixels(resized, params, planeSize, nchw)

        return Pair(nchw, params)
    }

    private fun copyLetterboxPixels(
            resized: IntArray,
            params: LetterboxParams,
            planeSize: Int,
            nchw: FloatArray
    ) {
        for (row in 0 until params.resizedHeightPx) {
            val destRow = params.padTopPx + row
            val sourceOffset = row * params.resizedWidthPx
            val destRowOffset = destRow * INPUT_SIZE + params.padLeftPx

            for (col in 0 until params.resizedWidthPx) {
                val pixel = resized[sourceOffset + col]
                val destIdx = destRowOffset + col
                nchw[destIdx] = ((pixel shr RED_SHIFT) and BYTE_MASK) / PIXEL_SCALE
                nchw[planeSize + destIdx] = ((pixel shr GREEN_SHIFT) and BYTE_MASK) / PIXEL_SCALE
                nchw[2 * planeSize + destIdx] = (pixel and BYTE_MASK) / PIXEL_SCALE
            }
        }
    }

    fun cropBoxWithMargin(
            boxXyxy: FloatArray,
            imageWidth: Int,
            imageHeight: Int
    ): IntArray {
        val horizontalMargin = (boxXyxy[BOX_RIGHT_INDEX] - boxXyxy[BOX_LEFT_INDEX]) * CROP_MARGIN_FRACTION
        val verticalMargin = (boxXyxy[BOX_BOTTOM_INDEX] - boxXyxy[BOX_TOP_INDEX]) * CROP_MARGIN_FRACTION

        return intArrayOf(
            floor(boxXyxy[BOX_LEFT_INDEX] - horizontalMargin).toInt().coerceAtLeast(0),
            floor(boxXyxy[BOX_TOP_INDEX] - verticalMargin).toInt().coerceAtLeast(0),
            ceil(boxXyxy[BOX_RIGHT_INDEX] + horizontalMargin).toInt().coerceAtMost(imageWidth),
            ceil(boxXyxy[BOX_BOTTOM_INDEX] + verticalMargin).toInt().coerceAtMost(imageHeight)
        )
    }

    fun prepareStageTwoInput(
            rgbPixels: IntArray,
            width: Int,
            height: Int,
            cropBox: IntArray
    ): FloatArray {
        val cropLeft = cropBox[BOX_LEFT_INDEX]
        val cropTop = cropBox[BOX_TOP_INDEX]
        val cropRight = cropBox[BOX_RIGHT_INDEX].coerceAtLeast(cropLeft + 1).coerceAtMost(width)
        val cropBottom = cropBox[BOX_BOTTOM_INDEX].coerceAtLeast(cropTop + 1).coerceAtMost(height)
        val cropWidth = cropRight - cropLeft
        val cropHeight = cropBottom - cropTop
        val squareSize = maxOf(cropWidth, cropHeight)
        val padColor = (STAGE_TWO_PADDING shl RED_SHIFT) or
            (STAGE_TWO_PADDING shl GREEN_SHIFT) or
            STAGE_TWO_PADDING
        val squarePixels = IntArray(squareSize * squareSize) { padColor }
        val topPadding = (squareSize - cropHeight) / 2
        val leftPadding = (squareSize - cropWidth) / 2

        for (row in 0 until cropHeight) {
            val sourceOffset = (cropTop + row) * width + cropLeft
            val destOffset = (topPadding + row) * squareSize + leftPadding
            System.arraycopy(rgbPixels, sourceOffset, squarePixels, destOffset, cropWidth)
        }

        val resized = resizeBilinearRgb(
            squarePixels,
            squareSize,
            squareSize,
            STAGE_TWO_SIZE,
            STAGE_TWO_SIZE
        )

        return normalizeStageTwoPixels(resized)
    }

    private fun normalizeStageTwoPixels(resized: IntArray): FloatArray {
        val planeSize = STAGE_TWO_SIZE * STAGE_TWO_SIZE
        val nchw = FloatArray(CHANNEL_COUNT * planeSize)

        for (index in 0 until planeSize) {
            val pixel = resized[index]
            nchw[index] = normalizeChannel(pixel, RED_SHIFT)
            nchw[planeSize + index] = normalizeChannel(pixel, GREEN_SHIFT)
            nchw[2 * planeSize + index] = normalizeChannel(pixel, BLUE_SHIFT)
        }

        return nchw
    }

    private fun normalizeChannel(pixel: Int, shift: Int): Float {
        val unitValue = ((pixel ushr shift) and BYTE_MASK) / PIXEL_SCALE

        return (unitValue - STAGE_TWO_MEAN) / STAGE_TWO_STD
    }

    private fun resizeBilinearRgb(
            sourcePixels: IntArray,
            sourceWidth: Int,
            sourceHeight: Int,
            destWidth: Int,
            destHeight: Int
    ): IntArray {
        if (sourceWidth == destWidth && sourceHeight == destHeight) {
            return sourcePixels.copyOf()
        }

        val axisX = buildAxisSamples(sourceWidth, destWidth)
        val axisY = buildAxisSamples(sourceHeight, destHeight)
        val output = IntArray(destWidth * destHeight)

        for (destY in 0 until destHeight) {
            val row0 = axisY.startIndices[destY] * sourceWidth
            val row1 = axisY.endIndices[destY] * sourceWidth
            val destRow = destY * destWidth

            for (destX in 0 until destWidth) {
                val quad = BilinearQuad(
                    topLeft = sourcePixels[row0 + axisX.startIndices[destX]],
                    topRight = sourcePixels[row0 + axisX.endIndices[destX]],
                    bottomLeft = sourcePixels[row1 + axisX.startIndices[destX]],
                    bottomRight = sourcePixels[row1 + axisX.endIndices[destX]]
                )
                val weights = BilinearWeights(
                    weightX0 = axisX.startWeights[destX],
                    weightX1 = axisX.endWeights[destX],
                    weightY0 = axisY.startWeights[destY],
                    weightY1 = axisY.endWeights[destY]
                )
                output[destRow + destX] = interpolateRgbPixel(quad, weights)
            }
        }

        return output
    }

    private fun buildAxisSamples(sourceSize: Int, destSize: Int): AxisSamples {
        val scale = sourceSize.toDouble() / destSize.toDouble()
        val startIndices = IntArray(destSize)
        val endIndices = IntArray(destSize)
        val startWeights = IntArray(destSize)
        val endWeights = IntArray(destSize)

        for (destCoord in 0 until destSize) {
            val (sourceIndex, weight0) = computeAxisWeight(destCoord, scale, sourceSize)
            startIndices[destCoord] = sourceIndex
            endIndices[destCoord] = min(sourceIndex + 1, sourceSize - 1)
            startWeights[destCoord] = weight0
            endWeights[destCoord] = COEF_SCALE - weight0
        }

        return AxisSamples(startIndices, endIndices, startWeights, endWeights)
    }

    private fun computeAxisWeight(destCoord: Int, scale: Double, sourceSize: Int): Pair<Int, Int> {
        var frac = (destCoord + 0.5) * scale - 0.5
        var index = floor(frac).toInt()
        frac -= index

        if (index < 0) {
            frac = 0.0
            index = 0
        }

        if (index >= sourceSize - 1) {
            frac = 0.0
            index = sourceSize - 1
        }

        return Pair(index, ((1.0 - frac) * COEF_SCALE).roundToInt())
    }

    private fun interpolateRgbPixel(quad: BilinearQuad, weights: BilinearWeights): Int {
        val red = interpolateChannel(quad, weights, RED_SHIFT)
        val green = interpolateChannel(quad, weights, GREEN_SHIFT)
        val blue = interpolateChannel(quad, weights, BLUE_SHIFT)

        return (red shl RED_SHIFT) or (green shl GREEN_SHIFT) or blue
    }

    private fun interpolateChannel(
            quad: BilinearQuad,
            weights: BilinearWeights,
            shift: Int
    ): Int {
        val topRow = ((quad.topLeft ushr shift) and BYTE_MASK) * weights.weightX0 +
            ((quad.topRight ushr shift) and BYTE_MASK) * weights.weightX1
        val bottomRow = ((quad.bottomLeft ushr shift) and BYTE_MASK) * weights.weightX0 +
            ((quad.bottomRight ushr shift) and BYTE_MASK) * weights.weightX1
        val value = (topRow * weights.weightY0 + bottomRow * weights.weightY1 + ROUND_BIAS) shr SHIFT_BITS

        return value.coerceIn(0, BYTE_MASK)
    }
}
