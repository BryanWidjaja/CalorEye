package com.example.caloreye.ml.decode

object MaskContourExtractor {
    private const val DEFAULT_STRIDE = 4
    private const val DIRECTION_COUNT = 4
    private const val TURN_OFFSET = 3
    private const val MAX_STEPS = 2000
    private val STEP_X = intArrayOf(1, 0, -1, 0)
    private val STEP_Y = intArrayOf(0, 1, 0, -1)

    fun extractLargestPolygon(
            mask: ByteArray,
            width: Int,
            height: Int,
            stride: Int = DEFAULT_STRIDE
    ): List<List<Float>> {
        if (width <= 0 || height <= 0 || mask.isEmpty()) {
            return emptyList()
        }

        val startPoint = findStartPixel(mask, width, height, stride) ?: return emptyList()
        val points = mutableListOf<List<Float>>()
        var curX = startPoint.first
        var curY = startPoint.second
        var direction = 0

        for (step in 0 until MAX_STEPS) {
            points.add(listOf(curX.toFloat(), curY.toFloat()))
            var hasMoved = false

            for (turn in 0 until DIRECTION_COUNT) {
                val nextDir = (direction + TURN_OFFSET + turn) % DIRECTION_COUNT
                val nextX = curX + STEP_X[nextDir] * stride
                val nextY = curY + STEP_Y[nextDir] * stride

                if (isForeground(mask, width, height, nextX, nextY)) {
                    curX = nextX
                    curY = nextY
                    direction = nextDir
                    hasMoved = true
                    break
                }
            }

            if (!hasMoved || (curX == startPoint.first && curY == startPoint.second && step > 2)) {
                break
            }
        }

        return points
    }

    private fun findStartPixel(
            mask: ByteArray,
            width: Int,
            height: Int,
            stride: Int
    ): Pair<Int, Int>? {
        for (row in 0 until height step stride) {
            val rowOffset = row * width

            for (col in 0 until width step stride) {
                if (mask[rowOffset + col] != 0.toByte()) {
                    return Pair(col, row)
                }
            }
        }

        return null
    }

    private fun isForeground(
            mask: ByteArray,
            width: Int,
            height: Int,
            coordX: Int,
            coordY: Int
    ): Boolean {
        if (coordX < 0 || coordX >= width || coordY < 0 || coordY >= height) {
            return false
        }

        return mask[coordY * width + coordX] != 0.toByte()
    }
}
