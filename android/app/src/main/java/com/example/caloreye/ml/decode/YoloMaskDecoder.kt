package com.example.caloreye.ml.decode

import com.example.caloreye.ml.preprocess.LetterboxParams
import com.example.caloreye.ml.runner.StageOneRawOutput
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

class YoloMaskDecoder {
    companion object {
        private const val BOX_CHANNELS = 4
        private const val MASK_CHANNELS = 32
        private const val CENTER_X_CHANNEL = 0
        private const val CENTER_Y_CHANNEL = 1
        private const val WIDTH_CHANNEL = 2
        private const val HEIGHT_CHANNEL = 3
        private const val LEFT_INDEX = 0
        private const val TOP_INDEX = 1
        private const val RIGHT_INDEX = 2
        private const val BOTTOM_INDEX = 3
        private const val ANCHOR_DIM_INDEX = 2
        private const val PROTO_HEIGHT_INDEX = 2
        private const val PROTO_WIDTH_INDEX = 3
    }

    private data class CandidateAnchor(
            val boxXyxy: FloatArray,
            val score: Float,
            val classId: Int,
            val anchorIndex: Int
    )

    private data class PrototypeMap(
            val logits: FloatArray,
            val height: Int,
            val width: Int
    )

    fun decode(
            raw: StageOneRawOutput,
            params: LetterboxParams,
            config: DecodeConfig
    ): List<DecodedDetection> {
        val anchorCount = raw.detShape[ANCHOR_DIM_INDEX]
        val protoHeight = raw.protoShape[PROTO_HEIGHT_INDEX]
        val protoWidth = raw.protoShape[PROTO_WIDTH_INDEX]
        val candidates = selectCandidates(raw.detections, anchorCount, config)

        if (candidates.isEmpty()) {
            return emptyList()
        }

        val nmsKept = selectNms(candidates, config.nmsIouThreshold, config.maxDetections)
        val coeffStart = BOX_CHANNELS + config.classCount
        val detections = mutableListOf<DecodedDetection>()

        for (candidate in nmsKept) {
            val coeffs = extractMaskCoefficients(
                raw.detections,
                coeffStart,
                anchorCount,
                candidate.anchorIndex
            )
            val protoMap = PrototypeMap(
                logits = projectMaskLogits(coeffs, raw.prototypes, protoHeight * protoWidth),
                height = protoHeight,
                width = protoWidth
            )
            val mask = decodeMask(protoMap, candidate.boxXyxy, params)

            if (!hasForeground(mask)) {
                continue
            }

            detections.add(
                DecodedDetection(
                    boxXyxy = restoreOriginalBox(candidate.boxXyxy, params),
                    score = candidate.score,
                    classId = candidate.classId,
                    anchorIndex = candidate.anchorIndex,
                    mask = mask,
                    maskWidth = params.originalWidthPx,
                    maskHeight = params.originalHeightPx
                )
            )
        }

        return removeDuplicateDetections(detections, config)
    }

    private fun extractMaskCoefficients(
            detections: FloatArray,
            coeffStart: Int,
            anchorCount: Int,
            anchorIndex: Int
    ): FloatArray {
        val coeffs = FloatArray(MASK_CHANNELS)

        for (channel in 0 until MASK_CHANNELS) {
            coeffs[channel] = detections[(coeffStart + channel) * anchorCount + anchorIndex]
        }

        return coeffs
    }

    private fun projectMaskLogits(
            coeffs: FloatArray,
            prototypes: FloatArray,
            protoPlane: Int
    ): FloatArray {
        val lowResLogits = FloatArray(protoPlane)

        for (channel in 0 until MASK_CHANNELS) {
            val weight = coeffs[channel]
            val offset = channel * protoPlane

            for (index in 0 until protoPlane) {
                lowResLogits[index] += weight * prototypes[offset + index]
            }
        }

        return lowResLogits
    }

    private fun hasForeground(mask: ByteArray): Boolean {
        for (pixel in mask) {
            if (pixel != 0.toByte()) {
                return true
            }
        }

        return false
    }

    private fun selectCandidates(
            detections: FloatArray,
            anchorCount: Int,
            config: DecodeConfig
    ): List<CandidateAnchor> {
        val candidates = mutableListOf<CandidateAnchor>()

        for (anchorIdx in 0 until anchorCount) {
            var bestScore = -1f
            var bestClass = 0

            for (classIdx in 0 until config.classCount) {
                val score = detections[(BOX_CHANNELS + classIdx) * anchorCount + anchorIdx]

                if (score > bestScore) {
                    bestScore = score
                    bestClass = classIdx
                }
            }

            if (bestScore <= config.scoreThreshold) {
                continue
            }

            val centerX = detections[CENTER_X_CHANNEL * anchorCount + anchorIdx]
            val centerY = detections[CENTER_Y_CHANNEL * anchorCount + anchorIdx]
            val halfWidth = detections[WIDTH_CHANNEL * anchorCount + anchorIdx] / 2f
            val halfHeight = detections[HEIGHT_CHANNEL * anchorCount + anchorIdx] / 2f
            val box = floatArrayOf(
                centerX - halfWidth,
                centerY - halfHeight,
                centerX + halfWidth,
                centerY + halfHeight
            )
            candidates.add(CandidateAnchor(box, bestScore, bestClass, anchorIdx))
        }

        return candidates
    }

    private fun selectNms(
            candidates: List<CandidateAnchor>,
            iouThreshold: Float,
            maxDetections: Int
    ): List<CandidateAnchor> {
        val sorted = candidates.sortedWith(
            compareByDescending<CandidateAnchor> { item -> item.score }
                .thenBy { item -> item.anchorIndex }
        )
        val kept = mutableListOf<CandidateAnchor>()

        for (candidate in sorted) {
            var isOverlapped = false

            for (existing in kept) {
                if (calculateBoxIou(candidate.boxXyxy, existing.boxXyxy) > iouThreshold) {
                    isOverlapped = true
                    break
                }
            }

            if (!isOverlapped) {
                kept.add(candidate)
            }

            if (kept.size >= maxDetections) {
                break
            }
        }

        return kept
    }

    private fun calculateBoxIou(first: FloatArray, second: FloatArray): Float {
        val left = max(first[LEFT_INDEX], second[LEFT_INDEX])
        val top = max(first[TOP_INDEX], second[TOP_INDEX])
        val right = min(first[RIGHT_INDEX], second[RIGHT_INDEX])
        val bottom = min(first[BOTTOM_INDEX], second[BOTTOM_INDEX])
        val overlap = max(right - left, 0f) * max(bottom - top, 0f)
        val firstArea = max(first[RIGHT_INDEX] - first[LEFT_INDEX], 0f) *
            max(first[BOTTOM_INDEX] - first[TOP_INDEX], 0f)
        val secondArea = max(second[RIGHT_INDEX] - second[LEFT_INDEX], 0f) *
            max(second[BOTTOM_INDEX] - second[TOP_INDEX], 0f)
        val union = firstArea + secondArea - overlap

        if (union <= 0f) {
            return 0f
        }

        return overlap / union
    }

    private fun restoreOriginalBox(boxXyxy: FloatArray, params: LetterboxParams): FloatArray {
        val maxWidth = params.originalWidthPx.toFloat()
        val maxHeight = params.originalHeightPx.toFloat()

        return floatArrayOf(
            ((boxXyxy[LEFT_INDEX] - params.padLeftPx) / params.scale).coerceIn(0f, maxWidth),
            ((boxXyxy[TOP_INDEX] - params.padTopPx) / params.scale).coerceIn(0f, maxHeight),
            ((boxXyxy[RIGHT_INDEX] - params.padLeftPx) / params.scale).coerceIn(0f, maxWidth),
            ((boxXyxy[BOTTOM_INDEX] - params.padTopPx) / params.scale).coerceIn(0f, maxHeight)
        )
    }

    private fun decodeMask(
            protoMap: PrototypeMap,
            boxXyxy: FloatArray,
            params: LetterboxParams
    ): ByteArray {
        val inputW = params.inputWidthPx
        val inputH = params.inputHeightPx
        val scaleX = protoMap.width.toFloat() / inputW.toFloat()
        val scaleY = protoMap.height.toFloat() / inputH.toFloat()
        val minY = max(params.padTopPx, floor(boxXyxy[TOP_INDEX]).toInt()).coerceAtMost(inputH)
        val maxY = min(params.padTopPx + params.resizedHeightPx, floor(boxXyxy[BOTTOM_INDEX]).toInt() + 1)
            .coerceAtMost(inputH)
        val minX = max(params.padLeftPx, floor(boxXyxy[LEFT_INDEX]).toInt()).coerceAtMost(inputW)
        val maxX = min(params.padLeftPx + params.resizedWidthPx, floor(boxXyxy[RIGHT_INDEX]).toInt() + 1)
            .coerceAtMost(inputW)
        val cropped = ByteArray(inputW * inputH)

        for (destY in minY until maxY) {
            if (destY.toFloat() < boxXyxy[TOP_INDEX] || destY.toFloat() >= boxXyxy[BOTTOM_INDEX]) {
                continue
            }

            val sourceY = ((destY + 0.5f) * scaleY - 0.5f).coerceIn(0f, (protoMap.height - 1).toFloat())
            val topIdx = floor(sourceY).toInt()
            val bottomIdx = min(topIdx + 1, protoMap.height - 1)
            val fracY = sourceY - topIdx
            val row0 = topIdx * protoMap.width
            val row1 = bottomIdx * protoMap.width

            for (destX in minX until maxX) {
                if (destX.toFloat() < boxXyxy[LEFT_INDEX] || destX.toFloat() >= boxXyxy[RIGHT_INDEX]) {
                    continue
                }

                val logit = samplePrototypeLogit(protoMap, row0, row1, destX, scaleX, fracY)

                if (logit > 0f) {
                    cropped[destY * inputW + destX] = 1
                }
            }
        }

        return restoreOriginalMask(cropped, params)
    }

    private fun samplePrototypeLogit(
            protoMap: PrototypeMap,
            row0: Int,
            row1: Int,
            destX: Int,
            scaleX: Float,
            fracY: Float
    ): Float {
        val sourceX = ((destX + 0.5f) * scaleX - 0.5f).coerceIn(0f, (protoMap.width - 1).toFloat())
        val leftIdx = floor(sourceX).toInt()
        val rightIdx = min(leftIdx + 1, protoMap.width - 1)
        val fracX = sourceX - leftIdx
        val topVal = protoMap.logits[row0 + leftIdx] +
            (protoMap.logits[row0 + rightIdx] - protoMap.logits[row0 + leftIdx]) * fracX
        val bottomVal = protoMap.logits[row1 + leftIdx] +
            (protoMap.logits[row1 + rightIdx] - protoMap.logits[row1 + leftIdx]) * fracX

        return topVal + (bottomVal - topVal) * fracY
    }

    private fun restoreOriginalMask(cropped: ByteArray, params: LetterboxParams): ByteArray {
        val origWidth = params.originalWidthPx
        val origHeight = params.originalHeightPx
        val result = ByteArray(origWidth * origHeight)
        val scaleX = params.resizedWidthPx.toDouble() / origWidth.toDouble()
        val scaleY = params.resizedHeightPx.toDouble() / origHeight.toDouble()

        for (origY in 0 until origHeight) {
            val sourceY = floor((origY + 0.5) * scaleY).toInt().coerceIn(0, params.resizedHeightPx - 1)
            val sourceRow = (params.padTopPx + sourceY) * params.inputWidthPx + params.padLeftPx
            val destRow = origY * origWidth

            for (origX in 0 until origWidth) {
                val sourceX = floor((origX + 0.5) * scaleX).toInt().coerceIn(0, params.resizedWidthPx - 1)
                result[destRow + origX] = cropped[sourceRow + sourceX]
            }
        }

        return result
    }

    private fun removeDuplicateDetections(
            detections: List<DecodedDetection>,
            config: DecodeConfig
    ): List<DecodedDetection> {
        val kept = mutableListOf<DecodedDetection>()

        for (candidate in detections) {
            var isDuplicateItem = false

            for (existing in kept) {
                if (isDuplicate(candidate, existing, config)) {
                    isDuplicateItem = true
                    break
                }
            }

            if (!isDuplicateItem) {
                kept.add(candidate)
            }
        }

        return kept
    }

    private fun isDuplicate(
            candidate: DecodedDetection,
            kept: DecodedDetection,
            config: DecodeConfig
    ): Boolean {
        var overlap = 0
        var candidateArea = 0
        var keptArea = 0

        for (index in candidate.mask.indices) {
            val hasCandidate = candidate.mask[index] != 0.toByte()
            val hasKept = kept.mask[index] != 0.toByte()

            if (hasCandidate) {
                candidateArea += 1
            }

            if (hasKept) {
                keptArea += 1
            }

            if (hasCandidate && hasKept) {
                overlap += 1
            }
        }

        val smaller = min(candidateArea, keptArea)
        val union = candidateArea + keptArea - overlap

        if (smaller == 0 || union == 0) {
            return false
        }

        val maskIou = overlap.toFloat() / union.toFloat()
        val containment = overlap.toFloat() / smaller.toFloat()
        val boxIou = calculateBoxIou(candidate.boxXyxy, kept.boxXyxy)

        return maskIou >= config.maskIouThreshold ||
            (containment >= config.containmentThreshold && boxIou >= config.boxIouGuard)
    }
}
