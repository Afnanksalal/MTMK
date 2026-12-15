package com.mtmk.deploy

import com.mtmk.deploy.core.DEFAULT_SHIP_INPUT_ORDER
import com.mtmk.deploy.core.GroupSpec
import com.mtmk.deploy.core.MaskFeatureExtractor
import com.mtmk.deploy.core.WindowTensor
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.File

/**
 * Golden-vector parity tests verifying [MaskFeatureExtractor] matches Python
 * `src/mtmk/deploy/features.py` and `src/mtmk/moe/features.py` within 1e-6f.
 *
 * Also consumes `tests/fixtures/deploy_features.json` automatically if present.
 */
class MaskFeatureExtractorTest {

    private fun buildTestWindows(): Pair<WindowTensor, WindowTensor> {
        // Matches Python golden fixture generator:
        // E1 [120, 8]: (t + c) % 3 == 0 && t < 100, plus t in 110..119 on channel 0
        val mE1 = FloatArray(120 * 8)
        for (t in 0 until 120) {
            for (c in 0 until 8) {
                if ((t + c) % 3 == 0 && t < 100) {
                    mE1[t * 8 + c] = 1f
                }
            }
        }
        for (t in 110 until 120) {
            mE1[t * 8 + 0] = 1f
        }
        val wE1 = WindowTensor("E1", 120, 8, FloatArray(120 * 8), mE1)

        // E2 [24, 7]: channels {0, 1, 2, 4} observed for t >= 6
        val mE2 = FloatArray(24 * 7)
        val activeChannels = setOf(0, 1, 2, 4)
        for (t in 6 until 24) {
            for (c in activeChannels) {
                mE2[t * 7 + c] = 1f
            }
        }
        val wE2 = WindowTensor("E2", 24, 7, FloatArray(24 * 7), mE2)
        return wE1 to wE2
    }

    @Test
    fun coverageSummaryMatchesPythonGoldenVectors() {
        val (wE1, wE2) = buildTestWindows()

        val e1Summary = MaskFeatureExtractor.coverageSummary(wE1.mask, wE1.steps, wE1.channels)
        assertArrayEquals(
            floatArrayOf(0.28854167f, 0.9166667f, 1.0f, 0.15416667f),
            e1Summary,
            1e-6f,
        )

        val e2Summary = MaskFeatureExtractor.coverageSummary(wE2.mask, wE2.steps, wE2.channels)
        assertArrayEquals(
            floatArrayOf(0.42857143f, 0.75f, 0.5714286f, 0.5714286f),
            e2Summary,
            1e-6f,
        )
    }

    @Test
    fun groupFeaturesMatchPython35DimVectorWithNullPlaceholders() {
        val (wE1, wE2) = buildTestWindows()
        val got = MaskFeatureExtractor.groupFeatures(
            inputsByName = mapOf("E1" to wE1, "E2" to wE2),
            inputOrder = DEFAULT_SHIP_INPUT_ORDER,
        )
        assertEquals(35, got.size)
        val expected = floatArrayOf(
            0.2885417f, 0.9166667f, 1.0f, 0.1541667f, // E1
            0.0f, 0.0f, 0.0f, 0.0f,                   // E1eeg (absent)
            0.4285714f, 0.75f, 0.5714286f, 0.5714286f, // E2
            0.0f, 0.0f, 0.0f, 0.0f,                   // E4 (absent)
            0.0f, 0.0f, 0.0f, 0.0f,                   // ECG12 (absent)
            0.0f, 0.0f, 0.0f, 0.0f,                   // null placeholder
            0.0f, 0.0f, 0.0f, 0.0f,                   // null placeholder
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, // modality flags
        )
        assertArrayEquals(expected, got, 1e-6f)
    }

    @Test
    fun expertFeaturesMatchPythonSleepAndPinnedStateVectors() {
        val (wE1, wE2) = buildTestWindows()
        val channelCounts = mapOf("E1" to 8, "E1eeg" to 8, "E2" to 7)

        val sleepSpec = GroupSpec("sleep", listOf("E1", "E1eeg"), listOf("E1", "E1eeg"))
        val sleepGot = MaskFeatureExtractor.expertFeatures(
            spec = sleepSpec,
            inputsByName = mapOf("E1" to wE1, "E2" to wE2),
            channelCounts = channelCounts,
            requestedTask = null,
        )
        assertEquals(28, sleepGot.size)
        val sleepExpected = floatArrayOf(
            0.2885417f, 0.9166667f, 1.0f, 0.1541667f,
            0.3666667f, 0.275f, 0.275f, 0.2833333f, 0.275f, 0.275f, 0.2833333f, 0.275f,
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f,
            0.0f, 0.0f,
        )
        assertArrayEquals(sleepExpected, sleepGot, 1e-6f)

        val stateSpec = GroupSpec("state", listOf("E2", "E2act", "E2cap"), listOf("E2"))
        val stateGot = MaskFeatureExtractor.expertFeatures(
            spec = stateSpec,
            inputsByName = mapOf("E1" to wE1, "E2" to wE2),
            channelCounts = channelCounts,
            requestedTask = "E2act",
        )
        assertEquals(15, stateGot.size)
        val stateExpected = floatArrayOf(
            0.4285714f, 0.75f, 0.5714286f, 0.5714286f,
            0.75f, 0.75f, 0.75f, 0.0f, 0.75f, 0.0f, 0.0f,
            1.0f,
            0.0f, 1.0f, 0.0f,
        )
        assertArrayEquals(stateExpected, stateGot, 1e-6f)
    }

    @Test
    fun edgeCasesSingleStepAndAllZeroMasks() {
        val zeroSummary = MaskFeatureExtractor.coverageSummary(FloatArray(16), steps = 4, channels = 4)
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 0f), zeroSummary, 1e-7f)

        // Single step (tailLen = max(1, 1/4) = 1), 1 of 2 channels observed
        val singleStep = MaskFeatureExtractor.coverageSummary(floatArrayOf(1f, 0f), steps = 1, channels = 2)
        assertArrayEquals(floatArrayOf(0.5f, 1.0f, 0.5f, 0.5f), singleStep, 1e-7f)

        assertThrows(IllegalArgumentException::class.java) {
            MaskFeatureExtractor.groupFeatures(emptyMap())
        }
    }

    @Test
    fun externalGoldenFixturesIfPresent() {
        // Optional hook for shared cross-language fixture at <repo>/tests/fixtures/deploy_features.json
        val candidates = listOf(
            File("../../../tests/fixtures/deploy_features.json"),
            File("../../../../tests/fixtures/deploy_features.json"),
        )
        val fixtureFile = candidates.firstOrNull { it.isFile } ?: return
        val root = Json.parseToJsonElement(fixtureFile.readText()).jsonObject
        val cases = root["cases"]?.jsonArray ?: return
        for (item in cases) {
            val obj = item.jsonObject
            val steps = obj["steps"]?.jsonPrimitive?.int ?: continue
            val channels = obj["channels"]?.jsonPrimitive?.int ?: continue
            val maskArr = flattenFloatArray(obj["mask"]!!.jsonArray)
            val expectedSummary = obj["coverage_summary"]?.jsonArray?.map { it.jsonPrimitive.float }?.toFloatArray()
            if (expectedSummary != null) {
                val got = MaskFeatureExtractor.coverageSummary(maskArr, steps, channels)
                assertArrayEquals(expectedSummary, got, 1e-5f)
            }
        }
    }

    private fun flattenFloatArray(arr: JsonArray): FloatArray {
        val out = mutableListOf<Float>()
        fun walk(a: JsonArray) {
            for (el in a) {
                if (el is JsonArray) walk(el) else out.add(el.jsonPrimitive.float)
            }
        }
        walk(arr)
        return out.toFloatArray()
    }
}
