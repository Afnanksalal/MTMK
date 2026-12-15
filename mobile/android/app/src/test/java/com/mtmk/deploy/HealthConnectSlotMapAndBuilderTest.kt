package com.mtmk.deploy

import com.mtmk.deploy.health.HealthConnectSlotMap
import com.mtmk.deploy.health.HealthConnectWindowBuilder
import com.mtmk.deploy.health.HealthSamplesSnapshot
import com.mtmk.deploy.health.IntervalCountSample
import com.mtmk.deploy.health.PointSample
import com.mtmk.deploy.health.SkinTempSample
import com.mtmk.deploy.health.SleepIntervalSample
import com.mtmk.deploy.replay.EcgCsvParser
import com.mtmk.deploy.replay.ReplayRepository
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.time.Instant
import java.time.ZoneOffset

class HealthConnectSlotMapAndBuilderTest {

    @Test
    fun enforcesPythonHealthConnectMappingPolicies() {
        // Steps -> activity (steps_per_min): allowed ONLY for E4fit, rejected for E1 and E2 (need accel g)
        assertTrue(HealthConnectSlotMap.resolve("StepsRecord", HealthConnectSlotMap.PROFILE_E4FIT).ok)
        assertFalse(HealthConnectSlotMap.resolve("StepsRecord", HealthConnectSlotMap.PROFILE_E1).ok)
        assertFalse(HealthConnectSlotMap.resolve("StepsRecord", HealthConnectSlotMap.PROFILE_E2).ok)

        // SpO2 was never observed in E2 training -> stays masked
        assertFalse(HealthConnectSlotMap.resolve("OxygenSaturationRecord", HealthConnectSlotMap.PROFILE_E2).ok)

        // SkinTemperatureRecord (degC_rel) maps directly to E4fit, needs baseline for E2 (absolute degC)
        assertTrue(HealthConnectSlotMap.resolve("SkinTemperatureRecord", HealthConnectSlotMap.PROFILE_E4FIT).ok)
        assertFalse(HealthConnectSlotMap.resolve("SkinTemperatureRecord", HealthConnectSlotMap.PROFILE_E2, baselineAvailable = false).ok)
        val e2Skin = HealthConnectSlotMap.resolve("SkinTemperatureRecord", HealthConnectSlotMap.PROFILE_E2, baselineAvailable = true)
        assertTrue(e2Skin.ok && e2Skin.needsBaseline)

        // RestingHeartRate and ActiveCaloriesBurned are explicitly unsupported
        assertFalse(HealthConnectSlotMap.resolve("RestingHeartRateRecord", HealthConnectSlotMap.PROFILE_E1).ok)
        assertFalse(HealthConnectSlotMap.resolve("ActiveCaloriesBurnedRecord", HealthConnectSlotMap.PROFILE_E4FIT).ok)
    }

    @Test
    fun windowBuilderBinsProRataStepsSleepAndClipsOutOfRangeToMissing() {
        val now = Instant.parse("2026-12-15T12:00:00Z")
        val snapshot = HealthSamplesSnapshot(
            fetchedAt = now,
            heartRateBpm = listOf(
                PointSample(now.minusSeconds(120), 62.0),
                PointSample(now.minusSeconds(60), 999.0), // invalid (> 200 bpm) -> clipped out when averaged alone
            ),
            hrvRmssdMs = listOf(PointSample(now.minusSeconds(1800), 54.0)),
            steps = listOf(
                // 600 steps over exactly 1 hour -> 10.0 steps/min in that hourly bin
                IntervalCountSample(now.minusSeconds(3600), now, 600.0),
            ),
            skinTemp = listOf(
                SkinTempSample(now.minusSeconds(600), deltaCelsius = -0.5, baselineCelsius = 33.8),
            ),
            sleepIntervals = listOf(
                // 30 min asleep inside an hourly bin -> 0.5 fitbit_hours
                SleepIntervalSample(now.minusSeconds(7200), now.minusSeconds(5400), isAsleep = true),
            ),
        )

        val windows = HealthConnectWindowBuilder.buildConsumerWindows(
            snapshot = snapshot,
            zoneId = ZoneOffset.UTC,
        )

        assertTrue("E4fit" in windows)
        assertTrue("E2" in windows)
        assertTrue("E1" in windows)

        val e4fit = windows.getValue("E4fit")
        assertEquals(168, e4fit.steps)
        assertEquals(6, e4fit.channels)
        // Last hour bin (idx 166 covers [11:00, 12:00), idx 167 covers [12:00, 13:00))
        // Activity channel is slot index 5
        val actIdx = HealthConnectSlotMap.PROFILE_E4FIT.slots.indexOf("activity")
        assertEquals(10.0f, e4fit.valueAt(166, actIdx), 1e-4f)
        assertEquals(1.0f, e4fit.maskAt(166, actIdx), 1e-6f)

        // Sleep channel (slot index 2) at hour [10:00, 11:00) -> bin 165 = 0.5h
        val sleepIdx = HealthConnectSlotMap.PROFILE_E4FIT.slots.indexOf("sleep_duration")
        assertEquals(0.5f, e4fit.valueAt(165, sleepIdx), 1e-4f)

        // Skin temp delta (-0.5) on E4fit, absolute (33.3) on E2
        val e2 = windows.getValue("E2")
        val e2SkinIdx = HealthConnectSlotMap.PROFILE_E2.slots.indexOf("skin_temp")
        var foundAbsTemp = false
        for (t in 0 until e2.steps) {
            if (e2.maskAt(t, e2SkinIdx) > 0.5f) {
                assertEquals(33.3f, e2.valueAt(t, e2SkinIdx), 1e-4f)
                foundAbsTemp = true
            }
        }
        assertTrue(foundAbsTemp)
    }

    @Test
    fun masksRowsOutsideTrainedContextBins() {
        val now = Instant.parse("2026-12-15T12:00:00Z")
        // Dense HR across the whole E1 window so every bin would otherwise be observed.
        val hr = (0 until 120).map { i ->
            PointSample(now.minusSeconds((119 - i) * 300L + 10), 60.0)
        }
        val snapshot = HealthSamplesSnapshot(fetchedAt = now, heartRateBpm = hr)
        val e1 = HealthConnectWindowBuilder.buildWindow(
            profile = HealthConnectSlotMap.PROFILE_E1,
            snapshot = snapshot,
            zoneId = ZoneOffset.UTC,
        )
        val rhr = HealthConnectSlotMap.PROFILE_E1.slots.indexOf("rhr")
        // First 96 rows (120 - 24 context) stay masked; last 24 may be observed.
        for (t in 0 until 96) {
            assertEquals(0.0f, e1.maskAt(t, rhr), 1e-6f)
        }
        var observed = 0
        for (t in 96 until 120) {
            if (e1.maskAt(t, rhr) > 0.5f) observed++
        }
        assertTrue(observed > 0)
    }

    @Test
    fun stepRateUsesCoveredMinutesAndRequiresHalfBinCoverage() {
        val now = Instant.parse("2026-12-15T12:00:00Z")
        val actIdx = HealthConnectSlotMap.PROFILE_E4FIT.slots.indexOf("activity")
        // 600 steps over 30 min of the hour ending at 12:00 -> 20 steps/min (not 10).
        val halfHour = HealthSamplesSnapshot(
            fetchedAt = now,
            steps = listOf(IntervalCountSample(now.minusSeconds(1800), now, 600.0)),
        )
        val half = HealthConnectWindowBuilder.buildWindow(
            HealthConnectSlotMap.PROFILE_E4FIT,
            halfHour,
            ZoneOffset.UTC,
        )
        assertEquals(20.0f, half.valueAt(166, actIdx), 1e-4f)
        assertEquals(1.0f, half.maskAt(166, actIdx), 1e-6f)

        // 60 steps over 6 min (< 50% of hour) -> stay masked.
        val short = HealthConnectWindowBuilder.buildWindow(
            HealthConnectSlotMap.PROFILE_E4FIT,
            HealthSamplesSnapshot(
                fetchedAt = now,
                steps = listOf(IntervalCountSample(now.minusSeconds(360), now, 60.0)),
            ),
            ZoneOffset.UTC,
        )
        assertEquals(0.0f, short.maskAt(166, actIdx), 1e-6f)
    }

    @Test
    fun awakeSleepSessionRecordsObservedZeroSleep() {
        val now = Instant.parse("2026-12-15T12:00:00Z")
        val sleepIdx = HealthConnectSlotMap.PROFILE_E4FIT.slots.indexOf("sleep_duration")
        val snapshot = HealthSamplesSnapshot(
            fetchedAt = now,
            sleepIntervals = listOf(
                // Awake-only hour [10:00, 11:00) -> observed 0.0 fitbit_hours
                SleepIntervalSample(now.minusSeconds(7200), now.minusSeconds(3600), isAsleep = false),
            ),
        )
        val e4 = HealthConnectWindowBuilder.buildWindow(
            HealthConnectSlotMap.PROFILE_E4FIT,
            snapshot,
            ZoneOffset.UTC,
        )
        assertEquals(1.0f, e4.maskAt(165, sleepIdx), 1e-6f)
        assertEquals(0.0f, e4.valueAt(165, sleepIdx), 1e-6f)
    }

    @Test
    fun ecgCsvParserDerivesEinthovenGoldbergLeads() {
        val sb = StringBuilder("I,II\n")
        repeat(1000) {
            sb.append("0.40,1.00\n")
        }
        val tensor = EcgCsvParser.parse100HzCsv(sb.toString())
        assertEquals(1000, tensor.steps)
        assertEquals(12, tensor.channels)
        // III = II - I = 0.60, AVR = -0.5*(I+II) = -0.70, AVL = I - 0.5*II = -0.10, AVF = II - 0.5*I = 0.80
        assertEquals(0.40f, tensor.valueAt(0, 0), 1e-5f)
        assertEquals(1.00f, tensor.valueAt(0, 1), 1e-5f)
        assertEquals(0.60f, tensor.valueAt(0, 2), 1e-5f)
        assertEquals(-0.70f, tensor.valueAt(0, 3), 1e-5f)
        assertEquals(-0.10f, tensor.valueAt(0, 4), 1e-5f)
        assertEquals(0.80f, tensor.valueAt(0, 5), 1e-5f)
        // Precordial V1 (idx 6) stays absent (mask = 0)
        assertEquals(0.0f, tensor.maskAt(0, 6), 1e-6f)
    }

    @Test
    fun replayScenariosAssetParsesCleanly() {
        val candidates = listOf(
            File("src/main/assets/replay/scenarios.json"),
            File("app/src/main/assets/replay/scenarios.json"),
        )
        val file = candidates.firstOrNull { it.isFile } ?: return
        val scenarios = ReplayRepository().parseCatalog(file.readText())
        assertEquals(4, scenarios.size)
        for (s in scenarios) {
            assertEquals(120, s.windows.getValue("E1").steps)
            assertEquals(24, s.windows.getValue("E2").steps)
            assertEquals(168, s.windows.getValue("E4fit").steps)
            assertEquals(1000, s.windows.getValue("ECG12").steps)
        }
    }
}
