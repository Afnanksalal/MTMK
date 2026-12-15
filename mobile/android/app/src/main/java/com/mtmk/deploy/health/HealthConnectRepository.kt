package com.mtmk.deploy.health

import android.content.Context
import androidx.health.connect.client.HealthConnectClient
import androidx.health.connect.client.HealthConnectFeatures
import androidx.health.connect.client.permission.HealthPermission
import androidx.health.connect.client.records.HeartRateRecord
import androidx.health.connect.client.records.HeartRateVariabilityRmssdRecord
import androidx.health.connect.client.records.OxygenSaturationRecord
import androidx.health.connect.client.records.RespiratoryRateRecord
import androidx.health.connect.client.records.SkinTemperatureRecord
import androidx.health.connect.client.records.SleepSessionRecord
import androidx.health.connect.client.records.StepsRecord
import androidx.health.connect.client.request.ReadRecordsRequest
import androidx.health.connect.client.time.TimeRangeFilter
import java.time.Duration
import java.time.Instant

enum class HealthConnectAvailability {
    AVAILABLE,
    UPDATE_REQUIRED,
    UNAVAILABLE,
}

data class HealthConnectStatus(
    val availability: HealthConnectAvailability,
    val grantedPermissions: Set<String> = emptySet(),
    val skinTempSupported: Boolean = false,
) {
    val hasAnyPermission: Boolean get() = grantedPermissions.isNotEmpty()
    val hasAllPermissions: Boolean get() = grantedPermissions.containsAll(HealthConnectRepository.REQUIRED_PERMISSIONS)
}

/**
 * Android Health Connect integration module reading HR, HRV (RMSSD), steps, SpO2,
 * skin temperature, sleep sessions, and respiratory rate over a 7-day rolling lookback
 * for on-device MTMK window construction (`E1`, `E2`, `E4fit`).
 */
class HealthConnectRepository(
    private val context: Context,
) {
    fun getAvailability(): HealthConnectAvailability =
        when (HealthConnectClient.getSdkStatus(context)) {
            HealthConnectClient.SDK_AVAILABLE -> HealthConnectAvailability.AVAILABLE
            HealthConnectClient.SDK_UNAVAILABLE_PROVIDER_UPDATE_REQUIRED ->
                HealthConnectAvailability.UPDATE_REQUIRED
            else -> HealthConnectAvailability.UNAVAILABLE
        }

    private fun clientOrNull(): HealthConnectClient? =
        if (getAvailability() == HealthConnectAvailability.AVAILABLE) {
            HealthConnectClient.getOrCreate(context)
        } else {
            null
        }

    suspend fun getStatus(): HealthConnectStatus {
        val availability = getAvailability()
        val client = clientOrNull() ?: return HealthConnectStatus(availability)
        val granted = runCatching {
            client.permissionController.getGrantedPermissions()
        }.getOrDefault(emptySet())
        val skinSupported = runCatching {
            client.features.getFeatureStatus(HealthConnectFeatures.FEATURE_SKIN_TEMPERATURE) ==
                HealthConnectFeatures.FEATURE_STATUS_AVAILABLE
        }.getOrDefault(false)
        return HealthConnectStatus(
            availability = availability,
            grantedPermissions = granted,
            skinTempSupported = skinSupported,
        )
    }

    /**
     * Reads all permitted Health Connect records across the 7-day lookback window
     * required by `E4fit` (168h), which also covers `E1` (10h) and `E2` (2h).
     */
    suspend fun readSnapshot(now: Instant = Instant.now()): HealthSamplesSnapshot {
        val client = clientOrNull() ?: return HealthSamplesSnapshot(fetchedAt = now)
        val granted = runCatching {
            client.permissionController.getGrantedPermissions()
        }.getOrDefault(emptySet())

        val start7d = now.minus(Duration.ofDays(7))
        val filter = TimeRangeFilter.between(start7d, now)

        val hrSamples = if (PERM_HEART_RATE in granted) {
            readAllPages(client, HeartRateRecord::class, filter).flatMap { record ->
                record.samples.map { PointSample(it.time, it.beatsPerMinute.toDouble()) }
            }
        } else {
            emptyList()
        }

        val rmssdSamples = if (PERM_HRV in granted) {
            readAllPages(client, HeartRateVariabilityRmssdRecord::class, filter).map { record ->
                PointSample(record.time, record.heartRateVariabilityMillis)
            }
        } else {
            emptyList()
        }

        val stepIntervals = if (PERM_STEPS in granted) {
            readAllPages(client, StepsRecord::class, filter).map { record ->
                IntervalCountSample(record.startTime, record.endTime, record.count.toDouble())
            }
        } else {
            emptyList()
        }

        val spo2Samples = if (PERM_SPO2 in granted) {
            readAllPages(client, OxygenSaturationRecord::class, filter).map { record ->
                PointSample(record.time, record.percentage.value)
            }
        } else {
            emptyList()
        }

        val skinTempSamples = if (PERM_SKIN_TEMP in granted) {
            runCatching {
                readAllPages(client, SkinTemperatureRecord::class, filter).flatMap { record ->
                    val baselineC = record.baseline?.inCelsius
                    record.deltas.map { delta ->
                        SkinTempSample(
                            time = delta.time,
                            deltaCelsius = delta.delta.inCelsius,
                            baselineCelsius = baselineC,
                        )
                    }
                }
            }.getOrDefault(emptyList())
        } else {
            emptyList()
        }

        val sleepIntervals = if (PERM_SLEEP in granted) {
            readAllPages(client, SleepSessionRecord::class, filter).flatMap { session ->
                if (session.stages.isEmpty()) {
                    // SYNC WITH Python health_connect_map.py: whole session counts as asleep if stages absent
                    listOf(SleepIntervalSample(session.startTime, session.endTime, isAsleep = true))
                } else {
                    session.stages.map { stage ->
                        SleepIntervalSample(
                            startTime = stage.startTime,
                            endTime = stage.endTime,
                            isAsleep = stage.stage in ASLEEP_STAGE_TYPES,
                        )
                    }
                }
            }
        } else {
            emptyList()
        }

        val respSamples = if (PERM_RESPIRATORY in granted) {
            readAllPages(client, RespiratoryRateRecord::class, filter).map { record ->
                PointSample(record.time, record.rate)
            }
        } else {
            emptyList()
        }

        return HealthSamplesSnapshot(
            fetchedAt = now,
            heartRateBpm = hrSamples,
            hrvRmssdMs = rmssdSamples,
            steps = stepIntervals,
            spo2Percent = spo2Samples,
            skinTemp = skinTempSamples,
            sleepIntervals = sleepIntervals,
            respiratoryRateBrpm = respSamples,
        )
    }

    private suspend fun <T : androidx.health.connect.client.records.Record> readAllPages(
        client: HealthConnectClient,
        recordType: kotlin.reflect.KClass<T>,
        filter: TimeRangeFilter,
    ): List<T> {
        val out = mutableListOf<T>()
        var pageToken: String? = null
        do {
            val response = client.readRecords(
                ReadRecordsRequest(
                    recordType = recordType,
                    timeRangeFilter = filter,
                    pageToken = pageToken,
                ),
            )
            out.addAll(response.records)
            pageToken = response.pageToken
        } while (pageToken != null)
        return out
    }

    companion object {
        val PERM_HEART_RATE = HealthPermission.getReadPermission(HeartRateRecord::class)
        val PERM_HRV = HealthPermission.getReadPermission(HeartRateVariabilityRmssdRecord::class)
        val PERM_STEPS = HealthPermission.getReadPermission(StepsRecord::class)
        val PERM_SPO2 = HealthPermission.getReadPermission(OxygenSaturationRecord::class)
        val PERM_SKIN_TEMP = HealthPermission.getReadPermission(SkinTemperatureRecord::class)
        val PERM_SLEEP = HealthPermission.getReadPermission(SleepSessionRecord::class)
        val PERM_RESPIRATORY = HealthPermission.getReadPermission(RespiratoryRateRecord::class)

        val REQUIRED_PERMISSIONS: Set<String> = setOf(
            PERM_HEART_RATE,
            PERM_HRV,
            PERM_STEPS,
            PERM_SPO2,
            PERM_SKIN_TEMP,
            PERM_SLEEP,
            PERM_RESPIRATORY,
        )

        private val ASLEEP_STAGE_TYPES = setOf(
            SleepSessionRecord.STAGE_TYPE_SLEEPING,
            SleepSessionRecord.STAGE_TYPE_LIGHT,
            SleepSessionRecord.STAGE_TYPE_DEEP,
            SleepSessionRecord.STAGE_TYPE_REM,
        )
    }
}
