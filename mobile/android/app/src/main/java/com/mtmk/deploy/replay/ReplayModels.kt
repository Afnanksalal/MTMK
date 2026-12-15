package com.mtmk.deploy.replay

import com.mtmk.deploy.core.WindowTensor
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class ReplayCatalogJson(
    val version: Int = 1,
    val scenarios: List<ReplayScenarioJson>,
)

@Serializable
data class ReplayScenarioJson(
    val id: String,
    val title: String,
    val subtitle: String,
    val badge: String,
    val description: String,
    @SerialName("sleep_hint") val sleepHint: String = "deep",
    @SerialName("state_hint") val stateHint: String = "baseline",
    @SerialName("ecg_abnormal") val ecgAbnormal: Boolean = false,
    val windows: Map<String, ReplayWindowSpecJson>,
)

/**
 * Supports either:
 * 1. Compact parametric channel descriptors (`channels` + optional `ecg_pattern`), or
 * 2. Exact dense `[steps][channels]` arrays (`dense_values`, `dense_mask`) exported from Python.
 */
@Serializable
data class ReplayWindowSpecJson(
    @SerialName("input_name") val inputName: String,
    val steps: Int,
    @SerialName("n_channels") val nChannels: Int,
    val slots: List<String>,
    val channels: Map<String, ReplayChannelSpecJson> = emptyMap(),
    @SerialName("ecg_pattern") val ecgPattern: ReplayEcgPatternJson? = null,
    @SerialName("dense_values") val denseValues: List<List<Float>>? = null,
    @SerialName("dense_mask") val denseMask: List<List<Float>>? = null,
)

@Serializable
data class ReplayChannelSpecJson(
    val baseline: Float,
    val amplitude: Float = 0f,
    val trend: Float = 0f,
    @SerialName("cycles") val cycles: Float = 1f,
    @SerialName("phase_rad") val phaseRad: Float = 0f,
    @SerialName("observed_frac") val observedFrac: Float = 1f,
    @SerialName("dropout_start") val dropoutStart: Float = 1f,
    @SerialName("dropout_end") val dropoutEnd: Float = 1f,
)

@Serializable
data class ReplayEcgPatternJson(
    @SerialName("heart_rate_bpm") val heartRateBpm: Float = 64f,
    val abnormal: Boolean = false,
    @SerialName("active_leads") val activeLeads: Int = 12,
    @SerialName("dropout_tail_frac") val dropoutTailFrac: Float = 0f,
)

data class ReplayScenario(
    val id: String,
    val title: String,
    val subtitle: String,
    val badge: String,
    val description: String,
    val sleepHint: String,
    val stateHint: String,
    val ecgAbnormal: Boolean,
    val windows: Map<String, WindowTensor>,
    val slotsByBufferKey: Map<String, List<String>>,
)
