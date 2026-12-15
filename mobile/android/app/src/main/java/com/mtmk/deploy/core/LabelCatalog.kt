package com.mtmk.deploy.core

/**
 * Task label catalog matching `labels.json` and `mtmk.deploy.runtime.LabelCatalog`.
 *
 * For classification specialists (`kind == "cls"`), entries are class labels in softmax output order.
 * For regression specialists (`kind == "reg"`), entries are physical channel slots in output order.
 */
class LabelCatalog(
    private val entries: Map<String, List<String>>,
) {
    val tasks: Set<String> get() = entries.keys

    fun labelsFor(task: String): List<String> =
        entries[task] ?: throw IllegalArgumentException("Unknown task in LabelCatalog: $task")

    fun classLabel(task: String, index: Int): String {
        val labels = labelsFor(task)
        require(index in labels.indices) { "Class index $index out of bounds for $task ($labels)" }
        return labels[index]
    }

    fun asMap(): Map<String, List<String>> = entries

    override fun equals(other: Any?): Boolean =
        other is LabelCatalog && entries == other.entries

    override fun hashCode(): Int = entries.hashCode()

    override fun toString(): String = "LabelCatalog($entries)"

    companion object {
        fun fromContracts(contracts: Map<String, ExpertContract>): LabelCatalog =
            LabelCatalog(
                contracts.mapValues { (_, c) ->
                    if (c.isClassification) c.classes else c.slots
                },
            )

        /**
         * Human-readable display formatting for class names and channel slots in the UI.
         */
        fun displayLabel(raw: String): String = when (raw) {
            "wake" -> "Wake"
            "light" -> "Light Sleep"
            "deep" -> "Deep Sleep"
            "rem" -> "REM Sleep"
            "baseline" -> "Baseline"
            "stress" -> "Elevated Stress"
            "static" -> "Static"
            "dynamic" -> "Dynamic Activity"
            "sleep" -> "Sleep"
            "sedentary" -> "Sedentary"
            "moderate-vigorous" -> "Moderate–Vigorous"
            "normal" -> "Normal Sinus"
            "abnormal" -> "Abnormal ECG"
            "rmssd" -> "HRV (RMSSD)"
            "sdnn" -> "HRV (SDNN)"
            "rhr" -> "Heart Rate"
            "skin_temp" -> "Skin Temp"
            "spo2" -> "Blood Oxygen (SpO₂)"
            "activity" -> "Activity"
            "movement_var" -> "Movement Variance"
            "resp_proxy" -> "Respiratory Rate"
            "sleep_duration" -> "Sleep Duration"
            "circadian" -> "Circadian Phase"
            "tod_sin" -> "Time-of-Day"
            else -> raw.replace('_', ' ').replaceFirstChar { it.uppercase() }
        }

        fun displayUnit(slot: String, contractUnit: String?): String {
            val u = contractUnit?.takeIf { it != "registry" }
            if (u != null) {
                return when (u) {
                    "steps_per_min" -> "steps/min"
                    "fitbit_hours" -> "h/h"
                    "algo_hours" -> "h/h"
                    "degC_rel" -> "°C Δ"
                    "mims_per_min" -> "MIMS/min"
                    else -> u
                }
            }
            return when (slot) {
                "rmssd", "sdnn" -> "ms"
                "rhr" -> "bpm"
                "skin_temp" -> "°C"
                "spo2" -> "%"
                "activity" -> "g"
                "movement_var" -> "g²"
                "resp_proxy" -> "brpm"
                "sleep_duration" -> "h"
                "circadian", "tod_sin" -> "phase"
                else -> ""
            }
        }
    }
}
