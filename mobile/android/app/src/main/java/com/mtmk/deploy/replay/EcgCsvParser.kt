package com.mtmk.deploy.replay

import com.mtmk.deploy.core.WindowTensor

/**
 * Lightweight 100 Hz 12-lead ECG CSV parser matching `src/mtmk/deploy/ingest/ecg_file.py`.
 *
 * SYNC WITH Python: `src/mtmk/deploy/ingest/ecg_file.py` & `configs/schema.json`
 * - Fixed schema lead order: `I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6` (10 s x 100 Hz = 1000 rows, in mV).
 * - Derives limb leads `III`, `AVR`, `AVL`, `AVF` via Einthoven / Goldberg when `I` and `II` are observed.
 * - Clips out-of-range values outside `[-10, 10]` mV to missing (`mask = 0`), never imputes.
 */
object EcgCsvParser {
    val LEADS: List<String> = listOf("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
    val EIGHT_LEADS: List<String> = listOf("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
    const val STEPS = 1000
    const val CHANNELS = 12
    const val MIN_MV = -10.0f
    const val MAX_MV = 10.0f

    private val INDEX_COLUMNS = setOf("time", "t", "ts", "timestamp", "sample", "samples", "index", "idx", "unnamed0", "")

    private val ALIASES: Map<String, Int> = buildMap {
        LEADS.forEachIndexed { idx, lead ->
            val k = normalizeKey(lead)
            for (prefix in listOf("", "lead", "ecg", "ecglead")) {
                put(prefix + k, idx)
            }
            put("lead${idx + 1}", idx)
            put("ch${idx + 1}", idx)
        }
        put("di", 0)
        put("dii", 1)
        put("diii", 2)
        put("mlii", 1)
    }

    fun parse100HzCsv(
        csvText: String,
        unitScaleToMv: Float = 1.0f,
        allowShort: Boolean = false,
    ): WindowTensor {
        val lines = csvText.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toList()
        require(lines.isNotEmpty()) { "ECG CSV is empty" }

        val firstCells = lines[0].split(',').map { it.trim() }
        val hasHeader = firstCells.any { it.toFloatOrNull() == null }
        val dataLines = if (hasHeader) lines.drop(1) else lines

        if (!allowShort) {
            require(dataLines.size >= STEPS) {
                "ECG CSV has ${dataLines.size} samples at 100 Hz; expected at least $STEPS (10 s)"
            }
        }

        // Map CSV column index -> canonical lead index (0..11)
        val colToLead: Map<Int, Int> = if (hasHeader) {
            buildMap {
                firstCells.forEachIndexed { colIdx, rawName ->
                    val k = normalizeKey(rawName)
                    if (k !in INDEX_COLUMNS) {
                        ALIASES[k]?.let { leadIdx -> put(colIdx, leadIdx) }
                    }
                }
            }
        } else {
            when (firstCells.size) {
                12 -> (0 until 12).associateWith { it }
                8 -> EIGHT_LEADS.mapIndexed { colIdx, lead -> colIdx to LEADS.indexOf(lead) }.toMap()
                1 -> mapOf(0 to 0) // Lead I only
                else -> throw IllegalArgumentException(
                    "Headerless ECG CSV must have 12, 8, or 1 columns, got ${firstCells.size}",
                )
            }
        }
        require(colToLead.isNotEmpty()) { "No recognized ECG lead columns found" }

        val values = FloatArray(STEPS * CHANNELS)
        val mask = FloatArray(STEPS * CHANNELS)
        val nRows = minOf(STEPS, dataLines.size)

        for (t in 0 until nRows) {
            val cells = dataLines[t].split(',')
            val rowOffset = t * CHANNELS
            for ((colIdx, leadIdx) in colToLead) {
                val parsed = cells.getOrNull(colIdx)?.trim()?.toFloatOrNull() ?: continue
                val mv = parsed * unitScaleToMv
                if (mv.isFinite() && mv in MIN_MV..MAX_MV) {
                    values[rowOffset + leadIdx] = mv
                    mask[rowOffset + leadIdx] = 1f
                }
            }

            // Einthoven & Goldberg derivation when I (0) and II (1) are observed and augmented leads absent
            if (mask[rowOffset + 0] > 0.5f && mask[rowOffset + 1] > 0.5f) {
                val l1 = values[rowOffset + 0]
                val l2 = values[rowOffset + 1]
                deriveIfAbsent(values, mask, rowOffset, 2, l2 - l1)                 // III = II - I
                deriveIfAbsent(values, mask, rowOffset, 3, -0.5f * (l1 + l2))       // AVR = -0.5*(I + II)
                deriveIfAbsent(values, mask, rowOffset, 4, l1 - 0.5f * l2)          // AVL = I - 0.5*II
                deriveIfAbsent(values, mask, rowOffset, 5, l2 - 0.5f * l1)          // AVF = II - 0.5*I
            }
        }

        return WindowTensor("ECG12", STEPS, CHANNELS, values, mask)
    }

    private fun deriveIfAbsent(
        values: FloatArray,
        mask: FloatArray,
        rowOffset: Int,
        leadIdx: Int,
        derivedMv: Float,
    ) {
        if (mask[rowOffset + leadIdx] <= 0.5f && derivedMv.isFinite() && derivedMv in MIN_MV..MAX_MV) {
            values[rowOffset + leadIdx] = derivedMv
            mask[rowOffset + leadIdx] = 1f
        }
    }

    private fun normalizeKey(name: String): String =
        name.lowercase().replace(Regex("[^a-z0-9]"), "")
}
