package com.mtmk.deploy.core

/**
 * Executes a single frozen V2-Distill specialist (`experts/<task>/model.tflite`).
 *
 * The TFLite graph already embeds cleaning, scaling, calibration, persistence skip (for E4/E4fit),
 * physical unit rescaling, and the coverage-conditioned `defer_score` (see `src/mtmk/export_v2.py`).
 */
class SpecialistRunner(
    private val backend: InterpreterBackend,
    private val contracts: Map<String, ExpertContract>,
) {
    fun run(task: String, window: WindowTensor): SpecialistOutput {
        val contract = contracts[task]
            ?: throw IllegalArgumentException("Unknown specialist task '$task'")
        require(!contract.localOnly && task != "E1multi") {
            "Task '$task' is restricted to local research and cannot run in deploy runtime"
        }
        return backend.runSpecialist(
            relativePath = "experts/$task/model.tflite",
            contract = contract,
            window = window,
        )
    }
}
