package com.mtmk.deploy.core

/**
 * Executes tiny MoE routing gates (`gates/group.tflite` and `gates/expert_<group>.tflite`)
 * with hard argmax over available candidates.
 *
 * Mirrors `DeployRuntime._choose` in `src/mtmk/deploy/runtime.py`:
 * unavailable groups or specialists are masked to `-Infinity` before `argmax`.
 */
class GateRunner(
    private val backend: InterpreterBackend,
) {
    fun chooseGroup(
        features: FloatArray,
        groupOrder: List<String>,
        available: List<Boolean>,
    ): GateDecision = choose(
        gateName = "group",
        relativePath = "gates/group.tflite",
        features = features,
        candidates = groupOrder,
        available = available,
    )

    fun chooseExpert(
        groupName: String,
        features: FloatArray,
        tasks: List<String>,
        available: List<Boolean>,
    ): GateDecision = choose(
        gateName = "expert_$groupName",
        relativePath = "gates/expert_$groupName.tflite",
        features = features,
        candidates = tasks,
        available = available,
    )

    private fun choose(
        gateName: String,
        relativePath: String,
        features: FloatArray,
        candidates: List<String>,
        available: List<Boolean>,
    ): GateDecision {
        require(candidates.isNotEmpty()) { "$gateName: candidate list must not be empty" }
        require(candidates.size == available.size) {
            "$gateName: candidates (${candidates.size}) and available (${available.size}) size mismatch"
        }
        require(available.any { it }) { "no available inputs for $gateName" }

        val rawLogits = backend.runGate(relativePath, features, candidates.size)
        require(rawLogits.size == candidates.size) {
            "$gateName: expected ${candidates.size} logits, got ${rawLogits.size}"
        }

        var bestIndex = -1
        var bestScore = Float.NEGATIVE_INFINITY
        for (i in candidates.indices) {
            if (!available[i]) continue
            val score = rawLogits[i]
            if (bestIndex < 0 || score > bestScore) {
                bestScore = score
                bestIndex = i
            }
        }
        check(bestIndex >= 0) { "no available inputs for $gateName" }

        return GateDecision(
            gateName = gateName,
            chosen = candidates[bestIndex],
            chosenIndex = bestIndex,
            candidates = candidates,
            available = available,
            logits = rawLogits,
        )
    }
}
