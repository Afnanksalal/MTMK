package com.mtmk.deploy.core

/**
 * Hard-routed on-device MoE orchestrator matching Python `mtmk.deploy.runtime.DeployRuntime`.
 *
 * Key invariants:
 * - Only ONE specialist interpreter runs per `predictWindow(...)` call (hard routing).
 * - Windows are keyed by buffer key (`E1`, `E1eeg`, `E2`, `E4`, `E4fit`, `ECG12`).
 *   At most one unit convention per shared input (e.g., either `E4` or `E4fit`, never both in one call).
 * - Gate features depend exclusively on observation masks (`MaskFeatureExtractor`).
 * - Specialist outputs carry `defer_score` evaluated against `DeferralPolicy`.
 */
class Orchestrator(
    val bundle: LoadedBundle,
    private val backend: InterpreterBackend,
    private val deferralPolicy: DeferralPolicy = DeferralPolicy(),
) : AutoCloseable {

    private val gateRunner = GateRunner(backend)
    private val specialistRunner = SpecialistRunner(backend, bundle.contracts)

    private val channelCountsByInput: Map<String, Int> = buildMap {
        for (contract in bundle.contracts.values) {
            putIfAbsent(contract.inputName, contract.channels)
        }
    }

    /**
     * Runs hard-routed MoE inference on the supplied windows.
     *
     * @param windows Map of buffer key (`"E1"`, `"E2"`, `"E4fit"`, `"ECG12"`, ...) -> [WindowTensor].
     * @param pinnedGroup Optional group name (`"sleep"`, `"state"`, `"trends"`, `"ecg"`) to bypass the group gate.
     * @param pinnedTask Optional task name (`"E1"`, `"E2"`, `"E4fit"`, `"ECG12"`, ...) to bypass both gates.
     * @param policy Deferral threshold policy applied to the specialist's `defer_score`.
     */
    fun predictWindow(
        windows: Map<String, WindowTensor>,
        pinnedGroup: String? = null,
        pinnedTask: String? = null,
        policy: DeferralPolicy = deferralPolicy,
    ): PredictionResult {
        require(windows.isNotEmpty()) { "no input windows provided" }

        // Resolve buffer keys -> canonical router input names, enforcing one unit convention per input.
        val inputsByRouterName = LinkedHashMap<String, WindowTensor>()
        val validBufferKeys = bundle.bufferKeys.values.toSet()

        for ((key, rawWindow) in windows) {
            require(key in validBufferKeys) { "unknown input buffer key '$key'" }
            val routerInputName = bundle.contracts[key]?.inputName ?: key
            require(routerInputName !in inputsByRouterName) {
                "provide only one unit convention per '$routerInputName' window (conflict on '$key')"
            }
            val clean = rawWindow.sanitized()
            val expectedChannels = channelCountsByInput[routerInputName]
                ?: error("missing channel count for '$routerInputName'")
            require(clean.channels == expectedChannels) {
                "$key: expected $expectedChannels channels, got ${clean.channels}"
            }
            inputsByRouterName[routerInputName] = clean
        }

        val groupGateDecision: GateDecision?
        val expertGateDecision: GateDecision?
        val chosenGroup: String
        val chosenTask: String

        if (pinnedTask != null) {
            val contract = bundle.contracts[pinnedTask]
                ?: throw IllegalArgumentException("requested task '$pinnedTask' not in bundle")
            val bufferKey = bundle.bufferKeys[pinnedTask]
                ?: error("missing buffer key for '$pinnedTask'")
            require(bufferKey in windows) {
                "requested task '$pinnedTask' unavailable (missing buffer '$bufferKey')"
            }
            val impliedGroup = bundle.groupSpecs.values.firstOrNull { pinnedTask in it.tasks }?.name
                ?: error("task '$pinnedTask' belongs to no group")
            if (pinnedGroup != null) {
                require(pinnedGroup == impliedGroup) {
                    "task '$pinnedTask' belongs to group '$impliedGroup', not '$pinnedGroup'"
                }
            }
            groupGateDecision = null
            expertGateDecision = null
            chosenGroup = impliedGroup
            chosenTask = pinnedTask
        } else if (pinnedGroup != null) {
            val spec = bundle.groupSpecs[pinnedGroup]
                ?: throw IllegalArgumentException("unknown group '$pinnedGroup'")
            val expertFeats = MaskFeatureExtractor.expertFeatures(
                spec = spec,
                inputsByName = inputsByRouterName,
                channelCounts = channelCountsByInput,
                requestedTask = null,
            )
            val expertAvailable = spec.tasks.map { task -> bundle.bufferKeys[task] in windows }
            expertGateDecision = gateRunner.chooseExpert(pinnedGroup, expertFeats, spec.tasks, expertAvailable)
            groupGateDecision = null
            chosenGroup = pinnedGroup
            chosenTask = expertGateDecision.chosen
        } else {
            val groupOrder = bundle.manifest.groupOrder
            val groupFeats = MaskFeatureExtractor.groupFeatures(
                inputsByName = inputsByRouterName,
                inputOrder = bundle.manifest.inputOrder,
            )
            val groupAvailable = groupOrder.map { group ->
                val spec = bundle.groupSpecs.getValue(group)
                spec.tasks.any { task -> bundle.bufferKeys[task] in windows }
            }
            groupGateDecision = gateRunner.chooseGroup(groupFeats, groupOrder, groupAvailable)
            chosenGroup = groupGateDecision.chosen

            val spec = bundle.groupSpecs.getValue(chosenGroup)
            val expertFeats = MaskFeatureExtractor.expertFeatures(
                spec = spec,
                inputsByName = inputsByRouterName,
                channelCounts = channelCountsByInput,
                requestedTask = null,
            )
            val expertAvailable = spec.tasks.map { task -> bundle.bufferKeys[task] in windows }
            expertGateDecision = gateRunner.chooseExpert(chosenGroup, expertFeats, spec.tasks, expertAvailable)
            chosenTask = expertGateDecision.chosen
        }

        val contract = bundle.contracts.getValue(chosenTask)
        val inputWindow = inputsByRouterName.getValue(contract.inputName)
        val output = specialistRunner.run(chosenTask, inputWindow)
        val labels = bundle.labels.labelsFor(chosenTask)
        val coverage = inputWindow.overallCoverage()
        val threshold = policy.thresholdFor(chosenTask, contract.isClassification)
        val deferred = policy.shouldDefer(chosenTask, contract.isClassification, output.deferScore, coverage)

        val predictedLabel = output.probabilities?.let { probs ->
            val maxIdx = argmax(probs)
            labels.getOrNull(maxIdx)
        }

        return PredictionResult(
            group = chosenGroup,
            task = chosenTask,
            kind = contract.kind,
            labels = labels,
            probabilities = output.probabilities,
            predictedLabel = predictedLabel,
            mean = output.mean,
            std = output.std,
            targetSlots = contract.targetSlots,
            units = contract.units,
            deferScore = output.deferScore,
            deferThreshold = threshold,
            deferred = deferred,
            coverage = coverage,
            groupGate = groupGateDecision,
            expertGate = expertGateDecision,
            latencyMs = output.latencyMs,
            simulatedFallback = false,
        )
    }

    /**
     * Evaluates both the top-level free-routed MoE winner AND each available clinical group
     * (`sleep`, `state`, `trends`, `ecg`) for the dashboard:
     * - `sleep`: free-routes `E1` vs `E1eeg` via `expert_sleep.tflite`
     * - `state`: ALWAYS pins `stateTask` (`"E2"`, `"E2act"`, or `"E2cap"`) because all three
     *   share one identical input contract (`E2`) and answer different clinical questions
     * - `trends`: routes `E4` vs `E4fit` by physical unit buffer key (`"E4"` vs `"E4fit"`)
     * - `ecg`: routes `ECG12`
     */
    fun predictDashboardSuite(
        windows: Map<String, WindowTensor>,
        stateTask: String = DEFAULT_STATE_TASK,
        policy: DeferralPolicy = deferralPolicy,
    ): DashboardInferenceSuite {
        require(stateTask in STATE_TASKS) {
            "stateTask must be one of $STATE_TASKS, got '$stateTask'"
        }
        if (windows.isEmpty()) {
            return DashboardInferenceSuite(null, null, null, null, null, anyDeferred = false)
        }
        val freeRouted = predictWindow(windows = windows, policy = policy)

        fun runGroupIfAvailable(group: String): PredictionResult? {
            val spec = bundle.groupSpecs[group] ?: return null
            val hasAny = spec.tasks.any { task -> bundle.bufferKeys[task] in windows }
            if (!hasAny) return null
            return predictWindow(windows = windows, pinnedGroup = group, policy = policy)
        }

        val sleep = runGroupIfAvailable("sleep")
        val state = if (bundle.bufferKeys[stateTask] in windows) {
            predictWindow(windows = windows, pinnedTask = stateTask, policy = policy)
        } else {
            null
        }
        val trends = runGroupIfAvailable("trends")
        val ecg = runGroupIfAvailable("ecg")
        return DashboardInferenceSuite(
            freeRouted = freeRouted,
            sleep = sleep,
            state = state,
            trends = trends,
            ecg = ecg,
        )
    }

    override fun close() {
        backend.close()
    }

    companion object {
        const val DEFAULT_STATE_TASK = "E2"
        val STATE_TASKS: List<String> = listOf("E2", "E2act", "E2cap")
        fun fromBundleSource(
            source: BundleSource,
            verifyHashes: Boolean = true,
            numThreads: Int = 1,
            deferralPolicy: DeferralPolicy = DeferralPolicy(),
        ): Orchestrator {
            val loaded = ManifestLoader().load(source, verifyHashes = verifyHashes)
            val backend = AndroidLiteRtBackend(source, numThreads = numThreads)
            return Orchestrator(loaded, backend, deferralPolicy)
        }

        private fun argmax(values: FloatArray): Int {
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in values.indices) {
                if (values[i] > bestVal) {
                    bestVal = values[i]
                    bestIdx = i
                }
            }
            return bestIdx
        }
    }
}
