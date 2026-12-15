package com.mtmk.deploy

import com.mtmk.deploy.core.DeferralPolicy
import com.mtmk.deploy.core.DeployManifest
import com.mtmk.deploy.core.ExpertContract
import com.mtmk.deploy.core.GroupSpec
import com.mtmk.deploy.core.InterpreterBackend
import com.mtmk.deploy.core.LabelCatalog
import com.mtmk.deploy.core.LoadedBundle
import com.mtmk.deploy.core.Orchestrator
import com.mtmk.deploy.core.SpecialistOutput
import com.mtmk.deploy.core.WindowTensor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class OrchestratorTest {

    private class FakeBackend(
        private val gateLogits: Map<String, FloatArray>,
        private val specialistOutputs: Map<String, SpecialistOutput>,
    ) : InterpreterBackend {
        val gateCalls = mutableListOf<String>()
        val specialistCalls = mutableListOf<String>()

        override fun runGate(relativePath: String, features: FloatArray, outputCount: Int): FloatArray {
            gateCalls += relativePath
            return gateLogits[relativePath] ?: FloatArray(outputCount)
        }

        override fun runSpecialist(
            relativePath: String,
            contract: ExpertContract,
            window: WindowTensor,
        ): SpecialistOutput {
            specialistCalls += contract.task
            return specialistOutputs.getValue(contract.task)
        }

        override fun close() = Unit
    }

    private fun testBundle(): LoadedBundle {
        val e1 = ExpertContract(
            task = "E1", inputName = "E1", kind = "cls",
            inputs = mapOf("values" to listOf(1, 120, 8), "mask" to listOf(1, 120, 8)),
            slots = listOf("rhr", "rmssd", "sdnn", "activity", "movement_var", "skin_temp", "resp_proxy", "tod_sin"),
            units = mapOf("rhr" to "registry"),
            classes = listOf("wake", "light", "deep", "rem"),
        )
        val e1eeg = ExpertContract(
            task = "E1eeg", inputName = "E1eeg", kind = "cls",
            inputs = mapOf("values" to listOf(1, 120, 8), "mask" to listOf(1, 120, 8)),
            slots = listOf("eeg_delta", "eeg_theta", "eeg_alpha", "eeg_sigma", "eeg_beta", "emg_log", "resp_proxy", "tod_sin"),
            units = mapOf("eeg_delta" to "registry"),
            classes = listOf("wake", "light", "deep", "rem"),
        )
        val e2 = ExpertContract(
            task = "E2", inputName = "E2", kind = "cls",
            inputs = mapOf("values" to listOf(1, 24, 7), "mask" to listOf(1, 24, 7)),
            slots = listOf("rmssd", "rhr", "skin_temp", "spo2", "activity", "circadian", "sleep_duration"),
            units = mapOf("rhr" to "registry"),
            classes = listOf("baseline", "stress"),
        )
        val e2act = e2.copy(task = "E2act", classes = listOf("static", "dynamic"))
        val e2cap = e2.copy(task = "E2cap", classes = listOf("sleep", "sedentary", "light", "moderate-vigorous"))
        val e4 = ExpertContract(
            task = "E4", inputName = "E4", kind = "reg",
            inputs = mapOf("values" to listOf(1, 168, 6), "mask" to listOf(1, 168, 6)),
            slots = listOf("rmssd", "rhr", "sleep_duration", "skin_temp", "circadian", "activity"),
            units = mapOf("activity" to "mims_per_min", "sleep_duration" to "algo_hours"),
            targetSlots = listOf(2, 5),
        )
        val e4fit = e4.copy(
            task = "E4fit",
            units = mapOf("activity" to "steps_per_min", "sleep_duration" to "fitbit_hours", "skin_temp" to "degC_rel"),
            targetSlots = listOf(0, 2, 3, 5),
        )
        val contracts = linkedMapOf(
            "E1" to e1, "E1eeg" to e1eeg,
            "E2" to e2, "E2act" to e2act, "E2cap" to e2cap,
            "E4" to e4, "E4fit" to e4fit,
        )
        val manifest = DeployManifest(
            version = 1,
            contractVersion = 1,
            tasks = contracts.keys.toList(),
            groupOrder = listOf("sleep", "state", "trends"),
            groups = mapOf(
                "sleep" to listOf("E1", "E1eeg"),
                "state" to listOf("E2", "E2act", "E2cap"),
                "trends" to listOf("E4", "E4fit"),
            ),
            inputOrder = listOf("E1", "E1eeg", "E2", "E4", "ECG12", null, null),
        )
        val specs = mapOf(
            "sleep" to GroupSpec("sleep", listOf("E1", "E1eeg"), listOf("E1", "E1eeg")),
            "state" to GroupSpec("state", listOf("E2", "E2act", "E2cap"), listOf("E2")),
            "trends" to GroupSpec("trends", listOf("E4", "E4fit"), listOf("E4")),
        )
        val bufferKeys = mapOf(
            "E1" to "E1", "E1eeg" to "E1eeg",
            "E2" to "E2", "E2act" to "E2", "E2cap" to "E2",
            "E4" to "E4", "E4fit" to "E4fit",
        )
        return LoadedBundle(
            manifest = manifest,
            contracts = contracts,
            labels = LabelCatalog.fromContracts(contracts),
            groupSpecs = specs,
            bufferKeys = bufferKeys,
            verifiedFileCount = 0,
            skippedOptionalOnnxCount = 0,
        )
    }

    @Test
    fun hardRoutingRunsExactlyOneSpecialistAndMasksUnavailableOptions() {
        val backend = FakeBackend(
            gateLogits = mapOf(
                // Raw logit prefers "trends" (idx 2), then "sleep" (idx 0)
                "gates/group.tflite" to floatArrayOf(1.2f, 0.5f, 9.9f),
                // Raw logit prefers "E1eeg" (idx 1), but only E1 is provided
                "gates/expert_sleep.tflite" to floatArrayOf(0.4f, 8.0f),
            ),
            specialistOutputs = mapOf(
                "E1" to SpecialistOutput(
                    task = "E1", kind = "cls",
                    probabilities = floatArrayOf(0.05f, 0.10f, 0.80f, 0.05f),
                    deferScore = 0.78f, latencyMs = 1.2,
                ),
            ),
        )

        val orch = Orchestrator(testBundle(), backend, DeferralPolicy(clsThreshold = 0.55f))
        val wE1 = WindowTensor("E1", 120, 8, FloatArray(120 * 8) { 60f }, FloatArray(120 * 8) { 1f })

        val result = orch.predictWindow(mapOf("E1" to wE1))

        assertEquals("sleep", result.group)
        assertEquals("E1", result.task)
        assertEquals("deep", result.predictedLabel)
        assertFalse(result.deferred)
        // Strict hard routing: ONLY ONE specialist ran!
        assertEquals(listOf("E1"), backend.specialistCalls)
        assertEquals(listOf("gates/group.tflite", "gates/expert_sleep.tflite"), backend.gateCalls)
    }

    @Test
    fun trendsUnitIsolationSelectsE4fitAndRejectsMixedE4Units() {
        val backend = FakeBackend(
            gateLogits = mapOf(
                // Raw logit strongly prefers E4 (idx 0), but only E4fit buffer key is provided
                "gates/expert_trends.tflite" to floatArrayOf(10.0f, -2.0f),
            ),
            specialistOutputs = mapOf(
                "E4fit" to SpecialistOutput(
                    task = "E4fit", kind = "reg",
                    mean = floatArrayOf(48f, 0f, 0.30f, -0.2f, 0.5f, 12f),
                    std = floatArrayOf(5f, 1f, 0.07f, 0.3f, 0.1f, 3f),
                    deferScore = 0.32f, // below regThreshold -> deferred!
                    latencyMs = 1.5,
                ),
            ),
        )

        val orch = Orchestrator(testBundle(), backend, DeferralPolicy(regThreshold = 0.45f))
        val wE4fit = WindowTensor("E4", 168, 6, FloatArray(168 * 6) { 1f }, FloatArray(168 * 6) { 1f })

        val res = orch.predictWindow(mapOf("E4fit" to wE4fit), pinnedGroup = "trends")
        assertEquals("E4fit", res.task)
        assertTrue(res.deferred)
        assertEquals(listOf("E4fit"), backend.specialistCalls)

        // Supplying both E4 and E4fit in one call must be rejected
        assertThrows(IllegalArgumentException::class.java) {
            orch.predictWindow(mapOf("E4" to wE4fit, "E4fit" to wE4fit), pinnedGroup = "trends")
        }
    }

    @Test
    fun dashboardSuiteAlwaysPinsStateTaskInsteadOfFreeRoutingState() {
        val backend = FakeBackend(
            gateLogits = mapOf(
                "gates/group.tflite" to floatArrayOf(1.0f, 0.2f, 0.1f),
                "gates/expert_sleep.tflite" to floatArrayOf(2.0f, -1.0f),
                // Note: expert_state.tflite is NOT called when state is pinned!
            ),
            specialistOutputs = mapOf(
                "E1" to SpecialistOutput("E1", "cls", probabilities = floatArrayOf(0.1f, 0.1f, 0.7f, 0.1f), deferScore = 0.75f, latencyMs = 1.0),
                "E2act" to SpecialistOutput("E2act", "cls", probabilities = floatArrayOf(0.2f, 0.8f), deferScore = 0.70f, latencyMs = 0.8),
            ),
        )

        val orch = Orchestrator(testBundle(), backend)
        val wE1 = WindowTensor("E1", 120, 8, FloatArray(120 * 8) { 60f }, FloatArray(120 * 8) { 1f })
        val wE2 = WindowTensor("E2", 24, 7, FloatArray(24 * 7) { 60f }, FloatArray(24 * 7) { 1f })

        val suite = orch.predictDashboardSuite(mapOf("E1" to wE1, "E2" to wE2), stateTask = "E2act")
        assertEquals("E2act", suite.state?.task)
        assertEquals("dynamic", suite.state?.predictedLabel)
        assertNull(suite.state?.expertGate)
        assertFalse(backend.gateCalls.contains("gates/expert_state.tflite"))
    }
}
