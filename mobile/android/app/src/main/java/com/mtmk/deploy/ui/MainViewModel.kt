package com.mtmk.deploy.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.mtmk.deploy.core.AssetManagerBundleSource
import com.mtmk.deploy.core.DashboardInferenceSuite
import com.mtmk.deploy.core.DeferralPolicy
import com.mtmk.deploy.core.LoadedBundle
import com.mtmk.deploy.core.Orchestrator
import com.mtmk.deploy.core.PredictionResult
import com.mtmk.deploy.core.WindowTensor
import com.mtmk.deploy.health.HealthConnectAvailability
import com.mtmk.deploy.health.HealthConnectRepository
import com.mtmk.deploy.health.HealthConnectStatus
import com.mtmk.deploy.health.HealthConnectWindowBuilder
import com.mtmk.deploy.health.HealthSamplesSnapshot
import com.mtmk.deploy.replay.FallbackDemoPredictor
import com.mtmk.deploy.replay.ReplayRepository
import com.mtmk.deploy.replay.ReplayScenario
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class DataSourceMode {
    REPLAY,
    HEALTH_CONNECT,
}

sealed interface BundleLoadState {
    data object Loading : BundleLoadState
    data class Ready(val bundle: LoadedBundle) : BundleLoadState
    data class Unavailable(val reason: String) : BundleLoadState
}

data class MtmkUiState(
    val bundleState: BundleLoadState = BundleLoadState.Loading,
    val sourceMode: DataSourceMode = DataSourceMode.REPLAY,
    val scenarios: List<ReplayScenario> = emptyList(),
    val selectedScenarioId: String? = null,
    /**
     * Pinned state specialist (`"E2"`, `"E2act"`, or `"E2cap"`).
     * All three share the identical E2 input tensor, so state inference always pins the user-selected task.
     */
    val selectedStateTask: String = Orchestrator.DEFAULT_STATE_TASK,
    val activeWindows: Map<String, WindowTensor> = emptyMap(),
    val suite: DashboardInferenceSuite? = null,
    val pinnedProbeResult: PredictionResult? = null,
    val deferralPolicy: DeferralPolicy = DeferralPolicy(),
    val healthStatus: HealthConnectStatus = HealthConnectStatus(HealthConnectAvailability.UNAVAILABLE),
    val lastHealthSnapshot: HealthSamplesSnapshot? = null,
    val isBusy: Boolean = false,
    val statusMessage: String? = null,
    val errorMessage: String? = null,
) {
    val selectedScenario: ReplayScenario?
        get() = scenarios.firstOrNull { it.id == selectedScenarioId }
}

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val replayRepo = ReplayRepository()
    private val healthRepo = HealthConnectRepository(application)

    private var orchestrator: Orchestrator? = null

    private val _uiState = MutableStateFlow(MtmkUiState())
    val uiState: StateFlow<MtmkUiState> = _uiState.asStateFlow()

    init {
        bootstrap()
    }

    private fun bootstrap() {
        viewModelScope.launch {
            _uiState.update { it.copy(isBusy = true, errorMessage = null) }

            val assets = getApplication<Application>().assets
            val bundleResult = withContext(Dispatchers.IO) {
                runCatching {
                    val source = AssetManagerBundleSource(assets, rootDir = "deploy")
                    Orchestrator.fromBundleSource(source, verifyHashes = true, numThreads = 1)
                }
            }

            val loadedScenarios = withContext(Dispatchers.IO) {
                runCatching { replayRepo.loadFromAssets(assets) }.getOrDefault(emptyList())
            }

            val hcStatus = withContext(Dispatchers.IO) {
                healthRepo.getStatus()
            }

            val bundleState = bundleResult.fold(
                onSuccess = { orch ->
                    orchestrator = orch
                    BundleLoadState.Ready(orch.bundle)
                },
                onFailure = { err ->
                    BundleLoadState.Unavailable(
                        err.message ?: "Bundle not copied to assets/deploy/ yet. Run scripts/copy_assets.sh.",
                    )
                },
            )

            val initialScenario = loadedScenarios.firstOrNull()
            _uiState.update {
                it.copy(
                    bundleState = bundleState,
                    scenarios = loadedScenarios,
                    selectedScenarioId = initialScenario?.id,
                    healthStatus = hcStatus,
                    isBusy = false,
                )
            }

            if (initialScenario != null) {
                runInferenceOnWindows(
                    windows = initialScenario.windows,
                    scenarioHint = initialScenario,
                    status = "Loaded replay scenario: ${initialScenario.title}",
                )
            }
        }
    }

    fun selectReplayScenario(scenarioId: String) {
        val scenario = _uiState.value.scenarios.firstOrNull { it.id == scenarioId } ?: return
        _uiState.update {
            it.copy(
                sourceMode = DataSourceMode.REPLAY,
                selectedScenarioId = scenario.id,
                pinnedProbeResult = null,
                errorMessage = null,
            )
        }
        viewModelScope.launch {
            runInferenceOnWindows(
                windows = scenario.windows,
                scenarioHint = scenario,
                status = "Replaying '${scenario.title}'",
            )
        }
    }

    fun switchToHealthConnect() {
        _uiState.update { it.copy(sourceMode = DataSourceMode.HEALTH_CONNECT, errorMessage = null) }
        syncHealthConnect()
    }

    fun refreshHealthStatus() {
        viewModelScope.launch {
            val status = withContext(Dispatchers.IO) { healthRepo.getStatus() }
            _uiState.update { it.copy(healthStatus = status) }
        }
    }

    fun onHealthConnectPermissionsResult(granted: Set<String>) {
        viewModelScope.launch {
            val status = withContext(Dispatchers.IO) { healthRepo.getStatus() }
            _uiState.update { it.copy(healthStatus = status) }
            if (granted.isNotEmpty()) {
                _uiState.update { it.copy(sourceMode = DataSourceMode.HEALTH_CONNECT) }
                syncHealthConnect()
            }
        }
    }

    fun syncHealthConnect() {
        viewModelScope.launch {
            _uiState.update { it.copy(isBusy = true, errorMessage = null, statusMessage = "Reading Health Connect records...") }
            val status = withContext(Dispatchers.IO) { healthRepo.getStatus() }
            if (status.availability != HealthConnectAvailability.AVAILABLE) {
                _uiState.update {
                    it.copy(
                        healthStatus = status,
                        isBusy = false,
                        statusMessage = "Health Connect unavailable on this device — use Replay Mode.",
                    )
                }
                return@launch
            }
            if (!status.hasAnyPermission) {
                _uiState.update {
                    it.copy(
                        healthStatus = status,
                        isBusy = false,
                        statusMessage = "Grant Health Connect permissions to read wearable windows.",
                    )
                }
                return@launch
            }

            val snapshotResult = withContext(Dispatchers.IO) {
                runCatching { healthRepo.readSnapshot() }
            }
            snapshotResult.fold(
                onSuccess = { snapshot ->
                    val windows = withContext(Dispatchers.Default) {
                        HealthConnectWindowBuilder.buildConsumerWindows(snapshot)
                    }
                    _uiState.update {
                        it.copy(
                            healthStatus = status,
                            lastHealthSnapshot = snapshot,
                            pinnedProbeResult = null,
                        )
                    }
                    if (windows.isEmpty()) {
                        _uiState.update {
                            it.copy(
                                activeWindows = emptyMap(),
                                suite = null,
                                isBusy = false,
                                statusMessage = "No Health Connect physiological samples found in the last 7 days (${snapshot.totalSampleCount} raw records).",
                            )
                        }
                    } else {
                        runInferenceOnWindows(
                            windows = windows,
                            scenarioHint = null,
                            status = "Synced ${snapshot.totalSampleCount} Health Connect samples -> ${windows.keys.joinToString()}",
                        )
                    }
                },
                onFailure = { err ->
                    _uiState.update {
                        it.copy(
                            healthStatus = status,
                            isBusy = false,
                            errorMessage = "Health Connect sync failed: ${err.message}",
                        )
                    }
                },
            )
        }
    }

    fun selectStateTask(task: String) {
        if (task !in Orchestrator.STATE_TASKS) return
        _uiState.update { it.copy(selectedStateTask = task) }
        val currentWindows = _uiState.value.activeWindows
        if (currentWindows.isNotEmpty()) {
            viewModelScope.launch {
                runInferenceOnWindows(
                    windows = currentWindows,
                    scenarioHint = if (_uiState.value.sourceMode == DataSourceMode.REPLAY) _uiState.value.selectedScenario else null,
                    status = "Pinned state specialist: $task",
                )
            }
        }
    }

    fun updateDeferralThresholds(clsThreshold: Float, regThreshold: Float) {
        val nextPolicy = DeferralPolicy(
            clsThreshold = clsThreshold.coerceIn(0.05f, 0.99f),
            regThreshold = regThreshold.coerceIn(0.05f, 0.99f),
        )
        _uiState.update { it.copy(deferralPolicy = nextPolicy) }
        val currentWindows = _uiState.value.activeWindows
        if (currentWindows.isNotEmpty()) {
            viewModelScope.launch {
                runInferenceOnWindows(
                    windows = currentWindows,
                    scenarioHint = if (_uiState.value.sourceMode == DataSourceMode.REPLAY) _uiState.value.selectedScenario else null,
                    status = "Updated deferral thresholds",
                )
            }
        }
    }

    fun runPinnedSpecialist(task: String) {
        val orch = orchestrator ?: return
        val windows = _uiState.value.activeWindows
        val policy = _uiState.value.deferralPolicy
        viewModelScope.launch {
            val result = withContext(Dispatchers.Default) {
                runCatching {
                    orch.predictWindow(windows = windows, pinnedTask = task, policy = policy)
                }
            }
            result.fold(
                onSuccess = { pred ->
                    _uiState.update {
                        it.copy(
                            pinnedProbeResult = pred,
                            statusMessage = "Pinned specialist $task completed in ${"%.2f".format(pred.latencyMs)} ms",
                            errorMessage = null,
                        )
                    }
                },
                onFailure = { err ->
                    _uiState.update { it.copy(errorMessage = err.message) }
                },
            )
        }
    }

    private suspend fun runInferenceOnWindows(
        windows: Map<String, WindowTensor>,
        scenarioHint: ReplayScenario?,
        status: String,
    ) {
        _uiState.update { it.copy(isBusy = true, activeWindows = windows) }
        val policy = _uiState.value.deferralPolicy
        val stateTask = _uiState.value.selectedStateTask
        val orch = orchestrator

        val suiteResult = withContext(Dispatchers.Default) {
            runCatching {
                if (orch != null) {
                    orch.predictDashboardSuite(windows = windows, stateTask = stateTask, policy = policy)
                } else {
                    FallbackDemoPredictor.predictSuite(
                        windows = windows,
                        stateTask = stateTask,
                        policy = policy,
                        scenarioHint = scenarioHint,
                    )
                }
            }
        }

        suiteResult.fold(
            onSuccess = { suite ->
                _uiState.update {
                    it.copy(
                        suite = suite,
                        isBusy = false,
                        statusMessage = status,
                        errorMessage = null,
                    )
                }
            },
            onFailure = { err ->
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "Inference failed: ${err.message}",
                    )
                }
            },
        )
    }

    override fun onCleared() {
        orchestrator?.close()
        orchestrator = null
        super.onCleared()
    }
}
