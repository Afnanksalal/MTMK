package com.mtmk.deploy.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Bedtime
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Favorite
import androidx.compose.material.icons.rounded.MonitorHeart
import androidx.compose.material.icons.rounded.ShowChart
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.mtmk.deploy.core.LabelCatalog
import com.mtmk.deploy.core.PredictionResult
import com.mtmk.deploy.core.WindowTensor
import com.mtmk.deploy.ui.BundleLoadState
import com.mtmk.deploy.ui.DataSourceMode
import com.mtmk.deploy.ui.MtmkUiState
import com.mtmk.deploy.ui.components.DeferralPill
import com.mtmk.deploy.ui.components.EcgWaveformCanvas
import com.mtmk.deploy.ui.components.ProbabilityBarRow
import com.mtmk.deploy.ui.components.StatusPill
import com.mtmk.deploy.ui.components.TrendSparklineCanvas
import com.mtmk.deploy.ui.theme.MtmkColors
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun OverviewScreen(
    state: MtmkUiState,
    onSelectScenario: (String) -> Unit,
    onSelectStateTask: (String) -> Unit,
) {
    LazyColumn(
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        modifier = Modifier.fillMaxSize(),
    ) {
        item {
            RuntimeBannerCard(state = state)
        }

        if (state.sourceMode == DataSourceMode.REPLAY && state.scenarios.isNotEmpty()) {
            item {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        text = "Replay Scenario",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        for (scenario in state.scenarios) {
                            FilterChip(
                                selected = scenario.id == state.selectedScenarioId,
                                onClick = { onSelectScenario(scenario.id) },
                                label = { Text(scenario.title, style = MaterialTheme.typography.labelMedium) },
                            )
                        }
                    }
                }
            }
        }

        if (state.isBusy) {
            item {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }
        }

        state.errorMessage?.let { err ->
            item {
                AlertBanner(
                    title = "Runtime Notice",
                    message = err,
                    containerColor = MtmkColors.CrimsonBg,
                    accentColor = MtmkColors.CrimsonAlert,
                )
            }
        }

        val suite = state.suite
        if (suite == null) {
            item {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(20.dp)) {
                        Text(
                            text = "No Active Windows",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = state.statusMessage
                                ?: "Select a Replay scenario or sync Health Connect data from the Sources tab.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
            return@LazyColumn
        }

        // Prominent Deferral Alert Banner whenever any active specialist defers
        if (suite.anyDeferred) {
            item {
                val deferredTasks = listOfNotNull(suite.sleep, suite.state, suite.trends, suite.ecg)
                    .filter { it.deferred }
                    .joinToString(", ") { "${it.task} (score ${String.format(Locale.US, "%.2f", it.deferScore)})" }
                AlertBanner(
                    title = "Deferral Flag Raised",
                    message = "Coverage-conditioned selective score fell below threshold for: $deferredTasks. " +
                        "Check sensor fit or adjust threshold in Routing.",
                    containerColor = MtmkColors.AmberBg,
                    accentColor = MtmkColors.AmberDefer,
                )
            }
        }

        // Top-level MoE Hard-Routed Winner
        suite.freeRouted?.let { winner ->
            item {
                FreeRouteSummaryCard(winner = winner)
            }
        }

        // 1. Latest Sleep Stage Card
        suite.sleep?.let { sleep ->
            item {
                SleepStageCard(result = sleep)
            }
        }

        // 2. Stress & Activity Card (always pinned task: E2 | E2act | E2cap)
        suite.state?.let { statePred ->
            item {
                StressActivityCard(
                    result = statePred,
                    selectedStateTask = state.selectedStateTask,
                    onSelectStateTask = onSelectStateTask,
                )
            }
        }

        // 3. Personal Trends Summary Card
        suite.trends?.let { trends ->
            val trendWindow = state.activeWindows["E4fit"] ?: state.activeWindows["E4"]
            item {
                TrendsSummaryCard(result = trends, window = trendWindow)
            }
        }

        // 4. ECG Normal / Abnormal Card
        suite.ecg?.let { ecg ->
            val ecgWindow = state.activeWindows["ECG12"]
            item {
                EcgScreeningCard(result = ecg, window = ecgWindow)
            }
        }

        item { Spacer(Modifier.height(12.dp)) }
    }
}

@Composable
private fun RuntimeBannerCard(state: MtmkUiState) {
    Surface(
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column {
                    Text(
                        text = "MTMK On-Device MoE",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                    val subtitle = when (val b = state.bundleState) {
                        BundleLoadState.Loading -> "Loading LiteRT deploy bundle..."
                        is BundleLoadState.Ready ->
                            "Bundle f${b.bundle.manifest.fold}_s${b.bundle.manifest.seed} · " +
                                "${b.bundle.contracts.size} specialists · ${b.bundle.verifiedFileCount} SHA-256 verified"
                        is BundleLoadState.Unavailable ->
                            "Preview mode (run scripts/copy_assets.sh to bundle .tflite)"
                    }
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f),
                    )
                }
                when (state.bundleState) {
                    is BundleLoadState.Ready -> StatusPill(
                        text = "LITERT",
                        containerColor = MtmkColors.EmeraldBg,
                        contentColor = MtmkColors.EmeraldOk,
                    )
                    is BundleLoadState.Unavailable -> StatusPill(
                        text = "PREVIEW",
                        containerColor = MtmkColors.AmberBg,
                        contentColor = MtmkColors.AmberDefer,
                    )
                    BundleLoadState.Loading -> StatusPill(
                        text = "LOADING",
                        containerColor = MaterialTheme.colorScheme.surface,
                        contentColor = MaterialTheme.colorScheme.onSurface,
                    )
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                StatusPill(
                    text = if (state.sourceMode == DataSourceMode.REPLAY) "SOURCE: REPLAY" else "SOURCE: HEALTH CONNECT",
                    containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f),
                    contentColor = MaterialTheme.colorScheme.onSurface,
                )
                StatusPill(
                    text = "${state.activeWindows.size} ACTIVE WINDOWS",
                    containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f),
                    contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun AlertBanner(
    title: String,
    message: String,
    containerColor: Color,
    accentColor: Color,
) {
    Surface(
        color = containerColor,
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier.padding(14.dp),
            verticalAlignment = Alignment.Top,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Icon(
                imageVector = Icons.Rounded.WarningAmber,
                contentDescription = null,
                tint = accentColor,
                modifier = Modifier.size(22.dp),
            )
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = accentColor,
                )
                Text(
                    text = message,
                    style = MaterialTheme.typography.bodySmall,
                    color = Color(0xFF1F2937),
                )
            }
        }
    }
}

@Composable
private fun FreeRouteSummaryCard(winner: PredictionResult) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column {
                Text(
                    text = "HARD-ROUTED PRIMARY EXPERT",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(2.dp))
                Text(
                    text = "${winner.group.uppercase(Locale.US)}  →  ${winner.task}",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Column(horizontalAlignment = Alignment.End) {
                Text(
                    text = String.format(Locale.US, "%.2f ms", winner.latencyMs),
                    style = MaterialTheme.typography.labelMedium,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.primary,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    text = String.format(Locale.US, "cov %.0f%%", winner.coverage * 100f),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun SleepStageCard(result: PredictionResult) {
    val stageRaw = result.predictedLabel ?: "unknown"
    val stageColor = when (stageRaw) {
        "deep" -> MtmkColors.SleepDeep
        "rem" -> MtmkColors.SleepRem
        "light" -> MtmkColors.SleepLight
        "wake" -> MtmkColors.SleepWake
        else -> MaterialTheme.colorScheme.primary
    }

    ClinicalCard(
        title = "Latest Sleep Stage",
        specialist = result.task,
        icon = Icons.Rounded.Bedtime,
        iconTint = stageColor,
        deferred = result.deferred,
        deferScore = result.deferScore,
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Bottom,
        ) {
            Text(
                text = LabelCatalog.displayLabel(stageRaw),
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.Bold,
                color = stageColor,
            )
            result.topProbability?.let { p ->
                Text(
                    text = String.format(Locale.US, "%.1f%% confidence", p * 100f),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        Spacer(Modifier.height(10.dp))
        val probs = result.probabilities ?: FloatArray(0)
        result.labels.forEachIndexed { idx, label ->
            val p = probs.getOrElse(idx) { 0f }
            val barColor = when (label) {
                "deep" -> MtmkColors.SleepDeep
                "rem" -> MtmkColors.SleepRem
                "light" -> MtmkColors.SleepLight
                "wake" -> MtmkColors.SleepWake
                else -> MaterialTheme.colorScheme.primary
            }
            ProbabilityBarRow(
                label = LabelCatalog.displayLabel(label),
                probability = p,
                barColor = barColor,
                highlighted = label == stageRaw,
            )
        }
        CardFooterMetrics(result)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun StressActivityCard(
    result: PredictionResult,
    selectedStateTask: String,
    onSelectStateTask: (String) -> Unit,
) {
    val labelRaw = result.predictedLabel ?: "unknown"
    val accent = when (labelRaw) {
        "stress", "moderate-vigorous" -> MtmkColors.AmberDefer
        "dynamic", "light" -> MtmkColors.TealPrimary
        else -> MtmkColors.EmeraldOk
    }
    val stateOptions = listOf(
        "E2" to "Stress (E2)",
        "E2act" to "Activity (E2act)",
        "E2cap" to "Behavior (E2cap)",
    )

    ClinicalCard(
        title = "Stress & Activity State",
        specialist = "${result.task} (pinned)",
        icon = Icons.Rounded.Bolt,
        iconTint = accent,
        deferred = result.deferred,
        deferScore = result.deferScore,
    ) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            for ((taskId, title) in stateOptions) {
                FilterChip(
                    selected = selectedStateTask == taskId,
                    onClick = { onSelectStateTask(taskId) },
                    label = { Text(title, style = MaterialTheme.typography.labelSmall) },
                )
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Bottom,
        ) {
            Text(
                text = LabelCatalog.displayLabel(labelRaw),
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.Bold,
                color = accent,
            )
            result.topProbability?.let { p ->
                Text(
                    text = String.format(Locale.US, "%.1f%%", p * 100f),
                    style = MaterialTheme.typography.labelMedium,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        Spacer(Modifier.height(10.dp))
        val probs = result.probabilities ?: FloatArray(0)
        result.labels.forEachIndexed { idx, label ->
            val p = probs.getOrElse(idx) { 0f }
            ProbabilityBarRow(
                label = LabelCatalog.displayLabel(label),
                probability = p,
                barColor = if (label == labelRaw) accent else MaterialTheme.colorScheme.outline,
                highlighted = label == labelRaw,
            )
        }
        CardFooterMetrics(result)
    }
}

@Composable
private fun TrendsSummaryCard(
    result: PredictionResult,
    window: WindowTensor?,
) {
    ClinicalCard(
        title = "Next-Day Personal Trends",
        specialist = result.task,
        icon = Icons.Rounded.ShowChart,
        iconTint = MtmkColors.TealPrimary,
        deferred = result.deferred,
        deferScore = result.deferScore,
    ) {
        val means = result.mean ?: FloatArray(0)
        val stds = result.std ?: FloatArray(0)
        val slotsToDisplay = result.targetSlots.ifEmpty { result.labels.indices.toList() }

        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            for (slotIdx in slotsToDisplay) {
                val slotName = result.labels.getOrNull(slotIdx) ?: continue
                val mean = means.getOrElse(slotIdx) { 0f }
                val std = stds.getOrElse(slotIdx) { 0f }
                val unit = LabelCatalog.displayUnit(slotName, result.units[slotName])
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = LabelCatalog.displayLabel(slotName),
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = String.format(Locale.US, "%.2f ± %.2f %s", mean, std, unit),
                        style = MaterialTheme.typography.bodyMedium,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
            }
        }

        if (window != null) {
            Spacer(Modifier.height(10.dp))
            val sparkChannel = result.targetSlots.lastOrNull() ?: (window.channels - 1)
            val sparkName = result.labels.getOrNull(sparkChannel) ?: "activity"
            Text(
                text = "7-day hourly input · ${LabelCatalog.displayLabel(sparkName)}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(4.dp))
            TrendSparklineCanvas(window = window, channelIndex = sparkChannel)
        }

        CardFooterMetrics(result)
    }
}

@Composable
private fun EcgScreeningCard(
    result: PredictionResult,
    window: WindowTensor?,
) {
    val labelRaw = result.predictedLabel ?: "normal"
    val isAbnormal = labelRaw == "abnormal"
    val accent = if (isAbnormal) MtmkColors.CrimsonAlert else MtmkColors.EmeraldOk
    val activeLeads = window?.let { countObservedChannels(it) } ?: 0

    ClinicalCard(
        title = "12-Lead ECG Screening",
        specialist = result.task,
        icon = if (isAbnormal) Icons.Rounded.MonitorHeart else Icons.Rounded.Favorite,
        iconTint = accent,
        deferred = result.deferred,
        deferScore = result.deferScore,
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = if (isAbnormal) Icons.Rounded.WarningAmber else Icons.Rounded.CheckCircle,
                    contentDescription = null,
                    tint = accent,
                    modifier = Modifier.size(26.dp),
                )
                Text(
                    text = LabelCatalog.displayLabel(labelRaw),
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold,
                    color = accent,
                )
            }
            StatusPill(
                text = "$activeLeads/12 LEADS",
                containerColor = MaterialTheme.colorScheme.surfaceVariant,
                contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        if (window != null) {
            Spacer(Modifier.height(10.dp))
            EcgWaveformCanvas(
                window = window,
                leadIndex = 1,
                traceColor = accent,
            )
        }

        Spacer(Modifier.height(8.dp))
        val probs = result.probabilities ?: FloatArray(0)
        result.labels.forEachIndexed { idx, label ->
            val p = probs.getOrElse(idx) { 0f }
            ProbabilityBarRow(
                label = LabelCatalog.displayLabel(label),
                probability = p,
                barColor = if (label == "abnormal") MtmkColors.CrimsonAlert else MtmkColors.EmeraldOk,
                highlighted = label == labelRaw,
            )
        }

        Spacer(Modifier.height(6.dp))
        Text(
            text = "Research screening label (PTB-XL superdiagnostic). Not a medical diagnosis.",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        CardFooterMetrics(result)
    }
}

@Composable
private fun ClinicalCard(
    title: String,
    specialist: String,
    icon: ImageVector,
    iconTint: Color,
    deferred: Boolean,
    deferScore: Float,
    content: @Composable () -> Unit,
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = iconTint,
                        modifier = Modifier.size(20.dp),
                    )
                    Text(
                        text = title,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
                StatusPill(
                    text = specialist,
                    containerColor = MaterialTheme.colorScheme.secondaryContainer,
                    contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
                )
            }
            Spacer(Modifier.height(8.dp))
            DeferralPill(deferred = deferred, deferScore = deferScore)
            Spacer(Modifier.height(12.dp))
            content()
        }
    }
}

@Composable
private fun CardFooterMetrics(result: PredictionResult) {
    Spacer(Modifier.height(10.dp))
    HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))
    Spacer(Modifier.height(8.dp))
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            text = String.format(Locale.US, "Coverage: %.0f%%", result.coverage * 100f),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = String.format(Locale.US, "Threshold: %.2f · %.2f ms", result.deferThreshold, result.latencyMs),
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

private fun countObservedChannels(window: WindowTensor): Int {
    var count = 0
    for (c in 0 until window.channels) {
        for (t in 0 until window.steps) {
            if (window.maskAt(t, c) > 0.5f) {
                count++
                break
            }
        }
    }
    return count
}
