package com.mtmk.deploy.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.mtmk.deploy.core.LabelCatalog
import com.mtmk.deploy.core.MaskFeatureExtractor
import com.mtmk.deploy.core.WindowTensor
import com.mtmk.deploy.health.HealthConnectSlotMap
import com.mtmk.deploy.ui.BundleLoadState
import com.mtmk.deploy.ui.MtmkUiState
import com.mtmk.deploy.ui.components.CoverageBarRow
import com.mtmk.deploy.ui.components.EcgWaveformCanvas
import com.mtmk.deploy.ui.components.StatusPill
import com.mtmk.deploy.ui.theme.MtmkColors
import java.util.Locale

@Composable
fun SignalsScreen(state: MtmkUiState) {
    val windows = state.activeWindows
    val loadedBundle = (state.bundleState as? BundleLoadState.Ready)?.bundle

    LazyColumn(
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        modifier = Modifier.fillMaxSize(),
    ) {
        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "Observation Mask & Signals",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = "Exact coverage features fed to tiny MoE gates (values never reach the router; missing entries stay masked, never imputed).",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        if (windows.isEmpty()) {
            item {
                Card(
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = "No active windows. Load a Replay scenario or sync Health Connect data.",
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.padding(18.dp),
                    )
                }
            }
            return@LazyColumn
        }

        windows.forEach { (bufferKey, window) ->
            val slots = loadedBundle?.contracts?.get(bufferKey)?.slots
                ?: state.selectedScenario?.slotsByBufferKey?.get(bufferKey)
                ?: defaultSlotsForInput(window.inputName)

            item(key = bufferKey) {
                WindowCoverageCard(
                    bufferKey = bufferKey,
                    window = window,
                    slots = slots,
                )
            }
        }
    }
}

@Composable
private fun WindowCoverageCard(
    bufferKey: String,
    window: WindowTensor,
    slots: List<String>,
) {
    val summary = MaskFeatureExtractor.coverageSummary(window.mask, window.steps, window.channels)
    val perChannel = MaskFeatureExtractor.channelCoverage(window.mask, window.steps, window.channels)

    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column {
                    Text(
                        text = bufferKey,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                    )
                    Text(
                        text = "Tensor [1, ${window.steps}, ${window.channels}] · input ${window.inputName}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                StatusPill(
                    text = String.format(Locale.US, "%.0f%% COV", summary[0] * 100f),
                    containerColor = if (summary[0] >= 0.5f) MtmkColors.EmeraldBg else MtmkColors.AmberBg,
                    contentColor = if (summary[0] >= 0.5f) MtmkColors.EmeraldOk else MtmkColors.AmberDefer,
                )
            }

            // 4 router summary metrics matching MaskFeatureExtractor.coverageSummary
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                SummaryStatChip("Total", summary[0])
                SummaryStatChip("Step", summary[1])
                SummaryStatChip("Channels", summary[2])
                SummaryStatChip("Tail Q4", summary[3])
            }

            if (window.inputName == "ECG12") {
                Spacer(Modifier.height(4.dp))
                Text(
                    text = "Lead II preview (last 4 s @ 100 Hz)",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                EcgWaveformCanvas(window = window, leadIndex = 1, traceColor = MtmkColors.TealPrimary)
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))

            for (c in 0 until window.channels) {
                val slot = slots.getOrElse(c) { "ch_$c" }
                CoverageBarRow(
                    label = LabelCatalog.displayLabel(slot),
                    coverage = perChannel[c],
                    subtitle = slot,
                )
            }
        }
    }
}

@Composable
private fun SummaryStatChip(label: String, value: Float) {
    Column {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = String.format(Locale.US, "%.2f", value),
            style = MaterialTheme.typography.titleSmall,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold,
        )
    }
}

private fun defaultSlotsForInput(inputName: String): List<String> = when (inputName) {
    "E1" -> HealthConnectSlotMap.PROFILE_E1.slots
    "E2" -> HealthConnectSlotMap.PROFILE_E2.slots
    "E4" -> HealthConnectSlotMap.PROFILE_E4FIT.slots
    "ECG12" -> listOf("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
    else -> emptyList()
}
