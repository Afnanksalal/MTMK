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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.mtmk.deploy.core.GateDecision
import com.mtmk.deploy.core.LabelCatalog
import com.mtmk.deploy.ui.BundleLoadState
import com.mtmk.deploy.ui.MtmkUiState
import com.mtmk.deploy.ui.components.DeferralPill
import com.mtmk.deploy.ui.components.StatusPill
import com.mtmk.deploy.ui.theme.MtmkColors
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun RoutingScreen(
    state: MtmkUiState,
    onUpdateThresholds: (clsThreshold: Float, regThreshold: Float) -> Unit,
    onRunPinnedTask: (String) -> Unit,
) {
    LazyColumn(
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        modifier = Modifier.fillMaxSize(),
    ) {
        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "MoE Routing & Deferral Inspector",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = "Hard-routed gate logits (only one specialist runs per window) and live selective deferral controls.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // Deferral threshold sliders
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "Deferral Threshold Policy",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = String.format(
                            Locale.US,
                            "Classification defer_score threshold: %.2f",
                            state.deferralPolicy.clsThreshold,
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                    Slider(
                        value = state.deferralPolicy.clsThreshold,
                        onValueChange = { onUpdateThresholds(it, state.deferralPolicy.regThreshold) },
                        valueRange = 0.10f..0.95f,
                    )
                    Text(
                        text = String.format(
                            Locale.US,
                            "Regression defer_score threshold: %.2f",
                            state.deferralPolicy.regThreshold,
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                    Slider(
                        value = state.deferralPolicy.regThreshold,
                        onValueChange = { onUpdateThresholds(state.deferralPolicy.clsThreshold, it) },
                        valueRange = 0.10f..0.95f,
                    )
                }
            }
        }

        // Gate trace cards
        val suite = state.suite
        val decisions = buildList {
            suite?.freeRouted?.groupGate?.let { add(it) }
            suite?.sleep?.expertGate?.let { add(it) }
            suite?.state?.expertGate?.let { add(it) }
            suite?.trends?.expertGate?.let { add(it) }
            suite?.ecg?.expertGate?.let { add(it) }
        }
        if (decisions.isNotEmpty()) {
            item {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text(
                            text = "Gate Logits & Hard Argmax",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        decisions.forEachIndexed { idx, decision ->
                            if (idx > 0) {
                                HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))
                            }
                            GateDecisionSection(decision)
                        }
                    }
                }
            }
        }

        // Pinned specialist quick probe (when real bundle is loaded)
        val loadedBundle = (state.bundleState as? BundleLoadState.Ready)?.bundle
        if (loadedBundle != null) {
            item {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text(
                            text = "Pinned Specialist Probe",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = "Tap any available specialist to run a direct pinned inference bypassing gates.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            for (task in loadedBundle.manifest.tasks) {
                                val bufferKey = loadedBundle.bufferKeys[task]
                                val enabled = bufferKey in state.activeWindows
                                AssistChip(
                                    onClick = { onRunPinnedTask(task) },
                                    enabled = enabled,
                                    label = { Text(task, fontFamily = FontFamily.Monospace) },
                                )
                            }
                        }
                        state.pinnedProbeResult?.let { probe ->
                            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = "${probe.task}: ${probe.predictedLabel?.let(LabelCatalog::displayLabel) ?: "reg"}",
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.Bold,
                                )
                                DeferralPill(deferred = probe.deferred, deferScore = probe.deferScore)
                            }
                            Text(
                                text = String.format(Locale.US, "Latency %.2f ms · Coverage %.0f%%", probe.latencyMs, probe.coverage * 100f),
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            // Manifest & LabelCatalog summary
            item {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = "Verified Deploy Manifest",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        val m = loadedBundle.manifest
                        Text(
                            text = "version=${m.version} · contract=${m.contractVersion} · routing=${m.routing} · fold=${m.fold} · seed=${m.seed}",
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                        Text(
                            text = "SHA-256 verified: ${loadedBundle.verifiedFileCount} files " +
                                "(skipped ${loadedBundle.skippedOptionalOnnxCount} optional .onnx twins)",
                            style = MaterialTheme.typography.bodySmall,
                            color = MtmkColors.EmeraldOk,
                        )
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = "LabelCatalog",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.SemiBold,
                        )
                        for ((task, labels) in loadedBundle.labels.asMap()) {
                            Text(
                                text = "$task -> ${labels.joinToString(", ")}",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun GateDecisionSection(decision: GateDecision) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = decision.gateName,
                style = MaterialTheme.typography.labelLarge,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
            )
            StatusPill(
                text = "WINNER: ${decision.chosen}",
                containerColor = MaterialTheme.colorScheme.primaryContainer,
                contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
            )
        }
        decision.candidates.forEachIndexed { i, name ->
            val avail = decision.available.getOrElse(i) { false }
            val logit = decision.logits.getOrElse(i) { Float.NaN }
            val isWinner = i == decision.chosenIndex
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = if (isWinner) "▶ $name" else "   $name",
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = if (isWinner) FontWeight.Bold else FontWeight.Normal,
                    color = if (avail) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f),
                )
                Text(
                    text = if (avail) String.format(Locale.US, "%+.3f", logit) else "masked (-∞)",
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                    color = if (isWinner) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}
