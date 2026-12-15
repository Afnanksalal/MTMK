package com.mtmk.deploy.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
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
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.mtmk.deploy.health.HealthConnectAvailability
import com.mtmk.deploy.health.HealthConnectRepository
import com.mtmk.deploy.health.HealthConnectSlotMap
import com.mtmk.deploy.ui.DataSourceMode
import com.mtmk.deploy.ui.MtmkUiState
import com.mtmk.deploy.ui.components.StatusPill
import com.mtmk.deploy.ui.theme.MtmkColors

@Composable
fun SourcesScreen(
    state: MtmkUiState,
    onSelectScenario: (String) -> Unit,
    onRequestHealthPermissions: () -> Unit,
    onSyncHealthConnect: () -> Unit,
) {
    LazyColumn(
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        modifier = Modifier.fillMaxSize(),
    ) {
        item {
            Text(
                text = "Data Sources",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = "Run live on-device inference from Android Health Connect or replay bundled wearable & ECG windows without hardware.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // Health Connect Live Integration Card
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "Android Health Connect",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        val (pillText, bg, fg) = when (state.healthStatus.availability) {
                            HealthConnectAvailability.AVAILABLE ->
                                Triple("SDK READY", MtmkColors.EmeraldBg, MtmkColors.EmeraldOk)
                            HealthConnectAvailability.UPDATE_REQUIRED ->
                                Triple("UPDATE NEEDED", MtmkColors.AmberBg, MtmkColors.AmberDefer)
                            HealthConnectAvailability.UNAVAILABLE ->
                                Triple("UNAVAILABLE", MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        StatusPill(text = pillText, containerColor = bg, contentColor = fg)
                    }

                    Text(
                        text = "Granted permissions: ${state.healthStatus.grantedPermissions.size} / ${HealthConnectRepository.REQUIRED_PERMISSIONS.size} " +
                            "· Skin temp API: ${if (state.healthStatus.skinTempSupported) "supported" else "optional"}",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        OutlinedButton(
                            onClick = onRequestHealthPermissions,
                            enabled = state.healthStatus.availability == HealthConnectAvailability.AVAILABLE,
                        ) {
                            Text("Grant Permissions")
                        }
                        Button(
                            onClick = onSyncHealthConnect,
                            enabled = state.healthStatus.availability == HealthConnectAvailability.AVAILABLE,
                        ) {
                            Text("Sync & Infer")
                        }
                    }

                    state.lastHealthSnapshot?.let { snap ->
                        HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))
                        Text(
                            text = "Latest 7-Day Pull (${snap.totalSampleCount} samples)",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.SemiBold,
                        )
                        for ((label, count) in snap.channelCounts()) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(label, style = MaterialTheme.typography.bodySmall)
                                Text(
                                    text = "$count",
                                    style = MaterialTheme.typography.bodySmall,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = FontWeight.SemiBold,
                                )
                            }
                        }
                    }
                }
            }
        }

        // Replay Mode Scenarios
        item {
            Text(
                text = "Replay Mode (Bundled Sample Windows)",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
        }

        state.scenarios.forEach { scenario ->
            val selected = state.sourceMode == DataSourceMode.REPLAY && state.selectedScenarioId == scenario.id
            item(key = scenario.id) {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    border = if (selected) BorderStroke(2.dp, MaterialTheme.colorScheme.primary) else null,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelectScenario(scenario.id) },
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = scenario.title,
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold,
                            )
                            StatusPill(
                                text = scenario.badge,
                                containerColor = if (selected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                                contentColor = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Text(
                            text = scenario.subtitle,
                            style = MaterialTheme.typography.bodySmall,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = scenario.description,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        // Health Connect -> MTMK Canonical Slot Mapping Table (SYNC WITH Python)
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "Health Connect -> MTMK Slot Map",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = "Synced with src/mtmk/deploy/ingest/health_connect_map.py. Consumer trends use E4fit (steps/min, fitbit_hours, degC_rel); unobserved training slots remain masked.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))
                    for (entry in HealthConnectSlotMap.MAPPED.filter { it.family == "health_connect" }) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = entry.source,
                                style = MaterialTheme.typography.bodySmall,
                                fontWeight = FontWeight.Medium,
                            )
                            Text(
                                text = "${entry.slot} (${entry.targetUnit})",
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                    }
                }
            }
        }
    }
}
