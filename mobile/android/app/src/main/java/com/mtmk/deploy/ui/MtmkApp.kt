package com.mtmk.deploy.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AccountTree
import androidx.compose.material.icons.rounded.Dashboard
import androidx.compose.material.icons.rounded.MonitorHeart
import androidx.compose.material.icons.rounded.Sensors
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.mtmk.deploy.ui.screens.OverviewScreen
import com.mtmk.deploy.ui.screens.RoutingScreen
import com.mtmk.deploy.ui.screens.SignalsScreen
import com.mtmk.deploy.ui.screens.SourcesScreen

private enum class AppTab(val label: String, val icon: ImageVector) {
    OVERVIEW("Overview", Icons.Rounded.Dashboard),
    SIGNALS("Signals", Icons.Rounded.MonitorHeart),
    ROUTING("Routing", Icons.Rounded.AccountTree),
    SOURCES("Sources", Icons.Rounded.Sensors),
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MtmkApp(
    viewModel: MainViewModel,
    onRequestHealthPermissions: () -> Unit,
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    var activeTab by rememberSaveable { mutableStateOf(AppTab.OVERVIEW) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = when (activeTab) {
                            AppTab.OVERVIEW -> "MTMK On-Device"
                            AppTab.SIGNALS -> "Signals & Masks"
                            AppTab.ROUTING -> "MoE Routing"
                            AppTab.SOURCES -> "Data Sources"
                        },
                        fontWeight = FontWeight.Bold,
                    )
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                ),
            )
        },
        bottomBar = {
            NavigationBar {
                AppTab.entries.forEach { tab ->
                    NavigationBarItem(
                        selected = activeTab == tab,
                        onClick = { activeTab = tab },
                        icon = { Icon(tab.icon, contentDescription = tab.label) },
                        label = { Text(tab.label) },
                    )
                }
            }
        },
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            when (activeTab) {
                AppTab.OVERVIEW -> OverviewScreen(
                    state = state,
                    onSelectScenario = viewModel::selectReplayScenario,
                    onSelectStateTask = viewModel::selectStateTask,
                )
                AppTab.SIGNALS -> SignalsScreen(state = state)
                AppTab.ROUTING -> RoutingScreen(
                    state = state,
                    onUpdateThresholds = viewModel::updateDeferralThresholds,
                    onRunPinnedTask = viewModel::runPinnedSpecialist,
                )
                AppTab.SOURCES -> SourcesScreen(
                    state = state,
                    onSelectScenario = { id ->
                        viewModel.selectReplayScenario(id)
                        activeTab = AppTab.OVERVIEW
                    },
                    onRequestHealthPermissions = onRequestHealthPermissions,
                    onSyncHealthConnect = {
                        viewModel.switchToHealthConnect()
                        activeTab = AppTab.OVERVIEW
                    },
                )
            }
        }
    }
}
