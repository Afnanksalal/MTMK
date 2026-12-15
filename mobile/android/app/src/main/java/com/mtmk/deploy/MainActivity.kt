package com.mtmk.deploy

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.health.connect.client.PermissionController
import com.mtmk.deploy.health.HealthConnectRepository
import com.mtmk.deploy.ui.MainViewModel
import com.mtmk.deploy.ui.MtmkApp
import com.mtmk.deploy.ui.theme.MtmkTheme

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    private val requestHealthPermissions = registerForActivityResult(
        PermissionController.createRequestPermissionResultContract(),
    ) { granted: Set<String> ->
        viewModel.onHealthConnectPermissionsResult(granted)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MtmkTheme {
                MtmkApp(
                    viewModel = viewModel,
                    onRequestHealthPermissions = {
                        requestHealthPermissions.launch(HealthConnectRepository.REQUIRED_PERMISSIONS)
                    },
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.refreshHealthStatus()
    }
}
