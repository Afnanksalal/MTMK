package com.mtmk.deploy.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object MtmkColors {
    val TealPrimary = Color(0xFF0B7285)
    val TealContainer = Color(0xFFD8F5FA)
    val TealDarkPrimary = Color(0xFF4DD0E1)
    val TealDarkContainer = Color(0xFF0A3E48)

    val EmeraldOk = Color(0xFF0CA678)
    val EmeraldBg = Color(0xFFE6FCF5)
    val AmberDefer = Color(0xFFD97706)
    val AmberBg = Color(0xFFFFF8E1)
    val CrimsonAlert = Color(0xFFE03131)
    val CrimsonBg = Color(0xFFFFF0F0)

    val SleepDeep = Color(0xFF3B5BDB)
    val SleepRem = Color(0xFF7950F2)
    val SleepLight = Color(0xFF1C7ED6)
    val SleepWake = Color(0xFFE67700)

    val SlateSurface = Color(0xFFF6F8FA)
    val SlateCard = Color(0xFFFFFFFF)
    val SlateDarkSurface = Color(0xFF0F1419)
    val SlateDarkCard = Color(0xFF1A222B)
}

private val LightScheme = lightColorScheme(
    primary = MtmkColors.TealPrimary,
    onPrimary = Color.White,
    primaryContainer = MtmkColors.TealContainer,
    onPrimaryContainer = Color(0xFF05333C),
    secondary = Color(0xFF3B5BDB),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFEDF2FF),
    onSecondaryContainer = Color(0xFF18296B),
    background = MtmkColors.SlateSurface,
    onBackground = Color(0xFF111827),
    surface = MtmkColors.SlateCard,
    onSurface = Color(0xFF111827),
    surfaceVariant = Color(0xFFEAEEF3),
    onSurfaceVariant = Color(0xFF4B5563),
    outline = Color(0xFFD1D5DB),
    error = MtmkColors.CrimsonAlert,
)

private val DarkScheme = darkColorScheme(
    primary = MtmkColors.TealDarkPrimary,
    onPrimary = Color(0xFF00252C),
    primaryContainer = MtmkColors.TealDarkContainer,
    onPrimaryContainer = Color(0xFFC2F0F7),
    secondary = Color(0xFF91A7FF),
    onSecondary = Color(0xFF0C1A4D),
    secondaryContainer = Color(0xFF1F2A56),
    onSecondaryContainer = Color(0xFFDBE4FF),
    background = MtmkColors.SlateDarkSurface,
    onBackground = Color(0xFFF3F4F6),
    surface = MtmkColors.SlateDarkCard,
    onSurface = Color(0xFFF3F4F6),
    surfaceVariant = Color(0xFF24303D),
    onSurfaceVariant = Color(0xFF9CA3AF),
    outline = Color(0xFF374151),
    error = Color(0xFFFF6B6B),
)

@Composable
fun MtmkTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = if (darkTheme) DarkScheme else LightScheme,
        content = content,
    )
}
