package com.mtmk.deploy.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.mtmk.deploy.core.WindowTensor
import com.mtmk.deploy.ui.theme.MtmkColors
import java.util.Locale

@Composable
fun StatusPill(
    text: String,
    containerColor: Color,
    contentColor: Color,
    modifier: Modifier = Modifier,
) {
    Surface(
        color = containerColor,
        contentColor = contentColor,
        shape = RoundedCornerShape(999.dp),
        modifier = modifier,
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
        )
    }
}

@Composable
fun DeferralPill(
    deferred: Boolean,
    deferScore: Float,
    modifier: Modifier = Modifier,
) {
    val scoreText = String.format(Locale.US, "%.2f", deferScore)
    if (deferred) {
        StatusPill(
            text = "DEFERRED · score $scoreText",
            containerColor = MtmkColors.AmberBg,
            contentColor = MtmkColors.AmberDefer,
            modifier = modifier,
        )
    } else {
        StatusPill(
            text = "CONFIDENT · $scoreText",
            containerColor = MtmkColors.EmeraldBg,
            contentColor = MtmkColors.EmeraldOk,
            modifier = modifier,
        )
    }
}

@Composable
fun ProbabilityBarRow(
    label: String,
    probability: Float,
    barColor: Color,
    highlighted: Boolean = false,
) {
    val pct = (probability.coerceIn(0f, 1f) * 100f)
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 3.dp),
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            fontWeight = if (highlighted) FontWeight.Bold else FontWeight.Normal,
            color = if (highlighted) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(116.dp),
        )
        LinearProgressIndicator(
            progress = { probability.coerceIn(0f, 1f) },
            color = barColor,
            trackColor = MaterialTheme.colorScheme.surfaceVariant,
            modifier = Modifier
                .weight(1f)
                .height(8.dp)
                .clip(RoundedCornerShape(4.dp)),
        )
        Spacer(Modifier.width(10.dp))
        Text(
            text = String.format(Locale.US, "%4.1f%%", pct),
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
            fontWeight = if (highlighted) FontWeight.Bold else FontWeight.Normal,
            modifier = Modifier.width(46.dp),
        )
    }
}

@Composable
fun CoverageBarRow(
    label: String,
    coverage: Float,
    subtitle: String? = null,
) {
    val clamped = coverage.coerceIn(0f, 1f)
    val color = when {
        clamped >= 0.75f -> MtmkColors.EmeraldOk
        clamped >= 0.35f -> MtmkColors.AmberDefer
        else -> MtmkColors.CrimsonAlert
    }
    Column(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = label,
                    style = MaterialTheme.typography.bodySmall,
                    fontWeight = FontWeight.Medium,
                )
                if (subtitle != null) {
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            Text(
                text = String.format(Locale.US, "%.0f%%", clamped * 100f),
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
                color = color,
                fontWeight = FontWeight.SemiBold,
            )
        }
        Spacer(Modifier.height(3.dp))
        LinearProgressIndicator(
            progress = { clamped },
            color = color,
            trackColor = MaterialTheme.colorScheme.surfaceVariant,
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(3.dp)),
        )
    }
}

/**
 * Renders a crisp ECG Lead waveform directly from an `ECG12` [WindowTensor].
 * Missing samples (`mask <= 0.5`) visibly break the trace rather than interpolating.
 */
@Composable
fun EcgWaveformCanvas(
    window: WindowTensor,
    leadIndex: Int = 1, // Lead II
    traceColor: Color = MtmkColors.EmeraldOk,
    modifier: Modifier = Modifier
        .fillMaxWidth()
        .height(92.dp),
) {
    val gridColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f)
    val bgColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(bgColor),
    ) {
        Canvas(modifier = Modifier.matchParentSize().padding(6.dp)) {
            val w = size.width
            val h = size.height
            // Subtle clinical ECG grid
            val cols = 12
            val rows = 4
            for (i in 1 until cols) {
                val x = w * i / cols
                drawLine(gridColor, Offset(x, 0f), Offset(x, h), strokeWidth = 1f)
            }
            for (j in 1 until rows) {
                val y = h * j / rows
                drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1f)
            }

            // Show the most recent 4 seconds (400 samples at 100 Hz) for crisp beat morphology
            val sliceCount = minOf(400, window.steps)
            val startStep = window.steps - sliceCount
            val ch = leadIndex.coerceIn(0, window.channels - 1)

            var minVal = -0.8f
            var maxVal = 1.6f
            for (i in 0 until sliceCount) {
                val step = startStep + i
                if (window.maskAt(step, ch) > 0.5f) {
                    val v = window.valueAt(step, ch)
                    if (v < minVal) minVal = v
                    if (v > maxVal) maxVal = v
                }
            }
            val span = (maxVal - minVal).coerceAtLeast(0.5f)

            val path = Path()
            var penDown = false
            for (i in 0 until sliceCount) {
                val step = startStep + i
                if (window.maskAt(step, ch) > 0.5f) {
                    val x = (i.toFloat() / (sliceCount - 1).coerceAtLeast(1)) * w
                    val normY = (window.valueAt(step, ch) - minVal) / span
                    val y = h - normY * h
                    if (!penDown) {
                        path.moveTo(x, y)
                        penDown = true
                    } else {
                        path.lineTo(x, y)
                    }
                } else {
                    penDown = false
                }
            }
            drawPath(
                path = path,
                color = traceColor,
                style = Stroke(width = 2.4f, cap = StrokeCap.Round, join = StrokeJoin.Round),
            )
        }
    }
}

/**
 * Renders a 7-day hourly channel sparkline directly from an `E4fit` or `E4` [WindowTensor].
 * Unobserved hours break the line so missingness stays transparent.
 */
@Composable
fun TrendSparklineCanvas(
    window: WindowTensor,
    channelIndex: Int,
    lineColor: Color = MtmkColors.TealPrimary,
    modifier: Modifier = Modifier
        .fillMaxWidth()
        .height(68.dp),
) {
    val bgColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)
    val guideColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f)

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(bgColor),
    ) {
        Canvas(modifier = Modifier.matchParentSize().padding(8.dp)) {
            val w = size.width
            val h = size.height
            val ch = channelIndex.coerceIn(0, window.channels - 1)

            // Day dividers (7 days = 168h)
            for (d in 1 until 7) {
                val x = w * d / 7f
                drawLine(guideColor, Offset(x, 0f), Offset(x, h), strokeWidth = 1f)
            }

            var lo = Float.POSITIVE_INFINITY
            var hi = Float.NEGATIVE_INFINITY
            for (t in 0 until window.steps) {
                if (window.maskAt(t, ch) > 0.5f) {
                    val v = window.valueAt(t, ch)
                    if (v < lo) lo = v
                    if (v > hi) hi = v
                }
            }
            if (!lo.isFinite() || !hi.isFinite()) return@Canvas
            val span = (hi - lo).coerceAtLeast(1e-3f)

            val path = Path()
            var penDown = false
            for (t in 0 until window.steps) {
                if (window.maskAt(t, ch) > 0.5f) {
                    val x = (t.toFloat() / (window.steps - 1).coerceAtLeast(1)) * w
                    val y = h - ((window.valueAt(t, ch) - lo) / span) * h
                    if (!penDown) {
                        path.moveTo(x, y)
                        penDown = true
                    } else {
                        path.lineTo(x, y)
                    }
                } else {
                    penDown = false
                }
            }
            drawPath(
                path = path,
                color = lineColor,
                style = Stroke(width = 2.6f, cap = StrokeCap.Round, join = StrokeJoin.Round),
            )
        }
    }
}
