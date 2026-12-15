package com.mtmk.deploy.core

import android.content.res.AssetManager
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.security.MessageDigest

/**
 * Abstract read-only bundle storage so ManifestLoader and LiteRT runners work identically
 * against Android `assets/deploy/` at runtime and local directories in JVM unit tests.
 */
interface BundleSource {
    fun exists(relativePath: String): Boolean
    fun readText(relativePath: String): String
    fun readBytes(relativePath: String): ByteArray
    fun loadModelBuffer(relativePath: String): ByteBuffer
}

class AssetManagerBundleSource(
    private val assets: AssetManager,
    private val rootDir: String = "deploy",
) : BundleSource {

    private fun assetPath(relativePath: String): String {
        val clean = sanitizeRelativePath(relativePath)
        return if (rootDir.isEmpty()) clean else "$rootDir/$clean"
    }

    override fun exists(relativePath: String): Boolean = try {
        assets.open(assetPath(relativePath)).use { true }
    } catch (_: IOException) {
        false
    }

    override fun readText(relativePath: String): String =
        assets.open(assetPath(relativePath)).bufferedReader(Charsets.UTF_8).use { it.readText() }

    override fun readBytes(relativePath: String): ByteArray =
        assets.open(assetPath(relativePath)).use { it.readBytes() }

    override fun loadModelBuffer(relativePath: String): ByteBuffer {
        val path = assetPath(relativePath)
        return try {
            // Fast path: zero-copy mmap when .tflite is uncompressed (androidResources.noCompress)
            assets.openFd(path).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { channel ->
                    channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        } catch (_: IOException) {
            // Fallback: copy into a direct native-order ByteBuffer if asset was compressed
            val bytes = readBytes(relativePath)
            ByteBuffer.allocateDirect(bytes.size)
                .order(ByteOrder.nativeOrder())
                .apply {
                    put(bytes)
                    rewind()
                }
        }
    }
}

class DirectoryBundleSource(
    private val root: File,
) : BundleSource {

    private val canonicalRoot: File = root.canonicalFile

    private fun resolveFile(relativePath: String): File {
        val clean = sanitizeRelativePath(relativePath)
        val target = File(canonicalRoot, clean).canonicalFile
        require(target.path.startsWith(canonicalRoot.path + File.separator) || target == canonicalRoot) {
            "Path escapes bundle root: $relativePath"
        }
        return target
    }

    override fun exists(relativePath: String): Boolean = resolveFile(relativePath).isFile

    override fun readText(relativePath: String): String =
        resolveFile(relativePath).readText(Charsets.UTF_8)

    override fun readBytes(relativePath: String): ByteArray =
        resolveFile(relativePath).readBytes()

    override fun loadModelBuffer(relativePath: String): ByteBuffer {
        val file = resolveFile(relativePath)
        return FileInputStream(file).channel.use { channel ->
            channel.map(FileChannel.MapMode.READ_ONLY, 0, file.length())
        }
    }
}

internal fun sanitizeRelativePath(relativePath: String): String {
    val normalized = relativePath.replace('\\', '/').trimStart('/')
    require(normalized.isNotEmpty() && !normalized.split('/').any { it == ".." || it.isEmpty() }) {
        "Invalid bundle relative path: $relativePath"
    }
    return normalized
}

internal fun sha256Hex(bytes: ByteArray): String {
    val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
    val chars = CharArray(digest.size * 2)
    val hex = "0123456789abcdef"
    for (i in digest.indices) {
        val v = digest[i].toInt() and 0xFF
        chars[i * 2] = hex[v ushr 4]
        chars[i * 2 + 1] = hex[v and 0x0F]
    }
    return String(chars)
}
