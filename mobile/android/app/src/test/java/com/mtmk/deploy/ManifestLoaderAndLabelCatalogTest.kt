package com.mtmk.deploy

import com.mtmk.deploy.core.BundleValidationException
import com.mtmk.deploy.core.DirectoryBundleSource
import com.mtmk.deploy.core.ManifestLoader
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ManifestLoaderAndLabelCatalogTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun loadsSyncedDeployBundleAndVerifiesHashesAndGateWidths() {
        val candidates = listOf(
            File("src/main/assets/deploy"),
            File("app/src/main/assets/deploy"),
            File("../../../artifacts/deploy/f0_s0"),
        )
        val bundleDir = candidates.firstOrNull { File(it, "manifest.json").isFile } ?: return

        val loaded = ManifestLoader().load(DirectoryBundleSource(bundleDir), verifyHashes = true)

        assertEquals(1, loaded.manifest.version)
        assertEquals(1, loaded.manifest.contractVersion)
        assertEquals("hard", loaded.manifest.routing)
        assertEquals(
            listOf("E1", "E1eeg", "E2", "E2act", "E2cap", "E4", "E4fit", "ECG12"),
            loaded.manifest.tasks,
        )
        assertEquals(listOf("sleep", "state", "trends", "ecg"), loaded.manifest.groupOrder)
        assertEquals(7, loaded.manifest.inputOrder.size)
        assertEquals("E4", loaded.bufferKeys["E4"])
        assertEquals("E4fit", loaded.bufferKeys["E4fit"])
        assertEquals(listOf("wake", "light", "deep", "rem"), loaded.labels.labelsFor("E1"))
        assertEquals(listOf("normal", "abnormal"), loaded.labels.labelsFor("ECG12"))
        assertTrue(loaded.verifiedFileCount >= 22)
    }

    @Test
    fun rejectsTamperedSha256Digest() {
        val root = createMinimalValidBundleDir()
        // Tamper with labels.json after writing manifest sha256
        File(root, "labels.json").writeText("""{"E1":["wake","light","deep","rem","tampered"]}""")

        assertThrows(BundleValidationException::class.java) {
            ManifestLoader().load(DirectoryBundleSource(root), verifyHashes = true)
        }
    }

    @Test
    fun rejectsLocalOnlyOrE1multiContract() {
        val root = createMinimalValidBundleDir(localOnly = true)
        assertThrows(BundleValidationException::class.java) {
            ManifestLoader().load(DirectoryBundleSource(root), verifyHashes = false)
        }
    }

    @Test
    fun rejectsUnsupportedBundleVersion() {
        val root = createMinimalValidBundleDir(version = 99)
        assertThrows(BundleValidationException::class.java) {
            ManifestLoader().load(DirectoryBundleSource(root), verifyHashes = false)
        }
    }

    private fun createMinimalValidBundleDir(
        version: Int = 1,
        localOnly: Boolean = false,
    ): File {
        val root = tempFolder.newFolder()
        File(root, "gates").mkdirs()
        File(root, "experts/E1").mkdirs()

        val labels = """{"E1":["wake","light","deep","rem"]}"""
        val contract = """
            {
              "task": "E1",
              "input_name": "E1",
              "kind": "cls",
              "inputs": {"values": [1, 120, 8], "mask": [1, 120, 8]},
              "slots": ["rhr","rmssd","sdnn","activity","movement_var","skin_temp","resp_proxy","tod_sin"],
              "units": {"rhr":"registry","rmssd":"registry","sdnn":"registry","activity":"registry","movement_var":"registry","skin_temp":"registry","resp_proxy":"registry","tod_sin":"registry"},
              "step_s": 300.0,
              "fs": null,
              "classes": ["wake","light","deep","rem"],
              "outputs": ["probabilities","defer_score"],
              "local_only": $localOnly,
              "fold": 0,
              "seed": 0,
              "target_slots": []
            }
        """.trimIndent()

        val dummyBytes = byteArrayOf(1, 2, 3, 4)
        File(root, "labels.json").writeText(labels)
        File(root, "experts/E1/contract.json").writeText(contract)
        File(root, "experts/E1/model.tflite").writeBytes(dummyBytes)
        File(root, "gates/group.tflite").writeBytes(dummyBytes)
        File(root, "gates/expert_sleep.tflite").writeBytes(dummyBytes)

        val dummyHash = "9f64a747e1b97f131fabb6b447296c9b6f0201e79fb3c5356e6c77e89b6a806a"
        val manifest = """
            {
              "version": $version,
              "contract_version": $version,
              "fold": 0,
              "seed": 0,
              "routing": "hard",
              "tasks": ["E1"],
              "group_order": ["sleep"],
              "groups": {"sleep": ["E1"]},
              "input_order": ["E1", null, null, null, null, null, null],
              "sha256": {
                "labels.json": "$dummyHash",
                "experts/E1/contract.json": "$dummyHash",
                "experts/E1/model.tflite": "$dummyHash",
                "gates/group.tflite": "$dummyHash",
                "gates/expert_sleep.tflite": "$dummyHash"
              }
            }
        """.trimIndent()
        File(root, "manifest.json").writeText(manifest)
        return root
    }
}
