package com.mtmk.deploy.core

import kotlinx.serialization.json.Json

class BundleValidationException(message: String, cause: Throwable? = null) : RuntimeException(message, cause)

/**
 * Loads and cryptographically validates an MTMK deploy bundle exported by
 * `mtmk deploy-export` (`artifacts/deploy/f{fold}_s{seed}/` -> `assets/deploy/`).
 *
 * Mirrors the exact verification rules in `src/mtmk/deploy/runtime.py`:
 * - `version == 1` and `contract_version == 1`
 * - `routing == "hard"` and `groups.keys == group_order`
 * - All required `.json` and `.tflite` files exist and match `manifest.sha256`
 *   (optional `.onnx` server/desktop twins omitted from Android APKs are skipped if absent,
 *    and still verified if present)
 * - Rejects `local_only == true` or `E1multi` (D34/D37)
 * - Confirms `labels.json` matches every specialist `contract.json`
 * - Computes `bufferKeys` so `E4` (NHANES units) and `E4fit` (Fitbit/Health Connect units)
 *   stay isolated despite sharing router input name `"E4"`.
 */
class ManifestLoader(
    private val json: Json = DefaultJson,
) {
    fun load(
        source: BundleSource,
        verifyHashes: Boolean = true,
        requireOnnxTwins: Boolean = false,
    ): LoadedBundle {
        if (!source.exists("manifest.json")) {
            throw BundleValidationException("Deploy bundle missing manifest.json")
        }

        val manifest = try {
            json.decodeFromString<DeployManifest>(source.readText("manifest.json"))
        } catch (e: Exception) {
            throw BundleValidationException("Failed to parse manifest.json: ${e.message}", e)
        }

        if (manifest.version != DEPLOY_BUNDLE_VERSION || manifest.contractVersion != DEPLOY_BUNDLE_VERSION) {
            throw BundleValidationException(
                "Unsupported bundle version=${manifest.version}, contract_version=${manifest.contractVersion} " +
                    "(expected $DEPLOY_BUNDLE_VERSION)",
            )
        }
        if (manifest.routing != "hard") {
            throw BundleValidationException("Unsupported routing mode '${manifest.routing}'; expected 'hard'")
        }
        if (manifest.groups.keys != manifest.groupOrder.toSet()) {
            throw BundleValidationException(
                "Manifest group_order ${manifest.groupOrder} does not match groups keys ${manifest.groups.keys}",
            )
        }

        // Check expected file entries in sha256 table
        val requiredFiles = buildSet {
            add("labels.json")
            for (task in manifest.tasks) {
                add("experts/$task/contract.json")
                add("experts/$task/model.tflite")
            }
            add("gates/group.tflite")
            for (group in manifest.groupOrder) {
                add("gates/expert_$group.tflite")
            }
        }

        var verifiedCount = 0
        var skippedOnnxCount = 0

        if (verifyHashes) {
            val missingHashEntries = requiredFiles - manifest.sha256.keys
            if (missingHashEntries.isNotEmpty()) {
                throw BundleValidationException("Manifest sha256 missing entries for: $missingHashEntries")
            }
            for ((relPath, expectedDigest) in manifest.sha256) {
                val clean = try {
                    sanitizeRelativePath(relPath)
                } catch (e: IllegalArgumentException) {
                    throw BundleValidationException("Invalid path in manifest sha256: $relPath", e)
                }
                val isOptionalOnnx = clean.endsWith(".onnx") && !requireOnnxTwins
                if (!source.exists(clean)) {
                    if (isOptionalOnnx) {
                        skippedOnnxCount++
                        continue
                    }
                    throw BundleValidationException("Missing bundle file listed in manifest: $clean")
                }
                val actualDigest = sha256Hex(source.readBytes(clean))
                if (!actualDigest.equals(expectedDigest, ignoreCase = true)) {
                    throw BundleValidationException(
                        "SHA-256 mismatch for $clean: expected $expectedDigest, got $actualDigest",
                    )
                }
                verifiedCount++
            }
        }

        // Load and validate every specialist contract
        val contracts = LinkedHashMap<String, ExpertContract>()
        for (task in manifest.tasks) {
            val contractPath = "experts/$task/contract.json"
            if (!source.exists(contractPath)) {
                throw BundleValidationException("Missing contract for task $task at $contractPath")
            }
            val contract = try {
                json.decodeFromString<ExpertContract>(source.readText(contractPath))
            } catch (e: Exception) {
                throw BundleValidationException("Failed to parse $contractPath: ${e.message}", e)
            }
            if (contract.task != task || contract.localOnly || task == "E1multi") {
                throw BundleValidationException("Invalid deployment contract for task $task (local_only=${contract.localOnly})")
            }
            manifest.contracts[task]?.let { summary ->
                validateContractMatchesManifest(task, contract, summary)
            }
            contracts[task] = contract
        }

        // Resolve buffer keys: tasks sharing input_name with different physical units get distinct keys (e.g. E4 vs E4fit)
        val bufferKeys = LinkedHashMap<String, String>()
        for ((task, contract) in contracts) {
            val primarySummary = manifest.contracts[contract.inputName]
            val primaryUnits = primarySummary?.units ?: contracts[contract.inputName]?.units
            val key = if (primaryUnits == null || contract.units == primaryUnits) {
                contract.inputName
            } else {
                task
            }
            bufferKeys[task] = key
        }

        // Load labels.json and assert exact parity with contracts
        if (!source.exists("labels.json")) {
            throw BundleValidationException("Deploy bundle missing labels.json")
        }
        val rawLabels = try {
            json.decodeFromString<Map<String, List<String>>>(source.readText("labels.json"))
        } catch (e: Exception) {
            throw BundleValidationException("Failed to parse labels.json: ${e.message}", e)
        }
        val labelsFromFile = LabelCatalog(rawLabels)
        val labelsFromContracts = LabelCatalog.fromContracts(contracts)
        if (labelsFromFile != labelsFromContracts) {
            throw BundleValidationException(
                "labels.json does not match specialist contracts: file=$labelsFromFile vs contracts=$labelsFromContracts",
            )
        }

        // Build ordered GroupSpec table and verify feature widths against manifest.parity.gates.*.width
        val groupSpecs = LinkedHashMap<String, GroupSpec>()
        val channelCounts = buildMap {
            for (c in contracts.values) {
                putIfAbsent(c.inputName, c.channels)
            }
        }
        val parityGates = manifest.parity?.gates.orEmpty()
        parityGates["group"]?.let { gp ->
            val actual = MaskFeatureExtractor.groupFeatureDim(manifest.inputOrder)
            if (actual != gp.width) {
                throw BundleValidationException(
                    "Group gate feature width mismatch: extractor produces $actual, manifest expects ${gp.width}",
                )
            }
        }
        for (group in manifest.groupOrder) {
            val tasks = manifest.groups[group]
                ?: throw BundleValidationException("Missing tasks for group '$group'")
            val inputs = tasks.map { t ->
                contracts[t]?.inputName
                    ?: throw BundleValidationException("Group '$group' references unknown task '$t'")
            }.distinct()
            val spec = GroupSpec(name = group, tasks = tasks, inputs = inputs)
            parityGates["expert_$group"]?.let { gp ->
                val actual = MaskFeatureExtractor.expertFeatureDim(spec, channelCounts)
                if (actual != gp.width) {
                    throw BundleValidationException(
                        "Gate expert_$group feature width mismatch: extractor produces $actual, manifest expects ${gp.width}",
                    )
                }
            }
            groupSpecs[group] = spec
        }

        return LoadedBundle(
            manifest = manifest,
            contracts = contracts,
            labels = labelsFromContracts,
            groupSpecs = groupSpecs,
            bufferKeys = bufferKeys,
            verifiedFileCount = verifiedCount,
            skippedOptionalOnnxCount = skippedOnnxCount,
        )
    }

    private fun validateContractMatchesManifest(
        task: String,
        contract: ExpertContract,
        summary: ManifestContractSummary,
    ) {
        if (contract.inputName != summary.inputName ||
            contract.inputs != summary.inputs ||
            contract.slots != summary.slots ||
            contract.units != summary.units ||
            contract.stepS != summary.stepS ||
            contract.fs != summary.fs ||
            contract.kind != summary.kind ||
            contract.outputs != summary.outputs ||
            contract.targetSlots != summary.targetSlots
        ) {
            throw BundleValidationException("Manifest contract summary differs from experts/$task/contract.json")
        }
    }

    companion object {
        val DefaultJson: Json = Json {
            ignoreUnknownKeys = true
            isLenient = false
        }
    }
}
