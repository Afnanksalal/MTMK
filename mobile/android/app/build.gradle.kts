plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
}

android {
    namespace = "com.mtmk.deploy"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.mtmk.deploy"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        vectorDrawables {
            useSupportLibrary = true
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    // Critical for LiteRT: keep .tflite flatbuffers uncompressed so AssetFileDescriptor mmap works.
    androidResources {
        noCompress += listOf("tflite")
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.material.icons.extended)

    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)

    // LiteRT (Google AI Edge TensorFlow Lite runtime)
    implementation(libs.litert)

    // Android Health Connect client
    implementation(libs.androidx.health.connect)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)

    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    debugImplementation(libs.androidx.ui.tooling)
}

/**
 * Syncs an exported MTMK Python deploy bundle into app/src/main/assets/deploy/.
 *
 * Defaults to `<repo>/artifacts/deploy/f0_s0`.
 * Override via:
 *   ./gradlew syncDeployBundle -PmtmkFold=0 -PmtmkSeed=0
 *   ./gradlew syncDeployBundle -PmtmkBundleDir=/abs/path/to/bundle
 *   ./gradlew syncDeployBundle -PmtmkIncludeOnnx=true
 */
tasks.register<Sync>("syncDeployBundle") {
    group = "mtmk"
    description = "Copies MTMK deploy bundle (manifest, labels, gates, experts) into Android assets."

    val fold = (project.findProperty("mtmkFold") as String?) ?: "0"
    val seed = (project.findProperty("mtmkSeed") as String?) ?: "0"
    val includeOnnx = ((project.findProperty("mtmkIncludeOnnx") as String?) ?: "false").toBoolean()
    val customDir = project.findProperty("mtmkBundleDir") as String?

    val repoRoot = rootProject.projectDir.parentFile.parentFile
    val sourceDir = if (customDir != null) {
        file(customDir)
    } else {
        File(repoRoot, "artifacts/deploy/f${fold}_s${seed}")
    }
    val destDir = file("src/main/assets/deploy")

    doFirst {
        require(sourceDir.isDirectory && File(sourceDir, "manifest.json").isFile) {
            "MTMK deploy bundle not found at ${sourceDir.absolutePath}. " +
                "Export it first from the repo root with: .venv/bin/mtmk deploy-export --fold $fold --seed $seed"
        }
        logger.lifecycle("Syncing MTMK deploy bundle from ${sourceDir.absolutePath} -> ${destDir.absolutePath}")
    }

    from(sourceDir) {
        if (!includeOnnx) {
            exclude("**/*.onnx")
        }
    }
    into(destDir)
}
