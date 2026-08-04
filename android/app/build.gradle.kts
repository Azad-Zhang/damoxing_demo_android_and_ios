plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

val qnnSdkRoot = providers.environmentVariable("QNN_SDK_ROOT").orNull
val qnnHtpArch = providers.environmentVariable("QNN_HTP_ARCH").orElse("v73").get()
val generatedQnnJniLibs = layout.buildDirectory.dir("generated/qnnJniLibs")
val stageQnnRuntime by tasks.registering(Sync::class) {
    into(generatedQnnJniLibs.map { it.dir("arm64-v8a") })

    if (qnnSdkRoot != null) {
        from(fileTree("$qnnSdkRoot/lib/aarch64-android")) {
            include("libQnnSystem.so")
            include("libQnnHtp.so")
            include("libQnnHtpV${qnnHtpArch.removePrefix("v")}Stub.so")
        }
        from(fileTree("$qnnSdkRoot/lib/hexagon-$qnnHtpArch/unsigned")) {
            include("libQnnHtpV*Skel.so")
        }
    }

    doFirst {
        if (qnnSdkRoot == null) {
            logger.lifecycle(
                "QNN_SDK_ROOT is not set; building without Qualcomm QNN/HTP runtime libraries.",
            )
        } else {
            val sdkRoot = file(qnnSdkRoot)
            require(sdkRoot.isDirectory) {
                "QNN_SDK_ROOT does not point to a directory: $qnnSdkRoot"
            }
            logger.lifecycle(
                "Staging Qualcomm QNN/HTP $qnnHtpArch runtime from $qnnSdkRoot",
            )
        }
    }
}

android {
    namespace = "com.example.parakeet_int4_benchmark"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // TODO: Specify your own unique Application ID (https://developer.android.com/studio/build/application-id.html).
        applicationId = "com.example.parakeet_int4_benchmark"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        minSdk = 28
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName

        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                arguments += "-DQNN_SDK_ROOT=${qnnSdkRoot ?: ""}"
                cppFlags += listOf("-std=c++17", "-O3", "-ffast-math")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../native/qnn/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
            keepDebugSymbols += "**/libQnnHtpV*Skel.so"
            excludes += setOf(
                "**/armeabi-v7a/**",
                "**/x86_64/**",
                "**/libVkLayer_khronos_validation.so",
                "**/libcrispasr.so",
                "**/libggml*.so",
                "**/libomp.so",
            )
        }
    }

    androidResources {
        // The QNN worktree must not ship the legacy Vulkan/GGUF Android model.
        ignoreAssetsPattern = "parakeet-tdt-0.6b-v2-q3_k.gguf"
    }

    sourceSets {
        getByName("main").jniLibs.srcDir(generatedQnnJniLibs.get().asFile)
    }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}

tasks.matching {
    it.name.startsWith("merge") &&
        (it.name.endsWith("NativeLibs") || it.name.endsWith("JniLibFolders"))
}.configureEach {
    dependsOn(stageQnnRuntime)
}

tasks.withType<Copy>().configureEach {
    if (name.startsWith("copyFlutterAssets")) {
        exclude(
            "flutter_assets/assets/parakeet_tdt_q4/parakeet-tdt-0.6b-v2-q4_k.gguf",
        )
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}
