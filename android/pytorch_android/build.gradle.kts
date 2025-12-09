import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.android)
    `maven-publish`
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_11)
    }
}

android {
    namespace = "org.pytorch" // 新增，必须指定
    compileSdk = libs.versions.compileSdk.get().toInt()
    ndkVersion = "28.1.13356709"

    publishing {
        singleVariant("release") {
            withSourcesJar()
            withJavadocJar()
        }
    }

    defaultConfig {
        minSdk = libs.versions.minSdk.get().toInt()
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            abiFilters.addAll(listOf("armeabi-v7a", "arm64-v8a", "x86", "x86_64"))
        }
        externalNativeBuild {
            cmake {
                // 这里的 arguments 需要用 set() 或 addAll()
                val buildFull = false
                arguments.addAll(
                    listOfNotNull(
                        "-DANDROID_STL=c++_shared",
                        if (buildFull) "-DBUILD_LITE_INTERPRETER=OFF" else null,
                        "-DUSE_LITE_INTERPRETER_PROFILER=OFF"
                    )
                )
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
//            isDebuggable = true
        }
        release {
            isMinifyEnabled = false
        }
    }

    sourceSets {
        getByName("main") {
            java.srcDirs("src/main/java")
            manifest.srcFile("src/main/AndroidManifest.xml")
            jniLibs.srcDirs("src/main/jniLibs")
            // exclude 需要在 tasks 里处理，见下文
        }
    }

    externalNativeBuild {
        cmake {
            path = file("CMakeLists.txt")
        }
    }

    packaging {
        resources {
            excludes += setOf("META-INF/DEPENDENCIES", "META-INF/LICENSE")
        }
        // doNotStrip 需要用 packaging.jniLibs.keepDebugSymbols
        jniLibs {
            if (project.findProperty("nativeLibsDoNotStrip") == "true") {
                keepDebugSymbols.add("**/*.so")
            }
        }
    }

    testOptions {
        unitTests.isIncludeAndroidResources = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    implementation(libs.fbjni.java.only)
    implementation(libs.soLoader.nativeloader)
    implementation(libs.core.ktx)

//    testImplementation(libs.junit)
//    testImplementation("androidx.test:core:1.2.0")
//
//    androidTestImplementation(libs.junit)
//    androidTestImplementation("androidx.test:core:1.2.0")
//    androidTestImplementation("androidx.test.ext:junit:1.1.1")
//    androidTestImplementation("androidx.test:rules:1.2.0")
//    androidTestImplementation("androidx.test:runner:1.2.0")
}

afterEvaluate {
    tasks.register<Jar>("headersJar") {
        archiveClassifier.set("headers")
        from("$rootDir/cxx/") {
            include("**/*.h")
        }
    }
    artifacts.add("archives", tasks.named("headersJar"))
}

tasks.register<Jar>("sourcesJar") {
    from(android.sourceSets["main"].java.srcDirs)
    archiveClassifier.set("sources")
}

fun getLibtorchHeadersDir(): File {
    val abi = System.getenv("ABI_FILTERS")?.split(",")?.getOrNull(0) ?: "armeabi-v7a"
    return rootDir.resolve("pytorch_android/src/main/cpp/libtorch_include/$abi")
}

val addHeadersToAar by tasks.registering(Zip::class) {
    group = "build"
    description = "Add headers to AAR"
    val aarFile = layout.buildDirectory.file("outputs/aar/${project.name}-release.aar")
    val headersDir = getLibtorchHeadersDir()

    // 解压原AAR到临时目录
    from(zipTree(aarFile)) {
        into("")
    }
    // 添加headers目录
    from(headersDir) {
        into("headers")
    }
    destinationDirectory.set(layout.buildDirectory.dir("outputs/aar"))
    archiveFileName.set("${project.name}-release-with-headers.aar")
    dependsOn("bundleReleaseAar")
}

afterEvaluate {
    tasks.named("bundleReleaseAar").configure {
        finalizedBy(addHeadersToAar)
    }
}

artifacts.add("archives", tasks.named("sourcesJar"))

publishing {
    publications {
        create<MavenPublication>("release") {
            groupId = "org.pytorch"
            artifactId = "pytorch_android_lite"
            version = "2.9.1"
            artifact(addHeadersToAar)
            afterEvaluate {
                from(components.getByName("release"))
            }
        }
    }
}
