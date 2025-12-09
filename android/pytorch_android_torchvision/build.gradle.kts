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
    namespace = "pytorch.android.torchvision" // 必须指定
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
            debugSymbolLevel = "NONE"
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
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
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    implementation(project(":pytorch_android"))
    implementation(libs.soLoader.nativeloader)
}

tasks.register<Jar>("sourcesJar") {
    from(android.sourceSets["main"].java.srcDirs)
    archiveClassifier.set("sources")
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

artifacts.add("archives", tasks.named("sourcesJar"))

publishing {
    publications {
        create<MavenPublication>("release") {
            groupId = "org.pytorch"
            artifactId = "pytorch_android_torchvision_lite"
            version = "2.9.1"
            afterEvaluate {
                from(components["release"])
            }
        }
    }
}
