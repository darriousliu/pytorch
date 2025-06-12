@file:Suppress("UnstableApiUsage")

pluginManagement {
    repositories {
        gradlePluginPortal()
        google()
        mavenCentral()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

include(":app", ":pytorch_android", ":pytorch_android_torchvision", ":test_app")

project(":pytorch_android_torchvision").projectDir = file("pytorch_android_torchvision")

//project(":pytorch_host").projectDir = file("pytorch_android/host")
