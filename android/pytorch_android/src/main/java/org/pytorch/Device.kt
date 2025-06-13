package org.pytorch

enum class Device(@JvmField val jniCode: Int) {
    // Must be in sync with kDeviceCPU, kDeviceVulkan in
    // pytorch_android/src/main/cpp/pytorch_jni_lite.cpp
    CPU(1),
    VULKAN(2),
}
