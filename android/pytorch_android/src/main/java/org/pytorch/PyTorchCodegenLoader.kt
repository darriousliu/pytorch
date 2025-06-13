package org.pytorch

import com.facebook.soloader.nativeloader.NativeLoader

object PyTorchCodegenLoader {
    fun loadNativeLibs() {
        try {
            NativeLoader.loadLibrary("torch-code-gen")
        } catch (t: Throwable) {
            // Loading the codegen lib is best-effort since it's only there for query based builds.
        }
    }
}
