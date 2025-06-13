package org.pytorch

import android.content.res.AssetManager
import com.facebook.jni.annotations.DoNotStrip
import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.SystemDelegate

object PyTorchAndroid {
    init {
        if (!NativeLoader.isInitialized()) {
            NativeLoader.init(SystemDelegate())
        }
        NativeLoader.loadLibrary("pytorch_jni_lite")
        PyTorchCodegenLoader.loadNativeLibs()
    }

    /**
     * Attention: This is not recommended way of loading production modules, as prepackaged assets
     * increase apk size etc. For production usage consider using loading from file on the disk [ ][Module.load].
     *
     *
     * This method is meant to use in tests and demos.
     */
    fun loadModuleFromAsset(
        assetManager: AssetManager, assetName: String, device: Device
    ): Module {
        return Module(NativePeer(assetName, assetManager, device))
    }

    fun loadModuleFromAsset(
        assetManager: AssetManager, assetName: String
    ): Module {
        return Module(NativePeer(assetName, assetManager, Device.CPU))
    }

    /**
     * Globally sets the number of threads used on native side. Attention: Has global effect, all
     * modules use one thread pool with specified number of threads.
     *
     * @param numThreads number of threads, must be positive number.
     */
    fun setNumThreads(numThreads: Int) {
        require(numThreads >= 1) { "Number of threads cannot be less than 1" }

        nativeSetNumThreads(numThreads)
    }

    @DoNotStrip
    @JvmStatic
    private external fun nativeSetNumThreads(numThreads: Int)
}
