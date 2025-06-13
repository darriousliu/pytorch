package org.pytorch

import com.facebook.jni.HybridData
import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.SystemDelegate

internal class LiteNativePeer : INativePeer {
    private val mHybridData: HybridData

    constructor(
        moduleAbsolutePath: String,
        extraFiles: MutableMap<String, String>?,
        device: Device
    ) {
        mHybridData = initHybrid(moduleAbsolutePath, extraFiles, device.jniCode)
    }

    constructor(
        assetName: String,  /* android.content.res.AssetManager */
        androidAssetManager: Any,
        device: Device
    ) {
        mHybridData = initHybridAndroidAsset(assetName, androidAssetManager, device.jniCode)
    }

    /**
     * Explicitly destroys the native torch::jit::mobile::Module. Calling this method is not required,
     * as the native object will be destroyed when this object is garbage-collected. However, the
     * timing of garbage collection is not guaranteed, so proactively calling `resetNative` can
     * free memory more quickly. See [HybridData.resetNative].
     */
    override fun resetNative() {
        mHybridData.resetNative()
    }

    /**
     * Runs the 'forward' method of this module with the specified arguments.
     *
     * @param inputs arguments for the TorchScript module's 'forward' method.
     * @return return value from the 'forward' method.
     */
    external override fun forward(vararg inputs: IValue): IValue

    /**
     * Runs the specified method of this module with the specified arguments.
     *
     * @param methodName name of the TorchScript method to run.
     * @param inputs arguments that will be passed to TorchScript method.
     * @return return value from the method.
     */
    external override fun runMethod(methodName: String, vararg inputs: IValue): IValue

    companion object {
        init {
            if (!NativeLoader.isInitialized()) {
                NativeLoader.init(SystemDelegate())
            }
            NativeLoader.loadLibrary("pytorch_jni_lite")
            PyTorchCodegenLoader.loadNativeLibs()
        }

        @JvmStatic
        private external fun initHybrid(
            moduleAbsolutePath: String,
            extraFiles: MutableMap<String, String>?,
            deviceJniCode: Int
        ): HybridData

        @JvmStatic
        private external fun initHybridAndroidAsset(
            assetName: String,  /* android.content.res.AssetManager */
            androidAssetManager: Any,
            deviceJniCode: Int
        ): HybridData
    }
}
