package org.pytorch

import com.facebook.jni.HybridData
import com.facebook.jni.annotations.DoNotStrip
import com.facebook.soloader.nativeloader.NativeLoader

internal class NativePeer : INativePeer {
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

    override fun resetNative() {
        mHybridData.resetNative()
    }

    @DoNotStrip
    external override fun forward(vararg inputs: IValue): IValue

    @DoNotStrip
    external override fun runMethod(methodName: String, vararg inputs: IValue): IValue

    companion object {
        init {
            NativeLoader.loadLibrary("pytorch_jni")
            PyTorchCodegenLoader.loadNativeLibs()
        }

        @DoNotStrip
        @JvmStatic
        private external fun initHybrid(
            moduleAbsolutePath: String,
            extraFiles: MutableMap<String, String>?,
            deviceJniCode: Int
        ): HybridData

        @DoNotStrip
        @JvmStatic
        private external fun initHybridAndroidAsset(
            assetName: String,  /* android.content.res.AssetManager */
            androidAssetManager: Any,
            deviceJniCode: Int
        ): HybridData
    }
}
