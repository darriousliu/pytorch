package org.pytorch

import android.content.res.AssetManager

object LiteModuleLoader {
    /**
     * Loads a serialized TorchScript module from the specified path on the disk to run on specified
     * device. The model should be generated from this api _save_for_lite_interpreter().
     *
     * @param modelPath path to file that contains the serialized TorchScript module.
     * @param extraFiles map with extra files names as keys, content of them will be loaded to values.
     * @param device [Device] to use for running specified module.
     * @return new [Module] object which owns torch::jit::mobile::Module.
     */
    fun load(
        modelPath: String, extraFiles: MutableMap<String, String>?, device: Device
    ): Module {
        return Module(LiteNativePeer(modelPath, extraFiles, device))
    }

    /**
     * Loads a serialized TorchScript module from the specified path on the disk to run on CPU. The
     * model should be generated from this api _save_for_lite_interpreter().
     *
     * @param modelPath path to file that contains the serialized TorchScript module.
     * @return new [Module] object which owns torch::jit::mobile::Module.
     */
    @JvmStatic
    fun load(modelPath: String): Module {
        return Module(LiteNativePeer(modelPath, null, Device.CPU))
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
        return Module(LiteNativePeer(assetName, assetManager, device))
    }

    fun loadModuleFromAsset(
        assetManager: AssetManager, assetName: String
    ): Module {
        return Module(LiteNativePeer(assetName, assetManager, Device.CPU))
    }
}
