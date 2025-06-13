// Copyright 2004-present Facebook. All Rights Reserved.
package org.pytorch

import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.SystemDelegate

/** Java wrapper for torch::jit::Module.  */
class Module internal constructor(private val mNativePeer: INativePeer) {
    /**
     * Runs the 'forward' method of this module with the specified arguments.
     *
     * @param inputs arguments for the TorchScript module's 'forward' method.
     * @return return value from the 'forward' method.
     */
    fun forward(vararg inputs: IValue): IValue {
        return mNativePeer.forward(*inputs)
    }

    /**
     * Runs the specified method of this module with the specified arguments.
     *
     * @param methodName name of the TorchScript method to run.
     * @param inputs arguments that will be passed to TorchScript method.
     * @return return value from the method.
     */
    fun runMethod(methodName: String, vararg inputs: IValue): IValue {
        return mNativePeer.runMethod(methodName, *inputs)
    }

    /**
     * Explicitly destroys the native torch::jit::Module. Calling this method is not required, as the
     * native object will be destroyed when this object is garbage-collected. However, the timing of
     * garbage collection is not guaranteed, so proactively calling `destroy` can free memory
     * more quickly. See [com.facebook.jni.HybridData.resetNative].
     */
    fun destroy() {
        mNativePeer.resetNative()
    }

    companion object {
        /**
         * Loads a serialized TorchScript module from the specified path on the disk to run on specified
         * device.
         *
         * @param modelPath path to file that contains the serialized TorchScript module.
         * @param extraFiles map with extra files names as keys, content of them will be loaded to values.
         * @param device [Device] to use for running specified module.
         * @return new [org.pytorch.Module] object which owns torch::jit::Module.
         */
        /**
         * Loads a serialized TorchScript module from the specified path on the disk to run on CPU.
         *
         * @param modelPath path to file that contains the serialized TorchScript module.
         * @return new [org.pytorch.Module] object which owns torch::jit::Module.
         */
        @JvmOverloads
        @JvmStatic
        fun load(
            modelPath: String,
            extraFiles: MutableMap<String, String>? = null,
            device: Device = Device.CPU
        ): Module {
            if (!NativeLoader.isInitialized()) {
                NativeLoader.init(SystemDelegate())
            }
            return Module(NativePeer(modelPath, extraFiles, device))
        }
    }
}
