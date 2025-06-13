package org.pytorch

internal interface INativePeer {
    fun resetNative()

    fun forward(vararg inputs: IValue): IValue

    fun runMethod(methodName: String, vararg inputs: IValue): IValue
}
