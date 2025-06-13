package org.pytorch

enum class MemoryFormat(@JvmField val jniCode: Int) {
    CONTIGUOUS(1),
    CHANNELS_LAST(2),
    CHANNELS_LAST_3D(3),
}
