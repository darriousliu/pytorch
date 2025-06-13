package org.pytorch

/** Codes representing tensor data types.  */
enum class DType(@JvmField val jniCode: Int) {
    // NOTE: "jniCode" must be kept in sync with pytorch_jni_common.cpp.
    // NOTE: Never serialize "jniCode", because it can change between releases.
    /** Code for dtype torch.uint8. [Tensor.dtype]  */
    UINT8(1),

    /** Code for dtype torch.int8. [Tensor.dtype]  */
    INT8(2),

    /** Code for dtype torch.int32. [Tensor.dtype]  */
    INT32(3),

    /** Code for dtype torch.float32. [Tensor.dtype]  */
    FLOAT32(4),

    /** Code for dtype torch.int64. [Tensor.dtype]  */
    INT64(5),

    /** Code for dtype torch.float64. [Tensor.dtype]  */
    FLOAT64(6),
}
