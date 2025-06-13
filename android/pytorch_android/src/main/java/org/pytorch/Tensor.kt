package org.pytorch

import com.facebook.jni.HybridData
import com.facebook.jni.annotations.DoNotStrip
import java.nio.*
import java.util.Locale

/**
 * Representation of a Tensor. Behavior is similar to PyTorch's tensor objects.
 *
 *
 * Most tensors will be constructed as `Tensor.fromBlob(data, shape)`, where `data`
 * can be an array or a direct [Buffer] (of the proper subclass). Helper methods are provided
 * to allocate buffers properly.
 *
 *
 * To access Tensor data, see [.dtype], [.shape], and various `getDataAs*`
 * methods.
 *
 *
 * When constructing `Tensor` objects with `data` as an array, it is not specified
 * whether this data is copied or retained as a reference so it is recommended not to modify it
 * after constructing. `data` passed as a [Buffer] is not copied, so it can be modified
 * between [Module] calls to avoid reallocation. Data retrieved from `Tensor` objects
 * may be copied or may be a reference to the `Tensor`'s internal data buffer. `shape`
 * is always copied.
 */
abstract class Tensor internal constructor(shape: LongArray, memoryFormat: MemoryFormat) {
    @DoNotStrip
    val shape: LongArray
    val memoryFormat: MemoryFormat

    @DoNotStrip
    private var mHybridData: HybridData? = null

    init {
        checkShape(shape)
        this.shape = shape.copyOf(shape.size)
        this.memoryFormat = memoryFormat
    }

    /** Returns the shape of this tensor. (The array is a fresh copy.)  */
    fun shape(): LongArray {
        return shape.copyOf(shape.size)
    }

    /** Returns the memory format of this tensor.  */
    fun memoryFormat(): MemoryFormat {
        return memoryFormat
    }

    /** @return data type of this tensor.
     */
    abstract fun dtype(): DType

    // Called from native
    @DoNotStrip
    fun dtypeJniCode(): Int {
        return dtype().jniCode
    }

    // Called from native
    @DoNotStrip
    fun memoryFormatJniCode(): Int {
        return memoryFormat.jniCode
    }

    open val dataAsByteArray: ByteArray
        /**
         * @return a Java byte array that contains the tensor data. This may be a copy or reference.
         * @throws IllegalStateException if it is called for a non-int8 tensor.
         */
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot return data as byte array."
            )
        }

    open val dataAsUnsignedByteArray: ByteArray
        /**
         * @return a Java byte array that contains the tensor data. This may be a copy or reference.
         * @throws IllegalStateException if it is called for a non-uint8 tensor.
         */
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot return data as byte array."
            )
        }

    open val dataAsIntArray: IntArray
        /**
         * @return a Java int array that contains the tensor data. This may be a copy or reference.
         * @throws IllegalStateException if it is called for a non-int32 tensor.
         */
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot return data as int array."
            )
        }

    open val dataAsFloatArray: FloatArray
        /**
         * @return a Java float array that contains the tensor data. This may be a copy or reference.
         * @throws IllegalStateException if it is called for a non-float32 tensor.
         */
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot return data as float array."
            )
        }

    open val dataAsLongArray: LongArray
        /**
         * @return a Java long array that contains the tensor data. This may be a copy or reference.
         * @throws IllegalStateException if it is called for a non-int64 tensor.
         */
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot return data as long array."
            )
        }

    open val dataAsDoubleArray: DoubleArray
        /**
         * @return a Java double array that contains the tensor data. This may be a copy or reference.
         * @throws IllegalStateException if it is called for a non-float64 tensor.
         */
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot return data as double array."
            )
        }

    @get:DoNotStrip
    open val rawDataBuffer: Buffer
        get() {
            throw IllegalStateException(
                "Tensor of type " + javaClass.getSimpleName() + " cannot " + "return raw data buffer."
            )
        }

    /** Returns the number of elements in this tensor.  */
    fun numel(): Long {
        return numel(this.shape)
    }

    internal class Tensor_uint8 internal constructor(
        private val data: ByteBuffer,
        shape: LongArray,
        memoryFormat: MemoryFormat
    ) : Tensor(shape, memoryFormat) {
        override fun dtype(): DType {
            return DType.UINT8
        }

        override val rawDataBuffer: Buffer
            get() {
                return data
            }

        override val dataAsUnsignedByteArray: ByteArray
            get() {
                data.rewind()
                val arr = ByteArray(data.remaining())
                data.get(arr)
                return arr
            }

        override fun toString(): String {
            return String.format("Tensor(%s, dtype=torch.uint8)", shape.contentToString())
        }
    }

    internal class Tensor_int8 internal constructor(
        private val data: ByteBuffer,
        shape: LongArray,
        memoryFormat: MemoryFormat
    ) : Tensor(shape, memoryFormat) {
        override fun dtype(): DType {
            return DType.INT8
        }

        override val rawDataBuffer: Buffer
            get() {
                return data
            }

        override val dataAsByteArray: ByteArray
            get() {
                data.rewind()
                val arr = ByteArray(data.remaining())
                data.get(arr)
                return arr
            }

        override fun toString(): String {
            return String.format("Tensor(%s, dtype=torch.int8)", shape.contentToString())
        }
    }

    internal class Tensor_int32 internal constructor(
        private val data: IntBuffer,
        shape: LongArray,
        memoryFormat: MemoryFormat
    ) : Tensor(shape, memoryFormat) {
        override fun dtype(): DType {
            return DType.INT32
        }

        override val rawDataBuffer: Buffer
            get() {
                return data
            }

        override val dataAsIntArray: IntArray
            get() {
                data.rewind()
                val arr = IntArray(data.remaining())
                data.get(arr)
                return arr
            }

        override fun toString(): String {
            return String.format("Tensor(%s, dtype=torch.int32)", shape.contentToString())
        }
    }

    internal class Tensor_float32(
        private val data: FloatBuffer,
        shape: LongArray,
        memoryFormat: MemoryFormat
    ) : Tensor(shape, memoryFormat) {
        override val dataAsFloatArray: FloatArray
            get() {
                data.rewind()
                val arr = FloatArray(data.remaining())
                data.get(arr)
                return arr
            }

        override fun dtype(): DType {
            return DType.FLOAT32
        }

        override val rawDataBuffer: Buffer
            get() {
                return data
            }

        override fun toString(): String {
            return String.format("Tensor(%s, dtype=torch.float32)", shape.contentToString())
        }
    }

    internal class Tensor_int64 internal constructor(
        private val data: LongBuffer,
        shape: LongArray,
        memoryFormat: MemoryFormat
    ) : Tensor(shape, memoryFormat) {
        override fun dtype(): DType {
            return DType.INT64
        }

        override val rawDataBuffer: Buffer
            get() {
                return data
            }

        override val dataAsLongArray: LongArray
            get() {
                data.rewind()
                val arr = LongArray(data.remaining())
                data.get(arr)
                return arr
            }

        override fun toString(): String {
            return String.format("Tensor(%s, dtype=torch.int64)", shape.contentToString())
        }
    }

    internal class Tensor_float64 internal constructor(
        private val data: DoubleBuffer,
        shape: LongArray,
        memoryFormat: MemoryFormat
    ) : Tensor(shape, memoryFormat) {
        override fun dtype(): DType {
            return DType.FLOAT64
        }

        override val rawDataBuffer: Buffer
            get() {
                return data
            }

        override val dataAsDoubleArray: DoubleArray
            get() {
                data.rewind()
                val arr = DoubleArray(data.remaining())
                data.get(arr)
                return arr
            }

        override fun toString(): String {
            return String.format("Tensor(%s, dtype=torch.float64)", shape.contentToString())
        }
    }

    companion object {
        private const val ERROR_MSG_DATA_BUFFER_NOT_NULL = "Data buffer must be not null"
        private const val ERROR_MSG_DATA_ARRAY_NOT_NULL = "Data array must be not null"
        private const val ERROR_MSG_SHAPE_NOT_NULL = "Shape must be not null"
        private const val ERROR_MSG_SHAPE_NON_NEGATIVE = "Shape elements must be non negative"
        private const val ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER =
            "Data buffer must have native byte order (java.nio.ByteOrder#nativeOrder)"
        private const val ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT =
            "Data buffer must be direct (java.nio.ByteBuffer#allocateDirect)"

        private const val INT_SIZE_BYTES = 4
        private const val FLOAT_SIZE_BYTES = 4
        private const val LONG_SIZE_BYTES = 8
        private const val DOUBLE_SIZE_BYTES = 8

        /**
         * Allocates a new direct [ByteBuffer] with native byte order with specified
         * capacity that can be used in [Tensor.fromBlob], [ ][Tensor.fromBlobUnsigned].
         *
         * @param numElements capacity (number of elements) of result buffer.
         */
        @JvmStatic
        fun allocateByteBuffer(numElements: Int): ByteBuffer {
            return ByteBuffer.allocateDirect(numElements).order(ByteOrder.nativeOrder())
        }

        /**
         * Allocates a new direct [IntBuffer] with native byte order with specified
         * capacity that can be used in [Tensor.fromBlob].
         *
         * @param numElements capacity (number of elements) of result buffer.
         */
        @JvmStatic
        fun allocateIntBuffer(numElements: Int): IntBuffer {
            return ByteBuffer.allocateDirect(numElements * INT_SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
                .asIntBuffer()
        }

        /**
         * Allocates a new direct [FloatBuffer] with native byte order with specified
         * capacity that can be used in [Tensor.fromBlob].
         *
         * @param numElements capacity (number of elements) of result buffer.
         */
        @JvmStatic
        fun allocateFloatBuffer(numElements: Int): FloatBuffer {
            return ByteBuffer.allocateDirect(numElements * FLOAT_SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
        }

        /**
         * Allocates a new direct [LongBuffer] with native byte order with specified
         * capacity that can be used in [Tensor.fromBlob].
         *
         * @param numElements capacity (number of elements) of result buffer.
         */
        @JvmStatic
        fun allocateLongBuffer(numElements: Int): LongBuffer {
            return ByteBuffer.allocateDirect(numElements * LONG_SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
                .asLongBuffer()
        }

        /**
         * Allocates a new direct [DoubleBuffer] with native byte order with specified
         * capacity that can be used in [Tensor.fromBlob].
         *
         * @param numElements capacity (number of elements) of result buffer.
         */
        @JvmStatic
        fun allocateDoubleBuffer(numElements: Int): DoubleBuffer {
            return ByteBuffer.allocateDirect(numElements * DOUBLE_SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
                .asDoubleBuffer()
        }

        /**
         * Creates a new Tensor instance with dtype torch.uint8 with specified shape and data as array of
         * bytes.
         *
         * @param data Tensor elements
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlobUnsigned(
            data: ByteArray,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_ARRAY_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.size, shape)
            val byteBuffer: ByteBuffer = allocateByteBuffer(numel(shape).toInt())
            byteBuffer.put(data)
            return Tensor_uint8(byteBuffer, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.int8 with specified shape and data as array of
         * bytes.
         *
         * @param data Tensor elements
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: ByteArray,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_ARRAY_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.size, shape)
            val byteBuffer: ByteBuffer = allocateByteBuffer(numel(shape).toInt())
            byteBuffer.put(data)
            return Tensor_int8(byteBuffer, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.int32 with specified shape and data as array of
         * ints.
         *
         * @param data Tensor elements
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: IntArray,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_ARRAY_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.size, shape)
            val intBuffer: IntBuffer = allocateIntBuffer(numel(shape).toInt())
            intBuffer.put(data)
            return Tensor_int32(intBuffer, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.float32 with specified shape and data as array
         * of floats.
         *
         * @param data Tensor elements
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: FloatArray,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_ARRAY_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.size, shape)
            val floatBuffer: FloatBuffer = allocateFloatBuffer(numel(shape).toInt())
            floatBuffer.put(data)
            return Tensor_float32(floatBuffer, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.int64 with specified shape and data as array of
         * longs.
         *
         * @param data Tensor elements
         * @param shape Tensor shape
         */
        @JvmStatic
        @JvmOverloads
        fun fromBlob(
            data: LongArray,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_ARRAY_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.size, shape)
            val longBuffer: LongBuffer = allocateLongBuffer(numel(shape).toInt())
            longBuffer.put(data)
            return Tensor_int64(longBuffer, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.float64 with specified shape and data as array
         * of doubles.
         *
         * @param shape Tensor shape
         * @param data Tensor elements
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: DoubleArray,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_ARRAY_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.size, shape)
            val doubleBuffer: DoubleBuffer = allocateDoubleBuffer(numel(shape).toInt())
            doubleBuffer.put(data)
            return Tensor_float64(doubleBuffer, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.uint8 with specified shape and data.
         *
         * @param data Direct buffer with native byte order that contains `Tensor.numel(shape)`
         * elements. The buffer is used directly without copying, and changes to its content will
         * change the tensor.
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlobUnsigned(
            data: ByteBuffer,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_BUFFER_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.capacity(), shape)
            checkArgument(data.isDirect, ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT)
            checkArgument(
                (data.order() == ByteOrder.nativeOrder()),
                ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER
            )
            return Tensor_uint8(data, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.int8 with specified shape and data.
         *
         * @param data Direct buffer with native byte order that contains `Tensor.numel(shape)`
         * elements. The buffer is used directly without copying, and changes to its content will
         * change the tensor.
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: ByteBuffer,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_BUFFER_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.capacity(), shape)
            checkArgument(data.isDirect, ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT)
            checkArgument(
                (data.order() == ByteOrder.nativeOrder()),
                ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER
            )
            return Tensor_int8(data, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.int32 with specified shape and data.
         *
         * @param data Direct buffer with native byte order that contains `Tensor.numel(shape)`
         * elements. The buffer is used directly without copying, and changes to its content will
         * change the tensor.
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: IntBuffer,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_BUFFER_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.capacity(), shape)
            checkArgument(data.isDirect, ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT)
            checkArgument(
                (data.order() == ByteOrder.nativeOrder()),
                ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER
            )
            return Tensor_int32(data, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.float32 with specified shape and data.
         *
         * @param data Direct buffer with native byte order that contains `Tensor.numel(shape)`
         * elements. The buffer is used directly without copying, and changes to its content will
         * change the tensor.
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: FloatBuffer,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_BUFFER_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.capacity(), shape)
            checkArgument(data.isDirect, ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT)
            checkArgument(
                (data.order() == ByteOrder.nativeOrder()),
                ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER
            )
            return Tensor_float32(data, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.int64 with specified shape and data.
         *
         * @param data Direct buffer with native byte order that contains `Tensor.numel(shape)`
         * elements. The buffer is used directly without copying, and changes to its content will
         * change the tensor.
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: LongBuffer,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_BUFFER_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.capacity(), shape)
            checkArgument(data.isDirect, ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT)
            checkArgument(
                (data.order() == ByteOrder.nativeOrder()),
                ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER
            )
            return Tensor_int64(data, shape, memoryFormat)
        }

        /**
         * Creates a new Tensor instance with dtype torch.float64 with specified shape and data.
         *
         * @param data Direct buffer with native byte order that contains `Tensor.numel(shape)`
         * elements. The buffer is used directly without copying, and changes to its content will
         * change the tensor.
         * @param shape Tensor shape
         */
        @JvmOverloads
        @JvmStatic
        fun fromBlob(
            data: DoubleBuffer,
            shape: LongArray,
            memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
        ): Tensor {
            checkArgument(data != null, ERROR_MSG_DATA_BUFFER_NOT_NULL)
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            checkShape(shape)
            checkShapeAndDataCapacityConsistency(data.capacity(), shape)
            checkArgument(data.isDirect, ERROR_MSG_DATA_BUFFER_MUST_BE_DIRECT)
            checkArgument(
                (data.order() == ByteOrder.nativeOrder()),
                ERROR_MSG_DATA_BUFFER_MUST_HAVE_NATIVE_BYTE_ORDER
            )
            return Tensor_float64(data, shape, memoryFormat)
        }

        /** Calculates the number of elements in a tensor with the specified shape.  */
        /** Returns the number of elements in this tensor.  */
        @JvmStatic
        fun numel(shape: LongArray): Long {
            checkShape(shape)
            var result = 1
            for (s in shape) {
                result *= s.toInt()
            }
            return result.toLong()
        }

        // region checks
        @JvmStatic
        private fun checkArgument(expression: Boolean, errorMessage: String, vararg args: Any) {
            require(expression) { String.format(Locale.US, errorMessage, *args) }
        }

        @JvmStatic
        private fun checkShape(shape: LongArray) {
            checkArgument(shape != null, ERROR_MSG_SHAPE_NOT_NULL)
            for (i in shape.indices) {
                checkArgument(shape[i] >= 0, ERROR_MSG_SHAPE_NON_NEGATIVE)
            }
        }

        @JvmStatic
        private fun checkShapeAndDataCapacityConsistency(dataCapacity: Int, shape: LongArray) {
            val numel: Long = numel(shape)
            checkArgument(
                numel == dataCapacity.toLong(),
                "Inconsistent data capacity:%d and shape number elements:%d shape:%s",
                dataCapacity,
                numel,
                shape.contentToString()
            )
        }

        // endregion checks
        // Called from native
        @DoNotStrip
        @JvmStatic
        private fun nativeNewTensor(
            data: ByteBuffer,
            shape: LongArray,
            dtype: Int,
            memoryFormatCode: Int,
            hybridData: HybridData?
        ): Tensor {
            val memoryFormat = when (memoryFormatCode) {
                MemoryFormat.CHANNELS_LAST.jniCode -> MemoryFormat.CHANNELS_LAST
                MemoryFormat.CHANNELS_LAST_3D.jniCode -> MemoryFormat.CHANNELS_LAST_3D
                else -> MemoryFormat.CONTIGUOUS
            }

            val tensor = when (dtype) {
                DType.FLOAT32.jniCode -> Tensor_float32(data.asFloatBuffer(), shape, memoryFormat)
                DType.INT32.jniCode -> Tensor_int32(data.asIntBuffer(), shape, memoryFormat)
                DType.INT64.jniCode -> Tensor_int64(data.asLongBuffer(), shape, memoryFormat)
                DType.FLOAT64.jniCode -> Tensor_float64(data.asDoubleBuffer(), shape, memoryFormat)
                DType.UINT8.jniCode -> Tensor_uint8(data, shape, memoryFormat)
                DType.INT8.jniCode -> Tensor_int8(data, shape, memoryFormat)
                else -> throw IllegalArgumentException("Unknown Tensor dtype")
            }
            tensor.mHybridData = hybridData
            return tensor
        }
    }
}
