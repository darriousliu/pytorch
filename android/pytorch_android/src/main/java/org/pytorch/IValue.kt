package org.pytorch

import com.facebook.jni.annotations.DoNotStrip
import java.util.Locale

/**
 * Java representation of a TorchScript value, which is implemented as tagged union that can be one
 * of the supported types: https://pytorch.org/docs/stable/jit.html#types .
 *
 *
 * Calling `toX` methods for inappropriate types will throw [IllegalStateException].
 *
 *
 * `IValue` objects are constructed with `IValue.from(value)`, `IValue.tupleFrom(value1, value2, ...)`, `IValue.listFrom(value1, value2, ...)`, or one of
 * the `dict` methods, depending on the key type.
 *
 *
 * Data is retrieved from `IValue` objects with the `toX()` methods. Note that `str`-type IValues must be extracted with [.toStr], rather than [.toString].
 *
 *
 * `IValue` objects may retain references to objects passed into their constructors, and
 * may return references to their internal state from `toX()`.
 */
@Suppress("UNCHECKED_CAST")
@DoNotStrip
class IValue @DoNotStrip private constructor(@DoNotStrip private val mTypeCode: Int) {
    private val TYPE_NAMES = arrayOf<String>(
        "Unknown",
        "Null",
        "Tensor",
        "Bool",
        "Long",
        "Double",
        "String",
        "Tuple",
        "BoolList",
        "LongList",
        "DoubleList",
        "TensorList",
        "GenericList",
        "DictStringKey",
        "DictLongKey",
    )

    @DoNotStrip
    private var mData: Any? = null

    @get:DoNotStrip
    val isNull: Boolean
        get() = TYPE_CODE_NULL == this.mTypeCode

    @get:DoNotStrip
    val isTensor: Boolean
        get() = TYPE_CODE_TENSOR == this.mTypeCode

    @get:DoNotStrip
    val isBool: Boolean
        get() = TYPE_CODE_BOOL == this.mTypeCode

    @get:DoNotStrip
    val isLong: Boolean
        get() = TYPE_CODE_LONG == this.mTypeCode

    @get:DoNotStrip
    val isDouble: Boolean
        get() = TYPE_CODE_DOUBLE == this.mTypeCode

    @get:DoNotStrip
    val isString: Boolean
        get() = TYPE_CODE_STRING == this.mTypeCode

    @get:DoNotStrip
    val isTuple: Boolean
        get() = TYPE_CODE_TUPLE == this.mTypeCode

    @get:DoNotStrip
    val isBoolList: Boolean
        get() = TYPE_CODE_BOOL_LIST == this.mTypeCode

    @get:DoNotStrip
    val isLongList: Boolean
        get() = TYPE_CODE_LONG_LIST == this.mTypeCode

    @get:DoNotStrip
    val isDoubleList: Boolean
        get() = TYPE_CODE_DOUBLE_LIST == this.mTypeCode

    @get:DoNotStrip
    val isTensorList: Boolean
        get() = TYPE_CODE_TENSOR_LIST == this.mTypeCode

    @get:DoNotStrip
    val isList: Boolean
        get() = TYPE_CODE_LIST == this.mTypeCode

    @get:DoNotStrip
    val isDictStringKey: Boolean
        get() = TYPE_CODE_DICT_STRING_KEY == this.mTypeCode

    @get:DoNotStrip
    val isDictLongKey: Boolean
        get() = TYPE_CODE_DICT_LONG_KEY == this.mTypeCode

    @DoNotStrip
    fun toTensor(): Tensor {
        preconditionType(TYPE_CODE_TENSOR, mTypeCode)
        return mData as Tensor
    }

    @DoNotStrip
    fun toBool(): Boolean {
        preconditionType(TYPE_CODE_BOOL, mTypeCode)
        return mData as Boolean
    }

    @DoNotStrip
    fun toLong(): Long {
        preconditionType(TYPE_CODE_LONG, mTypeCode)
        return mData as Long
    }

    @DoNotStrip
    fun toDouble(): Double {
        preconditionType(TYPE_CODE_DOUBLE, mTypeCode)
        return mData as Double
    }

    @DoNotStrip
    fun toStr(): String {
        preconditionType(TYPE_CODE_STRING, mTypeCode)
        return mData as String
    }

    @DoNotStrip
    fun toBoolList(): BooleanArray {
        preconditionType(TYPE_CODE_BOOL_LIST, mTypeCode)
        return mData as BooleanArray
    }

    @DoNotStrip
    fun toLongList(): LongArray {
        preconditionType(TYPE_CODE_LONG_LIST, mTypeCode)
        return mData as LongArray
    }

    @DoNotStrip
    fun toDoubleList(): DoubleArray {
        preconditionType(TYPE_CODE_DOUBLE_LIST, mTypeCode)
        return mData as DoubleArray
    }

    @DoNotStrip
    fun toTensorList(): Array<Tensor> {
        preconditionType(TYPE_CODE_TENSOR_LIST, mTypeCode)
        return mData as Array<Tensor>
    }

    @DoNotStrip
    fun toList(): Array<IValue> {
        preconditionType(TYPE_CODE_LIST, mTypeCode)
        return mData as Array<IValue>
    }

    @DoNotStrip
    fun toTuple(): Array<IValue> {
        preconditionType(TYPE_CODE_TUPLE, mTypeCode)
        return mData as Array<IValue>
    }

    @DoNotStrip
    fun toDictStringKey(): MutableMap<String, IValue> {
        preconditionType(TYPE_CODE_DICT_STRING_KEY, mTypeCode)
        return mData as MutableMap<String, IValue>
    }

    @DoNotStrip
    fun toDictLongKey(): MutableMap<Long, IValue> {
        preconditionType(TYPE_CODE_DICT_LONG_KEY, mTypeCode)
        return mData as MutableMap<Long, IValue>
    }

    private fun preconditionType(typeCodeExpected: Int, typeCode: Int) {
        check(typeCode == typeCodeExpected) {
            String.format(
                Locale.US,
                "Expected IValue type %s, actual type %s",
                getTypeName(typeCodeExpected),
                getTypeName(typeCode)
            )
        }
    }

    private fun getTypeName(typeCode: Int): String {
        return if (typeCode >= 0 && typeCode < TYPE_NAMES.size) TYPE_NAMES[typeCode] else "Unknown"
    }

    companion object {
        private const val TYPE_CODE_NULL = 1

        private const val TYPE_CODE_TENSOR = 2
        private const val TYPE_CODE_BOOL = 3
        private const val TYPE_CODE_LONG = 4
        private const val TYPE_CODE_DOUBLE = 5
        private const val TYPE_CODE_STRING = 6

        private const val TYPE_CODE_TUPLE = 7
        private const val TYPE_CODE_BOOL_LIST = 8
        private const val TYPE_CODE_LONG_LIST = 9
        private const val TYPE_CODE_DOUBLE_LIST = 10
        private const val TYPE_CODE_TENSOR_LIST = 11
        private const val TYPE_CODE_LIST = 12

        private const val TYPE_CODE_DICT_STRING_KEY = 13
        private const val TYPE_CODE_DICT_LONG_KEY = 14

        /** Creates a new `IValue` of type `Optional` that contains no value.  */
        @JvmStatic
        @DoNotStrip
        fun optionalNull(): IValue {
            return IValue(TYPE_CODE_NULL)
        }

        /** Creates a new `IValue` of type `Tensor`.  */
        @JvmStatic
        @DoNotStrip
        fun from(tensor: Tensor): IValue {
            val iv = IValue(TYPE_CODE_TENSOR)
            iv.mData = tensor
            return iv
        }

        /** Creates a new `IValue` of type `bool`.  */
        @JvmStatic
        @DoNotStrip
        fun from(value: Boolean): IValue {
            val iv = IValue(TYPE_CODE_BOOL)
            iv.mData = value
            return iv
        }

        /** Creates a new `IValue` of type `int`.  */
        @JvmStatic
        @DoNotStrip
        fun from(value: Long): IValue {
            val iv = IValue(TYPE_CODE_LONG)
            iv.mData = value
            return iv
        }

        /** Creates a new `IValue` of type `float`.  */
        @JvmStatic
        @DoNotStrip
        fun from(value: Double): IValue {
            val iv = IValue(TYPE_CODE_DOUBLE)
            iv.mData = value
            return iv
        }

        /** Creates a new `IValue` of type `str`.  */
        @JvmStatic
        @DoNotStrip
        fun from(value: String): IValue {
            val iv = IValue(TYPE_CODE_STRING)
            iv.mData = value
            return iv
        }

        /** Creates a new `IValue` of type `List[Boolean]`.  */
        @JvmStatic
        @DoNotStrip
        fun listFrom(vararg list: Boolean): IValue {
            val iv = IValue(TYPE_CODE_BOOL_LIST)
            iv.mData = list
            return iv
        }

        /** Creates a new `IValue` of type `List[Int]`.  */
        @JvmStatic
        @DoNotStrip
        fun listFrom(vararg list: Long): IValue {
            val iv = IValue(TYPE_CODE_LONG_LIST)
            iv.mData = list
            return iv
        }

        /** Creates a new `IValue` of type `List[Float]`.  */
        @JvmStatic
        @DoNotStrip
        fun listFrom(vararg list: Double): IValue {
            val iv = IValue(TYPE_CODE_DOUBLE_LIST)
            iv.mData = list
            return iv
        }

        /** Creates a new `IValue` of type `List[Tensor]`.  */
        @JvmStatic
        @DoNotStrip
        fun listFrom(vararg list: Tensor): IValue {
            val iv = IValue(TYPE_CODE_TENSOR_LIST)
            iv.mData = list
            return iv
        }

        /** Creates a new `IValue` of type `List[T]`. All elements must have the same type.  */
        @JvmStatic
        @DoNotStrip
        fun listFrom(vararg array: IValue): IValue {
            val size = array.size
            if (size > 0) {
                val typeCode0 = array[0].mTypeCode
                for (i in 1..<size) {
                    require(typeCode0 == array[i].mTypeCode) { "List must contain items of the same type" }
                }
            }

            val iv = IValue(TYPE_CODE_LIST)
            iv.mData = array
            return iv
        }

        /** Creates a new `IValue` of type `Tuple[T0, T1, ...]`.  */
        @JvmStatic
        @DoNotStrip
        fun tupleFrom(vararg array: IValue): IValue {
            val iv = IValue(TYPE_CODE_TUPLE)
            iv.mData = array
            return iv
        }

        /** Creates a new `IValue` of type `Dict[str, V]`.  */
        @JvmStatic
        @DoNotStrip
        fun dictStringKeyFrom(map: MutableMap<String, IValue>): IValue {
            val iv = IValue(TYPE_CODE_DICT_STRING_KEY)
            iv.mData = map
            return iv
        }

        /** Creates a new `IValue` of type `Dict[int, V]`.  */
        @JvmStatic
        @DoNotStrip
        fun dictLongKeyFrom(map: MutableMap<Long, IValue>): IValue {
            val iv = IValue(TYPE_CODE_DICT_LONG_KEY)
            iv.mData = map
            return iv
        }
    }
}
