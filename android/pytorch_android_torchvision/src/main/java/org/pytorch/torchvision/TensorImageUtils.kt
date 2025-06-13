package org.pytorch.torchvision

import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.Image
import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.SystemDelegate
import org.pytorch.MemoryFormat
import org.pytorch.Tensor
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.Locale

/**
 * Contains utility functions for [Tensor] creation from [ ] or [Image] source.
 */
object TensorImageUtils {
    @JvmField
    var TORCHVISION_NORM_MEAN_RGB: FloatArray = floatArrayOf(0.485f, 0.456f, 0.406f)
    @JvmField
    var TORCHVISION_NORM_STD_RGB: FloatArray = floatArrayOf(0.229f, 0.224f, 0.225f)

    /**
     * Creates new [Tensor] from full [Bitmap], normalized
     * with specified in parameters mean and std.
     *
     * @param normMeanRGB means for RGB channels normalization, length must equal 3, RGB order
     * @param normStdRGB standard deviation for RGB channels normalization, length must equal 3, RGB
     * order
     */
    fun bitmapToFloat32Tensor(
        bitmap: Bitmap,
        normMeanRGB: FloatArray,
        normStdRGB: FloatArray,
        memoryFormat: MemoryFormat
    ): Tensor {
        checkNormMeanArg(normMeanRGB)
        checkNormStdArg(normStdRGB)

        return bitmapToFloat32Tensor(
            bitmap,
            0,
            0,
            bitmap.getWidth(),
            bitmap.getHeight(),
            normMeanRGB,
            normStdRGB,
            memoryFormat
        )
    }

    @JvmStatic
    fun bitmapToFloat32Tensor(
        bitmap: Bitmap, normMeanRGB: FloatArray, normStdRGB: FloatArray
    ): Tensor {
        return bitmapToFloat32Tensor(
            bitmap,
            0,
            0,
            bitmap.getWidth(),
            bitmap.getHeight(),
            normMeanRGB,
            normStdRGB,
            MemoryFormat.CONTIGUOUS
        )
    }

    /**
     * Writes tensor content from specified [Bitmap], normalized with specified
     * in parameters mean and std to specified [FloatBuffer] with specified offset.
     *
     * @param bitmap [Bitmap] as a source for Tensor data
     * @param x - x coordinate of top left corner of bitmap's area
     * @param y - y coordinate of top left corner of bitmap's area
     * @param width - width of bitmap's area
     * @param height - height of bitmap's area
     * @param normMeanRGB means for RGB channels normalization, length must equal 3, RGB order
     * @param normStdRGB standard deviation for RGB channels normalization, length must equal 3, RGB
     * order
     */
    @JvmOverloads
    fun bitmapToFloatBuffer(
        bitmap: Bitmap,
        x: Int,
        y: Int,
        width: Int,
        height: Int,
        normMeanRGB: FloatArray,
        normStdRGB: FloatArray,
        outBuffer: FloatBuffer,
        outBufferOffset: Int,
        memoryFormat: MemoryFormat? = MemoryFormat.CONTIGUOUS
    ) {
        checkOutBufferCapacity(outBuffer, outBufferOffset, width, height)
        checkNormMeanArg(normMeanRGB)
        checkNormStdArg(normStdRGB)
        require(!(memoryFormat != MemoryFormat.CONTIGUOUS && memoryFormat != MemoryFormat.CHANNELS_LAST)) { "Unsupported memory format " + memoryFormat }

        val pixelsCount = height * width
        val pixels = IntArray(pixelsCount)
        bitmap.getPixels(pixels, 0, width, x, y, width, height)
        if (MemoryFormat.CONTIGUOUS == memoryFormat) {
            val offset_g = pixelsCount
            val offset_b = 2 * pixelsCount
            for (i in 0..<pixelsCount) {
                val c = pixels[i]
                val r = ((c shr 16) and 0xff) / 255.0f
                val g = ((c shr 8) and 0xff) / 255.0f
                val b = ((c) and 0xff) / 255.0f
                outBuffer.put(outBufferOffset + i, (r - normMeanRGB[0]) / normStdRGB[0])
                outBuffer.put(outBufferOffset + offset_g + i, (g - normMeanRGB[1]) / normStdRGB[1])
                outBuffer.put(outBufferOffset + offset_b + i, (b - normMeanRGB[2]) / normStdRGB[2])
            }
        } else {
            for (i in 0..<pixelsCount) {
                val c = pixels[i]
                val r = ((c shr 16) and 0xff) / 255.0f
                val g = ((c shr 8) and 0xff) / 255.0f
                val b = ((c) and 0xff) / 255.0f
                outBuffer.put(outBufferOffset + 3 * i + 0, (r - normMeanRGB[0]) / normStdRGB[0])
                outBuffer.put(outBufferOffset + 3 * i + 1, (g - normMeanRGB[1]) / normStdRGB[1])
                outBuffer.put(outBufferOffset + 3 * i + 2, (b - normMeanRGB[2]) / normStdRGB[2])
            }
        }
    }

    /**
     * Creates new [Tensor] from specified area of [Bitmap],
     * normalized with specified in parameters mean and std.
     *
     * @param bitmap [Bitmap] as a source for Tensor data
     * @param x - x coordinate of top left corner of bitmap's area
     * @param y - y coordinate of top left corner of bitmap's area
     * @param width - width of bitmap's area
     * @param height - height of bitmap's area
     * @param normMeanRGB means for RGB channels normalization, length must equal 3, RGB order
     * @param normStdRGB standard deviation for RGB channels normalization, length must equal 3, RGB
     * order
     */
    @JvmOverloads
    fun bitmapToFloat32Tensor(
        bitmap: Bitmap,
        x: Int,
        y: Int,
        width: Int,
        height: Int,
        normMeanRGB: FloatArray,
        normStdRGB: FloatArray,
        memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
    ): Tensor {
        checkNormMeanArg(normMeanRGB)
        checkNormStdArg(normStdRGB)

        val floatBuffer = Tensor.allocateFloatBuffer(3 * width * height)
        bitmapToFloatBuffer(
            bitmap, x, y, width, height, normMeanRGB, normStdRGB, floatBuffer, 0, memoryFormat
        )
        return Tensor.fromBlob(
            floatBuffer,
            longArrayOf(1, 3, height.toLong(), width.toLong()),
            memoryFormat
        )
    }

    /**
     * Creates new [Tensor] from specified area of [Image],
     * doing optional rotation, scaling (nearest) and center cropping.
     *
     * @param image [Image] as a source for Tensor data
     * @param rotateCWDegrees Clockwise angle through which the input image needs to be rotated to be
     * upright. Range of valid values: 0, 90, 180, 270
     * @param tensorWidth return tensor width, must be positive
     * @param tensorHeight return tensor height, must be positive
     * @param normMeanRGB means for RGB channels normalization, length must equal 3, RGB order
     * @param normStdRGB standard deviation for RGB channels normalization, length must equal 3, RGB
     * order
     */
    @JvmOverloads
    fun imageYUV420CenterCropToFloat32Tensor(
        image: Image,
        rotateCWDegrees: Int,
        tensorWidth: Int,
        tensorHeight: Int,
        normMeanRGB: FloatArray,
        normStdRGB: FloatArray,
        memoryFormat: MemoryFormat = MemoryFormat.CONTIGUOUS
    ): Tensor {
        require(image.format == ImageFormat.YUV_420_888) {
            String.format(
                Locale.US, "Image format %d != ImageFormat.YUV_420_888", image.format
            )
        }

        checkNormMeanArg(normMeanRGB)
        checkNormStdArg(normStdRGB)
        checkRotateCWDegrees(rotateCWDegrees)
        checkTensorSize(tensorWidth, tensorHeight)

        val floatBuffer = Tensor.allocateFloatBuffer(3 * tensorWidth * tensorHeight)
        imageYUV420CenterCropToFloatBuffer(
            image,
            rotateCWDegrees,
            tensorWidth,
            tensorHeight,
            normMeanRGB,
            normStdRGB,
            floatBuffer,
            0,
            memoryFormat
        )
        return Tensor.fromBlob(
            floatBuffer,
            longArrayOf(1, 3, tensorHeight.toLong(), tensorWidth.toLong()),
            memoryFormat
        )
    }

    /**
     * Writes tensor content from specified [Image], doing optional rotation,
     * scaling (nearest) and center cropping to specified [FloatBuffer] with specified
     * offset.
     *
     * @param image [Image] as a source for Tensor data
     * @param rotateCWDegrees Clockwise angle through which the input image needs to be rotated to be
     * upright. Range of valid values: 0, 90, 180, 270
     * @param tensorWidth return tensor width, must be positive
     * @param tensorHeight return tensor height, must be positive
     * @param normMeanRGB means for RGB channels normalization, length must equal 3, RGB order
     * @param normStdRGB standard deviation for RGB channels normalization, length must equal 3, RGB
     * order
     * @param outBuffer Output buffer, where tensor content will be written
     * @param outBufferOffset Output buffer offset with which tensor content will be written
     */
    @JvmOverloads
    fun imageYUV420CenterCropToFloatBuffer(
        image: Image,
        rotateCWDegrees: Int,
        tensorWidth: Int,
        tensorHeight: Int,
        normMeanRGB: FloatArray,
        normStdRGB: FloatArray,
        outBuffer: FloatBuffer,
        outBufferOffset: Int,
        memoryFormat: MemoryFormat? = MemoryFormat.CONTIGUOUS
    ) {
        checkOutBufferCapacity(outBuffer, outBufferOffset, tensorWidth, tensorHeight)

        require(image.format == ImageFormat.YUV_420_888) {
            String.format(
                Locale.US, "Image format %d != ImageFormat.YUV_420_888", image.format
            )
        }

        checkNormMeanArg(normMeanRGB)
        checkNormStdArg(normStdRGB)
        checkRotateCWDegrees(rotateCWDegrees)
        checkTensorSize(tensorWidth, tensorHeight)

        val planes = image.planes
        val Y = planes[0]
        val U = planes[1]
        val V = planes[2]

        var memoryFormatJniCode = 0
        if (MemoryFormat.CONTIGUOUS == memoryFormat) {
            memoryFormatJniCode = 1
        } else if (MemoryFormat.CHANNELS_LAST == memoryFormat) {
            memoryFormatJniCode = 2
        }

        NativePeer.imageYUV420CenterCropToFloatBuffer(
            Y.buffer,
            Y.rowStride,
            Y.pixelStride,
            U.buffer,
            V.buffer,
            U.rowStride,
            U.pixelStride,
            image.width,
            image.height,
            rotateCWDegrees,
            tensorWidth,
            tensorHeight,
            normMeanRGB,
            normStdRGB,
            outBuffer,
            outBufferOffset,
            memoryFormatJniCode
        )
    }

    private fun checkOutBufferCapacity(
        outBuffer: FloatBuffer, outBufferOffset: Int, tensorWidth: Int, tensorHeight: Int
    ) {
        check(outBufferOffset + 3 * tensorWidth * tensorHeight <= outBuffer.capacity()) { "Buffer underflow" }
    }

    private fun checkTensorSize(tensorWidth: Int, tensorHeight: Int) {
        require(!(tensorHeight <= 0 || tensorWidth <= 0)) { "tensorHeight and tensorWidth must be positive" }
    }

    private fun checkRotateCWDegrees(rotateCWDegrees: Int) {
        require(!(rotateCWDegrees != 0 && rotateCWDegrees != 90 && rotateCWDegrees != 180 && rotateCWDegrees != 270)) { "rotateCWDegrees must be one of 0, 90, 180, 270" }
    }

    private fun checkNormStdArg(normStdRGB: FloatArray) {
        require(normStdRGB.size == 3) { "normStdRGB length must be 3" }
    }

    private fun checkNormMeanArg(normMeanRGB: FloatArray) {
        require(normMeanRGB.size == 3) { "normMeanRGB length must be 3" }
    }

    private object NativePeer {
        init {
            if (!NativeLoader.isInitialized()) {
                NativeLoader.init(SystemDelegate())
            }
            NativeLoader.loadLibrary("pytorch_vision_jni")
        }

        external fun imageYUV420CenterCropToFloatBuffer(
            yBuffer: ByteBuffer?,
            yRowStride: Int,
            yPixelStride: Int,
            uBuffer: ByteBuffer?,
            vBuffer: ByteBuffer?,
            uvRowStride: Int,
            uvPixelStride: Int,
            imageWidth: Int,
            imageHeight: Int,
            rotateCWDegrees: Int,
            tensorWidth: Int,
            tensorHeight: Int,
            normMeanRgb: FloatArray?,
            normStdRgb: FloatArray?,
            outBuffer: Buffer?,
            outBufferOffset: Int,
            memoryFormatJniCode: Int
        )
    }
}
