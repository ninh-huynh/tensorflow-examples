/*
 * Copyright 2022 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *             http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.tensorflow.lite.examples.digitclassification

import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class DigitClassifierHelper(
    var threshold: Float = 0.5f,
    var numThreads: Int = 2,
    var maxResults: Int = 3,
    var currentDelegate: Int = 0,
    val context: Context,
    val digitClassifierListener: DigitClassifierListener?
) {

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private var nnApiDelegate: NnApiDelegate? = null

    private var inputImageWidth: Int = 0 // Inferred from TF Lite model.
    private var inputImageHeight: Int = 0 // Inferred from TF Lite model.
    private var inputChannels: Int = 0 // Inferred from TF Lite model (1 or 3).
    private var modelInputSize: Int = 0 // Inferred from TF Lite model.
    private var outputClassesCount: Int = OUTPUT_CLASSES_COUNT

    init {
        setupDigitClassifier()
    }

    fun clearDigitClassifier() {
        interpreter?.close()
        interpreter = null
        gpuDelegate?.close()
        gpuDelegate = null
        nnApiDelegate?.close()
        nnApiDelegate = null
    }

    private fun setupDigitClassifier() {
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
        }

        when (currentDelegate) {
            DELEGATE_CPU -> {
                // Default
            }
            DELEGATE_GPU -> {
                val compatList = CompatibilityList()
                if (compatList.isDelegateSupportedOnThisDevice) {
                    gpuDelegate = GpuDelegate(compatList.bestOptionsForThisDevice).also {
                        options.addDelegate(it)
                    }
                } else {
                    digitClassifierListener?.onError(
                        "GPU is not supported on this device"
                    )
                }
            }
            DELEGATE_NNAPI -> {
                nnApiDelegate = NnApiDelegate().also {
                    options.addDelegate(it)
                }
            }
        }

        try {
            val model = loadModelFile(context.assets, MODEL_FILE)
            val tflite = Interpreter(model, options)

            // Read input and output shapes from the model file.
            val inputShape = tflite.getInputTensor(0).shape()
            inputImageHeight = inputShape[1]
            inputImageWidth = inputShape[2]
            inputChannels = if (inputShape.size >= 4) inputShape[3] else 1
            modelInputSize = FLOAT_TYPE_SIZE * inputImageWidth * inputImageHeight * inputChannels

            val outputShape = tflite.getOutputTensor(0).shape()
            if (outputShape.size >= 2) {
                outputClassesCount = outputShape[1]
            }

            interpreter = tflite
        } catch (e: IOException) {
            digitClassifierListener?.onError(
                "Digit classifier failed to initialize. See error logs for details"
            )
            Log.e(TAG, "TFLite failed to load model with error: ${e.message}")
        } catch (e: RuntimeException) {
            digitClassifierListener?.onError(
                "Digit classifier failed to initialize. See error logs for details"
            )
            Log.e(TAG, "TFLite failed to initialize interpreter: ${e.message}")
        }
    }

    @Throws(IOException::class)
    private fun loadModelFile(assetManager: AssetManager, filename: String): ByteBuffer {
        assetManager.openFd(filename).use { fileDescriptor ->
            FileInputStream(fileDescriptor.fileDescriptor).use { inputStream ->
                val fileChannel = inputStream.channel
                val startOffset = fileDescriptor.startOffset
                val declaredLength = fileDescriptor.declaredLength
                return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
            }
        }
    }

    fun classify(image: Bitmap) {
        if (interpreter == null) {
            setupDigitClassifier()
        }
        val tflite = interpreter ?: return

        // Inference time is the difference between the system time at the
        // start and finish of the process.
        var inferenceTime = SystemClock.uptimeMillis()

        // Pre-processing: resize the input image to match the model input shape.
        val resizedImage = Bitmap.createScaledBitmap(
            image,
            inputImageWidth,
            inputImageHeight,
            true
        )
        val byteBuffer = convertBitmapToByteBuffer(resizedImage)

        // Define an array to store the model output.
        val output = Array(1) { FloatArray(outputClassesCount) }

        // Run inference with the input data.
        tflite.run(byteBuffer, output)

        // Post-processing: filter by threshold, sort descending, and cap at maxResults.
        val results = output[0]
            .mapIndexed { index, score ->
                ClassificationResult(label = index.toString(), score = score)
            }
            .filter { it.score >= threshold }
            .sortedByDescending { it.score }
            .take(maxResults)

        inferenceTime = SystemClock.uptimeMillis() - inferenceTime
        digitClassifierListener?.onResults(results, inferenceTime)
    }

    private fun convertBitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(modelInputSize)
        byteBuffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputImageWidth * inputImageHeight)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        for (pixelValue in pixels) {
            val r = (pixelValue shr 16) and 0xFF
            val g = (pixelValue shr 8) and 0xFF
            val b = pixelValue and 0xFF

            if (inputChannels == 1) {
                // Convert RGB to grayscale and normalize pixel value to [0..1].
                val normalizedPixelValue = (r + g + b) / 3.0f / 255.0f
                byteBuffer.putFloat(normalizedPixelValue)
            } else {
                // Normalize each RGB channel to [0..1] (matches mnist_metadata.tflite [1, 28, 28, 3]).
                byteBuffer.putFloat(r / 255.0f)
                byteBuffer.putFloat(g / 255.0f)
                byteBuffer.putFloat(b / 255.0f)
            }
        }

        return byteBuffer
    }

    data class ClassificationResult(
        val label: String,
        val score: Float
    )

    interface DigitClassifierListener {
        fun onError(error: String)
        fun onResults(
            results: List<ClassificationResult>?,
            inferenceTime: Long
        )
    }

    companion object {
        const val DELEGATE_CPU = 0
        const val DELEGATE_GPU = 1
        const val DELEGATE_NNAPI = 2

        private const val TAG = "DigitClassifierHelper"
        private const val MODEL_FILE = "mnist.tflite"
        private const val FLOAT_TYPE_SIZE = 4
        private const val OUTPUT_CLASSES_COUNT = 10
    }
}
