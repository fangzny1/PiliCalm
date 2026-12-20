package com.example.calmfeedbench

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.widget.ScrollView
import android.widget.TextView
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.LongBuffer
import java.util.concurrent.Executors

class BenchActivity : Activity() {
    private val executor = Executors.newSingleThreadExecutor()

    private fun ensureAsset(assetPath: String): File {
        val outFile = File(applicationContext.filesDir, assetPath)
        if (!outFile.exists() || outFile.length() == 0L) {
            outFile.parentFile?.mkdirs()
            applicationContext.assets.open(assetPath).use { inp ->
                outFile.outputStream().use { out -> inp.copyTo(out) }
            }
        }
        return outFile
    }

    private fun benchOne(
        env: OrtEnvironment,
        modelPath: String,
        label: String,
        ep: String,
        threads: Int,
        iters: Int = 60,
    ): String {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(threads)
        var actualEp = ep
        try {
            when (ep) {
                "xnnpack" -> opts.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                "cpu" -> Unit
            }
        } catch (t: Throwable) {
            actualEp = "cpu(fallback)"
        }
        env.createSession(modelPath, opts).use { sess ->
            val ids = LongArray(64) { if (it == 0) 101L else if (it < 20) (1000L + it) else 0L }
            val mask = LongArray(64) { if (it < 20) 1L else 0L }
            val shape = longArrayOf(1L, 64L)
            OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape).use { idT ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape).use { maskT ->
                    val inputs = mapOf("input_ids" to idT, "attention_mask" to maskT)
                    repeat(15) { sess.run(inputs).close() }
                    val times = (0 until iters).map {
                        val t0 = System.nanoTime()
                        sess.run(inputs).close()
                        (System.nanoTime() - t0) / 1_000_000.0
                    }.sorted()
                    val mean = times.average()
                    val p50 = times[times.size / 2]
                    val p95 = times[(times.size * 0.95).toInt().coerceAtMost(times.lastIndex)]
                    return "$label [$actualEp/${threads}t]: mean=${String.format("%.2f", mean)}ms p50=${String.format("%.2f", p50)}ms p95=${String.format("%.2f", p95)}ms"
                }
            }
        }
    }

    private fun appVersionName(): String = try {
        packageManager.getPackageInfo(packageName, 0).versionName ?: "?"
    } catch (t: Throwable) {
        "?"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val versionName = appVersionName()
        val tv = TextView(this).apply {
            setPadding(36, 80, 36, 80)
            textSize = 13f
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor("#111318"))
            text = "CalmFeed v$versionName\nRunning SM8650 latency matrix...\n"
        }
        setContentView(ScrollView(this).apply {
            setBackgroundColor(Color.parseColor("#111318"))
            addView(tv)
        })

        executor.execute {
            try {
                val env = OrtEnvironment.getEnvironment()
                val int8 = ensureAsset("calmfeed/model_int8.onnx").absolutePath
                val fp32 = ensureAsset("calmfeed/model_fp32.onnx").absolutePath
                val lines = mutableListOf("CalmFeed v$versionName — SM8650 Latency Matrix (60 iters)", "")
                val configs = listOf(
                    Triple("INT8", "xnnpack", 2),
                    Triple("INT8", "xnnpack", 4),
                    Triple("INT8", "cpu", 1),
                    Triple("INT8", "cpu", 2),
                    Triple("INT8", "cpu", 4),
                    Triple("FP32", "xnnpack", 2),
                    Triple("FP32", "xnnpack", 4),
                    Triple("FP32", "cpu", 1),
                    Triple("FP32", "cpu", 2),
                    Triple("FP32", "cpu", 4),
                )
                for ((fmt, ep, t) in configs) {
                    val mPath = if (fmt == "INT8") int8 else fp32
                    val line = benchOne(env, mPath, fmt, ep, t)
                    lines.add(line)
                    Log.i("CalmFeedBench", line)
                    val cur = lines.joinToString("\n")
                    runOnUiThread { tv.text = cur }
                }
                lines.add("")
                lines.add("DONE")
                runOnUiThread { tv.text = lines.joinToString("\n") }
            } catch (t: Throwable) {
                runOnUiThread { tv.text = "ERR: ${t.stackTraceToString()}" }
            }
        }
    }

    override fun onDestroy() {
        executor.shutdown()
        super.onDestroy()
    }
}
