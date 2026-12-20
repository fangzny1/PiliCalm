package com.example.pilinara

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.LongBuffer
import java.text.Normalizer
import kotlin.math.exp

/**
 * CalmFeed on-device inference engine for PiliNara (Android).
 *
 * Execution Provider fallback chain:
 *   Tier 1: QNNExecutionProvider (Qualcomm NPU HTP, static shape required)
 *   Tier 2: XnnpackExecutionProvider (ARM NEON CPU acceleration)
 *   Tier 3: CPUExecutionProvider (universal fallback)
 *
 * Never throws/crashes if NPU drivers or QNN EP are unavailable.
 */
class CalmFeedEngine(
    private val context: Context,
    private val modelAssetName: String = "calmfeed/model_int8.onnx",
    private val vocabAssetName: String = "calmfeed/vocab.txt",
    private val seqLen: Int = 64,
    preferNpu: Boolean = false, // Single-item default: XNNPACK CPU avoids NPU wake-up overhead
) {
    private val tag = "CalmFeedEngine"
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val vocab: Map<String, Int> = loadVocab()
    private val padId = vocab["[PAD]"] ?: 0
    private val unkId = vocab["[UNK]"] ?: 100
    private val clsId = vocab["[CLS]"] ?: 101
    private val sepId = vocab["[SEP]"] ?: 102

    var activeProvider: String = "none"
        private set
    val fallbackLog = mutableListOf<String>()

    private val session: OrtSession = createSessionWithFallback(preferNpu)

    private fun ensureAssetCopied(assetPath: String): File {
        val outFile = File(context.filesDir, assetPath)
        if (!outFile.exists() || outFile.length() == 0L) {
            outFile.parentFile?.mkdirs()
            context.assets.open(assetPath).use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return outFile
    }

    private fun loadVocab(): Map<String, Int> {
        val map = HashMap<String, Int>(22000)
        context.assets.open(vocabAssetName).bufferedReader(Charsets.UTF_8).useLines { lines ->
            var idx = 0
            lines.forEach { raw ->
                map[raw] = idx++
            }
        }
        return map
    }

    private fun createSessionWithFallback(preferNpu: Boolean): OrtSession {
        val modelFile = ensureAssetCopied(modelAssetName)
        var lastError: Throwable? = null

        // Tier 1: Qualcomm QNN HTP (NPU)
        if (preferNpu) {
            try {
                val opts = OrtSession.SessionOptions()
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.addQnn(mapOf("backend_path" to "libQnnHtp.so"))
                val sess = env.createSession(modelFile.absolutePath, opts)
                activeProvider = "QNNExecutionProvider"
                Log.i(tag, "Initialized CalmFeed with QNNExecutionProvider")
                return sess
            } catch (t: Throwable) {
                lastError = t
                fallbackLog.add("fallback from QNN: ${t.message}")
                Log.w(tag, "QNN unavailable, falling back to XNNPACK", t)
            }
        }

        // Tier 2: XNNPACK (ARM NEON CPU)
        try {
            val opts = OrtSession.SessionOptions()
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.setIntraOpNumThreads(2)
            opts.addXnnpack(mapOf("intra_op_num_threads" to "2"))
            val sess = env.createSession(modelFile.absolutePath, opts)
            activeProvider = "XnnpackExecutionProvider"
            Log.i(tag, "Initialized CalmFeed with XnnpackExecutionProvider")
            return sess
        } catch (t: Throwable) {
            lastError = t
            fallbackLog.add("fallback from XNNPACK: ${t.message}")
            Log.w(tag, "XNNPACK unavailable, falling back to default CPU", t)
        }

        // Tier 3: Default CPU fallback
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(2)
        val sess = env.createSession(modelFile.absolutePath, opts)
        activeProvider = "CPUExecutionProvider"
        Log.i(tag, "Initialized CalmFeed with CPUExecutionProvider (last fallback=${lastError?.message})")
        return sess
    }

    private fun isChineseChar(cp: Int): Boolean =
        (cp in 0x4E00..0x9FFF) ||
            (cp in 0x3400..0x4DBF) ||
            (cp in 0xF900..0xFAFF)

    private fun isPunctuation(ch: Char): Boolean {
        val cp = ch.code
        if (cp in 33..47 || cp in 58..64 || cp in 91..96 || cp in 123..126) return true
        val type = Character.getType(ch)
        return type == Character.CONNECTOR_PUNCTUATION.toInt() ||
            type == Character.DASH_PUNCTUATION.toInt() ||
            type == Character.END_PUNCTUATION.toInt() ||
            type == Character.FINAL_QUOTE_PUNCTUATION.toInt() ||
            type == Character.INITIAL_QUOTE_PUNCTUATION.toInt() ||
            type == Character.OTHER_PUNCTUATION.toInt() ||
            type == Character.START_PUNCTUATION.toInt()
    }

    private fun wordPiece(token: String): List<String> {
        if (token.length > 100) return listOf("[UNK]")
        val out = mutableListOf<String>()
        var start = 0
        while (start < token.length) {
            var end = token.length
            var found: String? = null
            while (start < end) {
                val sub = if (start > 0) "##${token.substring(start, end)}" else token.substring(start, end)
                if (vocab.containsKey(sub)) {
                    found = sub
                    break
                }
                end--
            }
            if (found == null) return listOf("[UNK]")
            out.add(found)
            start = end
        }
        return out
    }

    private fun tokenizeToIds(text: String): Pair<LongArray, LongArray> {
        val sb = StringBuilder()
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            val charCount = Character.charCount(cp)
            val ch = text.substring(i, i + charCount)
            when {
                cp == 0 || cp == 0xFFFD || Character.isISOControl(cp) -> Unit
                Character.isWhitespace(cp) -> sb.append(' ')
                isChineseChar(cp) -> sb.append(' ').append(ch).append(' ')
                else -> sb.append(ch)
            }
            i += charCount
        }

        val pieces = mutableListOf<String>()
        for (rawTok in sb.toString().trim().split(Regex("\\s+"))) {
            if (rawTok.isEmpty()) continue
            val lower = Normalizer.normalize(rawTok.lowercase(), Normalizer.Form.NFD)
                .filter { Character.getType(it) != Character.NON_SPACING_MARK.toInt() }
            val current = StringBuilder()
            for (ch in lower) {
                if (isPunctuation(ch)) {
                    if (current.isNotEmpty()) {
                        pieces.addAll(wordPiece(current.toString()))
                        current.setLength(0)
                    }
                    pieces.addAll(wordPiece(ch.toString()))
                } else {
                    current.append(ch)
                }
            }
            if (current.isNotEmpty()) {
                pieces.addAll(wordPiece(current.toString()))
            }
            if (pieces.size >= seqLen - 2) break
        }

        val ids = LongArray(seqLen) { padId.toLong() }
        val mask = LongArray(seqLen) { 0L }
        val limit = minOf(pieces.size, seqLen - 2)
        ids[0] = clsId.toLong()
        mask[0] = 1L
        for (idx in 0 until limit) {
            ids[idx + 1] = (vocab[pieces[idx]] ?: unkId).toLong()
            mask[idx + 1] = 1L
        }
        ids[limit + 1] = sepId.toLong()
        mask[limit + 1] = 1L
        return ids to mask
    }

    fun scoreTitle(title: String): Map<String, Any> {
        val (ids, mask) = tokenizeToIds(title)
        val shape = longArrayOf(1L, seqLen.toLong())
        val t0 = System.nanoTime()
        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape).use { idTensor ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape).use { maskTensor ->
                session.run(mapOf("input_ids" to idTensor, "attention_mask" to maskTensor)).use { results ->
                    val logits = (results[0].value as Array<FloatArray>)[0]
                    val maxL = maxOf(logits[0], logits[1])
                    val e0 = exp((logits[0] - maxL).toDouble())
                    val e1 = exp((logits[1] - maxL).toDouble())
                    val prob = (e1 / (e0 + e1)).toFloat()
                    val latencyMs = (System.nanoTime() - t0) / 1_000_000.0
                    val action = when {
                        prob < 0.60f -> "show"
                        prob <= 0.85f -> "fold"
                        else -> "hide"
                    }
                    return mapOf(
                        "score" to prob.toDouble(),
                        "action" to action,
                        "latencyMs" to latencyMs,
                        "provider" to activeProvider,
                    )
                }
            }
        }
    }

    fun scoreBatch(titles: List<String>): List<Map<String, Any>> = titles.map { scoreTitle(it) }

    fun runSelfTest(iters: Int = 50): Map<String, Any> {
        val samples = listOf(
            "国家统计局公布前三季度GDP同比增长数据",
            "实测三款百元耳机，到底哪款更适合通勤？",
            "某些人真是又蠢又坏，稍微动动脑子行不行？",
            "笑死，这下某群体又要集体破防跳脚了",
        )
        val results = samples.map { t ->
            val r = scoreTitle(t)
            Log.i(tag, "SELFTEST title=\"$t\" score=${String.format("%.4f", r["score"])} action=${r["action"]} lat=${String.format("%.2f", r["latencyMs"])}ms")
            r
        }
        repeat(10) { scoreTitle(samples[0]) }
        val times = (0 until iters).map { scoreTitle(samples[0])["latencyMs"] as Double }.sorted()
        val mean = times.average()
        val p50 = times[times.size / 2]
        val p95 = times[(times.size * 0.95).toInt().coerceAtMost(times.lastIndex)]
        Log.i(
            tag,
            "BENCH provider=$activeProvider iters=$iters mean=${String.format("%.3f", mean)}ms p50=${String.format("%.3f", p50)}ms p95=${String.format("%.3f", p95)}ms fallback=$fallbackLog",
        )
        return mapOf(
            "provider" to activeProvider,
            "meanMs" to mean,
            "p50Ms" to p50,
            "p95Ms" to p95,
            "fallbackLog" to fallbackLog,
            "samples" to results,
        )
    }

    fun close() {
        session.close()
    }
}
