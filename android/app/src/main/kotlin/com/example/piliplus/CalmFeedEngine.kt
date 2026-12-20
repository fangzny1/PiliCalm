package com.example.piliplus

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
 * CalmFeed 2-head multi-label on-device inference engine for PiliPlus (Android).
 *
 * Outputs two independent calibrated probabilities from a SINGLE forward pass:
 *   - Head 0 (`rageScore`):    引战 / 群体对立 / 情绪煽动 / 阴阳怪气带节奏
 *   - Head 1 (`anxietyScore`): 贩卖焦虑 / 恐慌引流 / 卖课搞钱钩子
 *
 * Execution Provider fallback chain:
 *   Tier 1: QNNExecutionProvider (optional, static shape)
 *   Tier 2: CPUExecutionProvider (4 threads) - measured 2.08ms on SM8650 INT8
 *   Tier 3: XnnpackExecutionProvider (4 threads) fallback
 */
class CalmFeedEngine(
    private val context: Context,
    private val modelAssetName: String = "calmfeed/model_int8.onnx",
    private val vocabAssetName: String = "calmfeed/vocab.txt",
    private val seqLen: Int = 64,
    preferNpu: Boolean = false,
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
        val stampFile = File(context.filesDir, "$assetPath.apk_ts")
        val apkUpdateTime = try {
            context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime.toString()
        } catch (_: Throwable) {
            "unknown"
        }
        val currentStamp = if (stampFile.exists()) stampFile.readText().trim() else ""
        if (!outFile.exists() || outFile.length() == 0L || currentStamp != apkUpdateTime) {
            outFile.parentFile?.mkdirs()
            context.assets.open(assetPath).use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
            stampFile.writeText(apkUpdateTime)
        }
        return outFile
    }

    private fun loadVocab(): Map<String, Int> {
        val map = HashMap<String, Int>(22000)
        context.assets.open(vocabAssetName).bufferedReader(Charsets.UTF_8).useLines { lines ->
            var idx = 0
            lines.forEach { raw -> map[raw] = idx++ }
        }
        return map
    }

    private fun createSessionWithFallback(preferNpu: Boolean): OrtSession {
        val modelFile = ensureAssetCopied(modelAssetName)
        var lastError: Throwable? = null

        if (preferNpu) {
            try {
                val opts = OrtSession.SessionOptions()
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.addQnn(mapOf("backend_path" to "libQnnHtp.so"))
                val sess = env.createSession(modelFile.absolutePath, opts)
                activeProvider = "QNNExecutionProvider"
                return sess
            } catch (t: Throwable) {
                lastError = t
                fallbackLog.add("fallback from QNN: ${t.message}")
            }
        }

        try {
            val opts = OrtSession.SessionOptions()
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.setIntraOpNumThreads(4)
            val sess = env.createSession(modelFile.absolutePath, opts)
            activeProvider = "CPUExecutionProvider(4t)"
            return sess
        } catch (t: Throwable) {
            lastError = t
            fallbackLog.add("fallback from CPU(4t): ${t.message}")
        }

        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(4)
        opts.addXnnpack(mapOf("intra_op_num_threads" to "4"))
        val sess = env.createSession(modelFile.absolutePath, opts)
        activeProvider = "XnnpackExecutionProvider(4t)"
        Log.i(tag, "Initialized with XNNPACK fallback: ${lastError?.message}")
        return sess
    }

    private fun isChineseChar(cp: Int): Boolean =
        (cp in 0x4E00..0x9FFF) || (cp in 0x3400..0x4DBF) || (cp in 0xF900..0xFAFF)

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
            if (current.isNotEmpty()) pieces.addAll(wordPiece(current.toString()))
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

    private fun sigmoid(x: Float): Double {
        val clamped = x.coerceIn(-30f, 30f).toDouble()
        return 1.0 / (1.0 + exp(-clamped))
    }

    fun scoreTitle(title: String): Map<String, Any> {
        val (ids, mask) = tokenizeToIds(title)
        val shape = longArrayOf(1L, seqLen.toLong())
        val t0 = System.nanoTime()
        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape).use { idTensor ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape).use { maskTensor ->
                session.run(mapOf("input_ids" to idTensor, "attention_mask" to maskTensor)).use { results ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = (results[0].value as Array<FloatArray>)[0]
                    val rageScore = sigmoid(logits[0])
                    val anxietyScore = if (logits.size > 1) sigmoid(logits[1]) else 0.0
                    val latencyMs = (System.nanoTime() - t0) / 1_000_000.0
                    return mapOf(
                        "rageScore" to rageScore,
                        "anxietyScore" to anxietyScore,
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
            "火腿炒蛋超详细教程！做法简单巨好吃",
            "尊界V800刹车踏板召回后，XX粉彻底破防无法接受回旋镖",
            "普通人再不醒悟就完了！35岁失业潮来临，副业月入过万底层逻辑",
            "国家统计局公布前三季度GDP同比增长数据",
        )
        val results = samples.map { scoreTitle(it) }
        repeat(10) { scoreTitle(samples[0]) }
        val times = (0 until iters).map { scoreTitle(samples[0])["latencyMs"] as Double }.sorted()
        return mapOf(
            "provider" to activeProvider,
            "meanMs" to times.average(),
            "p50Ms" to times[times.size / 2],
            "p95Ms" to times[(times.size * 0.95).toInt().coerceAtMost(times.lastIndex)],
            "fallbackLog" to fallbackLog,
            "samples" to results,
        )
    }

    fun close() {
        session.close()
    }
}
