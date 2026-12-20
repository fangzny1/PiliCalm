package com.example.piliplus

import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.view.WindowManager.LayoutParams
import com.ryanheise.audioservice.AudioServiceActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors

class MainActivity : AudioServiceActivity() {
    private lateinit var calmFeedChannel: MethodChannel
    private val calmFeedExecutor = Executors.newSingleThreadExecutor()
    @Volatile
    private var calmFeedEngine: CalmFeedEngine? = null

    private fun getOrInitCalmFeed(): CalmFeedEngine {
        calmFeedEngine?.let { return it }
        synchronized(this) {
            calmFeedEngine?.let { return it }
            val engine = CalmFeedEngine(applicationContext, preferNpu = false)
            calmFeedEngine = engine
            return engine
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        calmFeedChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "CalmFeed")
        calmFeedChannel.setMethodCallHandler { call, result ->
            when (call.method) {
                "scoreTitle" -> {
                    val title = call.argument<String>("title") ?: ""
                    calmFeedExecutor.execute {
                        try {
                            val res = getOrInitCalmFeed().scoreTitle(title)
                            runOnUiThread { result.success(res) }
                        } catch (t: Throwable) {
                            runOnUiThread {
                                result.success(
                                    mapOf(
                                        "rageScore" to 0.0,
                                        "anxietyScore" to 0.0,
                                        "latencyMs" to 0.0,
                                        "provider" to "error:${t.message}",
                                    )
                                )
                            }
                        }
                    }
                }
                "scoreBatch" -> {
                    val titles = call.argument<List<String>>("titles") ?: emptyList()
                    calmFeedExecutor.execute {
                        try {
                            val res = getOrInitCalmFeed().scoreBatch(titles)
                            runOnUiThread { result.success(res) }
                        } catch (t: Throwable) {
                            runOnUiThread {
                                result.success(
                                    titles.map {
                                        mapOf(
                                            "rageScore" to 0.0,
                                            "anxietyScore" to 0.0,
                                            "latencyMs" to 0.0,
                                            "provider" to "error:${t.message}",
                                        )
                                    }
                                )
                            }
                        }
                    }
                }
                "getStatus" -> {
                    calmFeedExecutor.execute {
                        try {
                            val engine = getOrInitCalmFeed()
                            runOnUiThread {
                                result.success(
                                    mapOf(
                                        "activeProvider" to engine.activeProvider,
                                        "fallbackLog" to engine.fallbackLog,
                                    )
                                )
                            }
                        } catch (t: Throwable) {
                            runOnUiThread {
                                result.success(
                                    mapOf(
                                        "activeProvider" to "unavailable",
                                        "fallbackLog" to listOf(t.message ?: "init failed"),
                                    )
                                )
                            }
                        }
                    }
                }
                "selfTest" -> {
                    calmFeedExecutor.execute {
                        try {
                            val res = getOrInitCalmFeed().runSelfTest(50)
                            runOnUiThread { result.success(res) }
                        } catch (t: Throwable) {
                            runOnUiThread { result.success(mapOf("error" to (t.message ?: "failed"))) }
                        }
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    override fun onDestroy() {
        calmFeedExecutor.shutdown()
        calmFeedEngine?.close()
        calmFeedEngine = null
        super.onDestroy()
    }
    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        if (AndroidHelper.isFoldable) {
            AndroidHelper.ToDart.onConfigurationChanged?.run()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes.layoutInDisplayCutoutMode =
                LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
    }

    override fun onUserLeaveHint() {
        super.onUserLeaveHint()
        AndroidHelper.ToDart.onUserLeaveHint?.run()
    }

    override fun onPictureInPictureModeChanged(isInPictureInPictureMode: Boolean, newConfig: Configuration?) {
        super.onPictureInPictureModeChanged(isInPictureInPictureMode, newConfig)
        AndroidHelper.isPipMode = isInPictureInPictureMode
    }
}
