-keep class com.example.piliplus.AndroidHelper { public *; }
-keep class com.example.piliplus.AndroidHelper$ToDart { public *; }

# ONNX Runtime 的 Java API 由 libonnxruntime4j_jni.so 按硬编码类名反射调用
# (FindClass/GetMethodID，如 ai/onnxruntime/TensorInfo)，R8 改名后 FindClass 返回
# null，ART 会以 "JNI DETECTED ERROR IN APPLICATION: java_class == null" 直接
# abort 进程（SIGABRT），Kotlin 侧 try/catch 无法拦截。
-keep class ai.onnxruntime.** { *; }
