# PiliNara 集成 CalmFeed「一键过滤节奏」落地指南

本指南基于已克隆的 `E:\AI\PiliNara`（`Starfallan/PiliNara`）实际源码结构整理。

## 1. 已验证的环境前置条件

- **目标真机**：`NX721J`（nubia Z60 Ultra，`SM8650` / 骁龙 8 Gen 3，Android 15 / API 35，`arm64-v8a`，15G RAM）。
- **已导出模型产物**：
  - `E:\AI\CalmFeed\artifacts\onnx\model_int8.onnx`（**25.94 MB**，静态输入 `[1, 64]`）
  - `E:\AI\CalmFeed\artifacts\onnx\model_int8_b8.onnx`（**25.94 MB**，静态输入 `[8, 64]`，供批量预刷 QNN NPU 使用）
  - `E:\AI\CalmFeed\artifacts\onnx\vocab.txt`（已与 `hfl/minirbt-h256` 的 `BertTokenizer` 完成 12/12 精确对齐）
- **构建版本注意**：本机 Flutter 为 `3.44.2` / Dart `3.12.2`，而 `PiliNara/pubspec.yaml` 要求 `flutter: 3.47.9` / `sdk: ">=3.13.0"`。在真机编译 APK 前，需要先执行 `flutter upgrade`（挂代理 `127.0.0.1:10808`）或使用匹配版本 Flutter SDK。

## 2. Android 原生侧改动（3 个文件）

1. **拷贝模型资源**：
   - `E:\AI\CalmFeed\artifacts\onnx\model_int8.onnx` -> `E:\AI\PiliNara\android\app\src\main\assets\calmfeed\model_int8.onnx`
   - `E:\AI\CalmFeed\artifacts\onnx\vocab.txt` -> `E:\AI\PiliNara\android\app\src\main\assets\calmfeed\vocab.txt`
   - `E:\AI\CalmFeed\runtime\android\CalmFeedEngine.kt` -> `E:\AI\PiliNara\android\app\src\main\kotlin\com\example\pilinara\CalmFeedEngine.kt`

2. **`android/app/build.gradle.kts` 添加依赖**：
   ```kotlin
   dependencies {
       implementation("com.microsoft.onnxruntime:onnxruntime-android:1.21.0")
       // 若需启用 Tier 1 高通 QNN HTP NPU，替换为 onnxruntime-android-qnn
       // implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.21.0")
   }
   ```
   > 权衡建议：当前模型 INT8 单条推理在桌面 CPU 上仅 `1.8ms`，在 `SM8650` XNNPACK（ARM NEON）上通常也在 `2–5ms`。单条建议默认 `preferNpu = false`（走 XNNPACK），仅批量预刷（Batch >= 8）开启 QNN NPU 以免引入 HTP 唤醒开销。

3. **`MainActivity.kt` 注册 `"CalmFeed"` MethodChannel**：
   - 方法 `scoreTitle(title: String)` -> `{score, action, latencyMs, provider}`
   - 方法 `scoreBatch(titles: List<String>)` -> `List<Map>`
   - 方法 `getStatus()` -> `{activeProvider, fallbackLog}`
   - 失败/降级：内部捕获所有异常，永远返回 `show` 兜底，严禁崩溃。

## 3. Flutter / Dart 侧改动（最小侵入）

1. **新增 `lib/services/calm_feed_service.dart`**：封装 `MethodChannel('CalmFeed')`，并暴露内存开关 `enabled` 与三级阈值（`<0.60` 展示、`0.60–0.85` 灰字折叠、`>0.85` 隐藏并记入本地“已过滤列表”）。
2. **`lib/pages/rcmd/controller.dart`**：在 `customGetData()` 返回 `Success(merged)` 后、写入 `_pendingVideos` 前，当「一键过滤节奏」开关开启时异步调用 `CalmFeedService.scoreBatch(titles)` 给每条视频打分并标注/过滤（不阻塞主线程 UI）。
3. **`lib/pages/setting/models/recommend_settings.dart`**：在现有 `banWordForRecommend` 下方增加一个 `SwitchModel`（「一键过滤引战/带节奏标题（CalmFeed 端侧）」）以及“查看已过滤/误杀列表”入口。
4. **`lib/utils/recommend_filter.dart`**：保持原有关键词/黑名单/白名单逻辑不变，**白名单与已关注 UP 默认豁免** CalmFeed 过滤，进一步降低误杀体感。

## 4. 下一步数据扩张建议（达到 <5% 误杀上线标准）

当前 120 条 `pi`（`acc/deepseek-v4.1-flash`）种子集仅用于**打通全链路与量化/延迟验证**（验证集 F1 `0.9474`，18 条黄金集 F1 `0.6667`）。要达到真实 B 站信息流 `<5%` 误杀率上线标准：
1. 采集 1 万 – 3 万条公开中文热榜 + B 站热门/分区标题（`data/raw/*.jsonl`）。
2. 使用 `scripts/label_titles.py` 批量打标（支持 `--backend gemini` 或 `--backend pi --pi-provider acc --model deepseek-v4.1-flash`，断点续传）。
3. 人工重点抽检 `0.35 – 0.65` 边界样本并精标 500 – 1,000 条 `golden_eval.jsonl`。
4. 用同一套 `train_distill.py` + `export_onnx.py` 重训替换 `model_int8.onnx` 即可热更新（客户端代码无需改动）。
