# PiliCalm

**PiliCalm** 是基于 [PiliPlus](https://github.com/bggRGjQaUbCoE/PiliPlus) 构建的第三方 B 站 Flutter 客户端分支，内置 **CalmFeed 端侧多标签轻量过滤引擎**，可在本地毫秒级识别并过滤信息流中的：

- **引战 / 群体对立 / 无脏字阴阳怪气带节奏**
- **贩卖焦虑 / 恐慌引流 / 卖课搞钱钩子**（如“普通人再不醒悟”“35岁危机”“马上删速看”“副业月入过万底层逻辑”）

全部推理均在设备本地 ONNX Runtime 上完成，**无需上传标题至云端**。

---

## 新增特性

### 1. CalmFeed 端侧 2 头多标签过滤（4 个独立开关）
入口：**我的 → 设置 → 推荐流设置**

- **一键过滤引战/带节奏标题（CalmFeed）**
- **一键过滤焦虑引流/恐慌标题（CalmFeed）**
- **显示推荐视频标签（CalmFeed 标签增强）**：
  - 在首页推荐卡片展示精简标签行，自动置顶并高亮 `对立 / 男女对立 / 诬告 / 引战 / 打拳 / 撕逼 / 焦虑` 等风险标签
  - 点击标签行弹出完整标签与该视频的实时 **`引战` / `焦虑`** 概率评分
  - 开启后会通过 4 路并发 + 内存缓存拉取 `/x/web-interface/view/detail/tag`，并将高危标签置顶拼入模型输入（例如实测标题 `现在踩刹车已经不管用了！` 单独打分 `0.714`，拼入其标签 `对立 诬告 犯罪 女人 社会` 后升至 **`0.901`** 直接拦下）
- **CalmFeed 也应用于热门与详情页相关视频**：独立控制热门榜和视频播放页下方“相关推荐”
- **CalmFeed 过滤记录与状态**：实时查看命中后端、单条平均耗时（ms）及已拦截标题/标签/分数
- **默认豁免已关注 UP**，降低日常刷关注内容的误杀

### 2. 稳定性与细节修复
- `CalmFeedService` 原地倒序 `removeAt`，严格保留 Dart 具体列表泛型（避免 `List<dynamic>` 类型异常）
- `CommonListController.queryData()` 增加 `try / finally { isLoading = false; }`，杜绝异常后下拉刷新永久卡死
- `CalmFeedEngine.kt` 增加 `apk_ts` 更新时间戳校验，覆盖安装新 APK 时自动刷新本地缓存模型
- 修复登录页二维码上方按钮栏 `16px` 右侧溢出（`Row` → `Wrap`）
- **关于页** 增加构建设备（`Build Device`）、真实构建时间/Commit 与上游项目入口

---

## 模型与真机实测指标

- **基座模型**：`hfl/minirbt-h256`（单共享编码器 + 2 路独立 Sigmoid 输出头）
- **蒸馏数据**：3,819 条（真实 B 站热门/推荐/15 分区榜/定向搜索 + 少数类对照增强），经去重防泄漏切分后为 **3,793** 条（`train=2,883 / val=455 / golden_eval=455`），由 `gemini-decision-2` Decisions API（0 output token）单请求双头校准软标签
- **模型体积**：`android/app/src/main/assets/calmfeed/model_int8.onnx` — **`25.94 MB`**（静态 `[1, 64]`）
- **455 条未见黄金集评估（INT8）**：

| 输出头 | 客户端阈值 | Precision | Recall | F1 | FPR 误杀率 |
| --- | --- | --- | --- | --- | --- |
| `rage_bait`（引战对立） | `0.82` | `56.0%` | `63.64%` | `0.5957` | `~5%`（`0.80` 为 `5.35%`） |
| `anxiety_bait`（焦虑引流） | `0.85` | `78.38%` | `63.04%` | `0.6988` | **`1.96%`** |

- **真机基准（`NX721J` / 骁龙 8 Gen 3 `SM8650`，Android 15，`arm64-v8a`）**：
  - `INT8 [CPUExecutionProvider / 4t]`：**`mean = 2.08 ms` / `p50 = 2.08 ms` / `p95 = 2.15 ms`**（60 次预热后基准）
  - 实际应用内含分词与 JNI 均值约 `3.4 ms`
  - 内置降级链：`QNNExecutionProvider`（可选）→ `CPUExecutionProvider(4t)` → `XnnpackExecutionProvider(4t)`

---

## 编译说明（Android）

本项目遵循上游 `PiliPlus` 的 Flutter **`3.50.3`** + 补丁集构建流程：

1. 安装 **Flutter `3.50.3`** 与 **Java 21**、Android SDK。
2. 应用上游 Flutter 与 `material_ui-1.14.0` Android 补丁（参考 `lib/scripts/patch.ps1 android`，Windows 镜像缓存需对 `material_ui-1.14.0` 应用除 iOS 专用 `bottom_sheet_ios_flutter_material.patch` 外的补丁）。
3. Windows 跨盘符（Pub 缓存在 `C:`、仓库在 `E:`）已在 `android/gradle.properties` 中设置 `kotlin.incremental=false`。
4. 构建 APK（可传入真实构建信息显示在「关于」页）：

```bash
flutter build apk --release --target-platform android-arm64 --android-skip-build-dependency-validation \
  --dart-define=pili.name=1.0.0-calm.2 \
  --dart-define=pili.code=2 \
  --dart-define=pili.time=$(date +%s) \
  --dart-define=pili.hash=$(git rev-parse --short HEAD) \
  --dart-define=pili.device=NX721J
```

---

## CalmFeed 引擎源码与基准应用（`calmfeed/`）

本仓库 [`calmfeed/`](calmfeed/README.md) 目录收录了 CalmFeed 端侧过滤引擎的完整源码与基准工具（v1.0.0）：

- `scripts/` `train/` `export/`：标题采集 / 去重切分 / 教师软标签打标 → `hfl/minirbt-h256` 双头蒸馏 → 固定 `[1, 64]` ONNX 导出 + INT8 量化对齐门禁
- `runtime/`：Python / Android 推理参考实现（`CalmFeedEngine.kt`，`QNN → XNNPACK → CPU` 降级链）
- `android_bench/`：最小 Android 基准应用 **CalmFeed Bench v1.0.0**（`com.example.calmfeedbench`，内置同一份 `model_int8.onnx` / `model_fp32.onnx`），启动即在真机上跑 INT8/FP32 × XNNPACK/CPU × 线程数的延迟矩阵
- 下载：Release [`calmfeed-v1.0.0`](https://github.com/fangzny1/PiliCalm/releases/tag/calmfeed-v1.0.0) — `CalmFeed-v1.0.0-arm64-v8a.apk`（`82.6 MB`，debug 签名可覆盖安装）

---

## 致谢与上游声明（Upstream Attribution）

- **上游项目**：[bggRGjQaUbCoE/PiliPlus](https://github.com/bggRGjQaUbCoE/PiliPlus)（GPL-3.0 协议）— 本项目的所有基础播放器、接口层、UI 与构建补丁均来自上游 `PiliPlus`。
- **参考项目**：[Starfallan/PiliNara](https://github.com/Starfallan/PiliNara) — 调研期间参考了其登录与部分交互实现。
- **端侧模型与训练管线**：`hfl/minirbt-h256` + ONNX Runtime Android + `deepseek-v4.1-flash` 辅助蒸馏。

## License

遵循上游仓库的 **[GPL-3.0 License](LICENSE)**。本项目仅供个人学习与研究交流使用。
