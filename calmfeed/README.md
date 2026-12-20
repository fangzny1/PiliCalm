# CalmFeed

**端侧轻量级中文信息流「引战 / 焦虑」标题过滤引擎**：教师模型软标签蒸馏 → 固定 Shape INT8 ONNX → 端侧本地推理（NPU 优先，CPU 自动降级）。

用于识别并过滤 B 站 / PiliNara 等推荐信息流（首页推荐、热门、分区、相关视频）中**制造热点对立、煽动群体情绪、极端引战**以及**贩卖焦虑、恐慌引流**的标题。全部推理在设备本地 ONNX Runtime 完成，标题不上传云端。

## 特性

- **双头多标签判别**：单共享编码器 + 两个独立 Sigmoid 输出头（`rage_bait` / `anxiety_bait`），一次前向同时输出两个分数
- **轻量**：学生基座 `hfl/minirbt-h256`（6 层 / hidden 256），INT8 ONNX 仅 **25.94 MB**，静态输入 `input_ids [1, 64]` + `attention_mask [1, 64]`
- **毫秒级**：骁龙 8 Gen 3（SM8650）CPU 4 线程 INT8 基准 `mean 2.08 ms`（p50 `2.08 ms` / p95 `2.15 ms`，60 次迭代、15 次预热）
- **端侧降级**：`QNNExecutionProvider (NPU) → XnnpackExecutionProvider (CPU) → CPUExecutionProvider`，硬件/驱动异常自动降级，不崩溃
- **数据防泄漏**：精确去重 + 近重复（相似度 > 0.85）归入同一分片后再分层切分；完整保留教师模型软标签用于 KL 散度蒸馏
- **量化对齐门禁**：INT8 导出后自动与 FP32 在黄金集上对比，F1 下降超过 1.5% 即失败

## 模型与评测（v1 · 2-head multi-label）

| 项目 | 数值 |
| --- | --- |
| 学生基座 | `hfl/minirbt-h256`（`num_labels=2`，`max_length=64`） |
| 训练数据 | 3,819 条已标注标题（真实 B 站热门 / 推荐 / 分区榜 / 定向搜索 + 少量合成对照），去重切分后 3,793 条：train 2,883 / val 455 / golden_eval 455 |
| 导出产物 | `model_int8.onnx` 25.94 MB（静态 `[1, 64]`）、`model_fp32.onnx` 39.55 MB、`vocab.txt` |
| 输出头 | `rage_bait`（引战对立）、`anxiety_bait`（焦虑引流） |

**455 条未见黄金集（INT8）**：

| 输出头 | 阈值 | Precision | Recall | F1 | FPR（误杀率） |
| --- | --- | --- | --- | --- | --- |
| `rage_bait` | 0.80 | 56.00% | 63.64% | 0.5957 | 5.35% |
| `anxiety_bait` | 0.85 | 78.38% | 63.04% | 0.6988 | 1.96% |

**验证集（455 条，INT8）**：`rage_bait` F1 0.5349（P 54.76% / R 52.27% / FPR 4.62%）；`anxiety_bait` F1 0.7000（P 82.35% / R 60.87% / FPR 1.47%）。

**FP32 vs INT8 对齐**：prob MAE `0.013`；INT8 相对 FP32 的 F1 变化为 `rage_bait -0.0151` / `anxiety_bait -0.0159`（INT8 反而略高），门禁通过。

## 仓库结构

```
configs/       判定规则 Prompt、超参数与阈值配置
data/          数据目录（*.jsonl 不入库）：raw / labeled / splits / splits_multi
scripts/       采集、去重切分、教师模型批量打标（JSONL 断点续传）
train/         蒸馏训练：train_distill.py（单头）、train_multilabel.py（双头多标签）
export/        固定 Shape ONNX 导出、INT8 动态量化、精度对齐门禁
runtime/       端侧推理参考实现：infer_ort.py、tokenizer_lite.py、android/CalmFeedEngine.kt
android_bench/ 最小 Android 基准应用（CalmFeed Bench），内置 ONNX 模型并在真机跑延迟矩阵
tests/         单元测试与分词对齐测试
artifacts/     训练权重与导出 ONNX（不入库，随 Release 或按脚本复现）
```

## 快速开始

```bash
uv sync
uv run pytest -q
```

数据流水线（详见各脚本 `--help`）：

1. `scripts/scrape_bili_titles.py` 等采集原始标题 → `data/raw/`
2. `scripts/label_decision2_multi.py` 教师模型双头软标签打标（append-only JSONL，断点续传，先 `--dry-run`）→ `data/labeled/all_multi_decision2.jsonl`
3. `scripts/clean_dedup.py` 精确 + 近重复去重并按域分层切分 → `data/splits_multi/{train,val,golden_eval}.jsonl`
4. `train/train_multilabel.py` 双头 BCE 软标签蒸馏训练 → `artifacts/minirbt_multi_v1/`
5. `export/export_multilabel_onnx.py` 固定 `[1, 64]` 导出 + INT8 量化 + 对齐门禁 → `artifacts/onnx_multi_v1/`
6. `runtime/infer_ort.py` 本地推理演示；`runtime/android/CalmFeedEngine.kt` 为 Android 端封装（含 QNN → XNNPACK → CPU 降级链，集成说明见 `runtime/android/PILINARA_INTEGRATION.md`）

## Android 基准应用（CalmFeed Bench）

`android_bench/` 是一个最小 Android 应用（`com.example.calmfeedbench`，`arm64-v8a`，minSdk 26 / targetSdk 36）。启动后在设备上依次运行 INT8 / FP32 × XNNPACK / CPU × 线程数 的延迟矩阵并显示结果。内置模型与 `artifacts/onnx_multi_v1/` 一致（`model_int8.onnx` `9cb2e262…`、`model_fp32.onnx` `d25e1b54…`）。

```bash
cd android_bench
./gradlew.bat assembleRelease     # 仓库仅附带 Windows 版 wrapper；其他系统用 Gradle 9.5.0 直接执行 gradle assembleRelease
# 产物：app/build/outputs/apk/release/app-release.apk
```

- 依赖：JDK 17+、Android SDK 36、Gradle 9.5.0（wrapper）、AGP 9.1.0、`onnxruntime-android:1.21.0`
- Release 构建沿用 debug 签名密钥（`CN=Android Debug`），可与先前 debug 包直接覆盖安装

## 版本与下载

- **v1.0.0** — 首个正式版：2 头多标签 INT8 模型（25.94 MB）+ CalmFeed Bench Release APK（`CalmFeed-v1.0.0-arm64-v8a.apk`）。发布页：[PiliCalm Releases · calmfeed-v1.0.0](https://github.com/fangzny1/PiliCalm/releases/tag/calmfeed-v1.0.0)。

## 致谢

- 学生基座模型：[`hfl/minirbt-h256`](https://huggingface.co/hfl/minirbt-h256)
- 端侧运行时：ONNX Runtime（Android）

> 本项目仅用于学习研究与个人信息流净化，请遵守目标平台的用户协议。
