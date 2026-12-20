# AGENTS.md - CalmFeed (端侧轻量级热点对立标题过滤引擎)

## 1. Project Overview
CalmFeed 是一个轻量级中文文本判别（分类/打分）项目，用于识别并过滤互联网信息流（含 B 站 / PiliNara 首页推荐、热门、分区、相关视频）中“制造热点对立、煽动群体情绪、极端引战”的标题。
项目采用“教师模型初筛 + 人工校准 -> 轻量中文编码器蒸馏 -> 固定 Shape INT8 ONNX 导出 -> 客户端本地推理（NPU 优先，CPU 自动降级）”的架构。

## 2. Repository Structure
请严格遵循以下目录结构组织代码与产物，不要将大文件或密钥提交至 Git：

- `configs/`          # 判定规则 Prompt、超参数配置、阈值配置 (YAML/JSON)
- `data/`             # 数据目录（已加入 .gitignore，仅保留样例 schema）
  - `raw/`            # 原始抓取的未标注标题
  - `labeled/`        # 教师模型打标产物（必须为 JSONL 断点续传格式）
  - `splits/`         # 去重分层后的 train.jsonl / val.jsonl / golden_eval.jsonl
- `scripts/`          # 数据清洗、去重、批量打标（支持 Gemini / OpenAI 兼容 / pi acc）、人工复核工具
- `train/`            # PyTorch + Transformers 蒸馏训练与评估代码
- `export/`           # ONNX 导出、静态 Shape 校验、INT8 量化与精度对齐测试
- `runtime/`          # 端侧推理参考实现（Python/Android ORT 封装与降级测试）
- `tests/`            # 单元测试与推理一致性测试
- `artifacts/`        # 模型权重与导出的 ONNX 文件（已加入 .gitignore）

## 3. Tech Stack & Tooling
- **Python 环境管理**：统一使用 `uv`（`pyproject.toml` + `uv.lock`），禁止随意使用全局 `pip install`。
- **训练框架**：PyTorch, Hugging Face `transformers`, `datasets`, `scikit-learn`.
- **首选学生基座模型**：`hfl/minirbt-h256` 或 `hfl/minirbt-h288`（需兼容标准 BERT WordPiece Tokenizer；注：HF 上无 `-pt` 后缀）。
- **推理与量化**：`onnx`, `onnxruntime`, `optimum` 或原生 `onnxruntime.quantization`。
- **端侧运行时**：ONNX Runtime (Android 端支持 QNN Execution Provider + XNNPACK 降级)。

## 4. Core Engineering Invariants (必须严格遵守的红线)

### 4.1 API 调用与成本保护
- **禁止硬编码密钥**：所有 API Key 必须从环境变量或 `.env` 读取。
- **强制断点续传（Append-only）**：批量打标脚本必须以 `JSONL` 格式逐批落盘，启动前先读取已存在的 `id` 或文本哈希跳过已完成样本，防止程序中断浪费付费额度。
- **限流与重试**：实现指数退避重试（Exponential Backoff）和并发上限控制；必须提供 `--dry-run` 参数用于先跑 20 条样本验证格式与成本估算。

### 4.2 数据防泄漏与质量控制
- **先去重，后切分**：在划分 `train / val / golden_eval` 前，必须执行精确去重和近重复去重（如标题相似度 > 0.85 归入同一分片），严禁高度相似的新闻通稿同时出现在训练集和测试集。
- **保留软标签**：教师模型返回的概率分布/置信度分数（`soft_score`）必须完整保留，供学生模型使用 KL 散度蒸馏。

### 4.3 模型导出与 NPU 兼容性
- **静态输入形状（Static Shape）**：面向移动端 NPU 导出的 ONNX 模型，输入 `input_ids` 和 `attention_mask` 必须锁定固定长度 `max_length = 64`（例如 `[1, 64]` 或 `[8, 64]`），避免动态维度导致 QNN 编译失败。
- **量化对齐门禁**：任何 INT8 量化产出必须自动运行对齐脚本，与 FP32 模型在 `golden_eval.jsonl` 上对比；若 F1 下降超过 `1.5%` 或最高概率误差异常，必须报错并回退排查校准集/敏感算子（必要时跳过 LayerNorm/Softmax 量化）。

### 4.4 端侧推理降级机制
- **严禁因 NPU 不可用导致崩溃**：客户端初始化推理引擎时，必须按 `QNN (NPU) -> XNNPACK (CPU) -> Default CPU` 顺序尝试创建 Session，捕获硬件/驱动异常并记录实际生效的 Execution Provider。
- **Tokenizer 零重依赖**：端侧分词器需保持轻量、确定性（与训练时的 `vocab.txt` 严格一致），并在 `tests/` 中包含至少 10 条含中英混排、标点、Emoji 的跨端输入 ID 对齐用例。

## 5. Standard Workflow for Agents
1. **先建骨架与配置**：初始化 `pyproject.toml`、目录结构与 `.env.example`。
2. **先跑通 Dry-Run**：编写打标或训练脚本后，先用内置/合成测试标题跑通全链路，确认 JSON Schema 和张量维度无误。
3. **验证后再扩展**：每完成一个模块，运行对应测试命令并汇报具体指标（样本数、F1、误杀率、模型大小、单条延迟）。

## 6. Definition of Done (验收标准)
- [ ] `scripts/label_titles.py` 支持 `--dry-run`、断点续传和并发控制。
- [ ] `train/` 在 8GB 显存下可稳定运行（开启 FP16/BF16 与梯度累积），输出验证集 Precision / Recall / F1 及误杀率报告。
- [ ] `export/` 成功生成 `model_int8.onnx`（体积 < 40MB，静态 `seq_len=64`），且通过 FP32 vs INT8 一致性测试。
- [ ] `runtime/` 成功演示推理执行，并打印当前命中的后端（NPU 或降级后的 CPU）及平均耗时（ms）。
