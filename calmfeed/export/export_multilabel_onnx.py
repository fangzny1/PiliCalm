"""Export 2-head multi-label CalmFeed model (`[rage_bait, anxiety_bait]`) to static-shape ONNX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class LogitsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def check_static(path: Path, batch: int, seq_len: int) -> dict:
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    shapes = {}
    for inp in m.graph.input:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        shapes[inp.name] = dims
        if dims != [batch, seq_len]:
            raise RuntimeError(f"Bad shape {inp.name}: {dims}")
    return shapes


def eval_onnx(path: Path, rows: list[dict], tokenizer, seq_len: int, th_rage: float, th_anx: float):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probs = []
    labels = []
    for r in rows:
        enc = tokenizer(r["title"], max_length=seq_len, padding="max_length", truncation=True, return_tensors="np")
        logits = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0][0]
        probs.append(sigmoid(logits))
        labels.append([int(r["label_rage"]), int(r["label_anxiety"])])
    p = np.array(probs, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    def head(col: int, th: float) -> dict:
        pred = (p[:, col] >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[:, col], pred, labels=[0, 1]).ravel()
        return {
            "threshold": th,
            "precision": round(float(precision_score(y[:, col], pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y[:, col], pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y[:, col], pred, zero_division=0)), 4),
            "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        }

    return {"rage": head(0, th_rage), "anxiety": head(1, th_anx)}, p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="artifacts/minirbt_multi_v1")
    parser.add_argument("--out-dir", default="artifacts/onnx_multi_v1")
    parser.add_argument("--golden-file", default="data/splits_multi/golden_eval.jsonl")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--max-f1-drop", type=float, default=0.025)
    parser.add_argument("--max-size-mb", type=float, default=40.0)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_report = json.loads((model_dir / "train_report.json").read_text(encoding="utf-8"))
    th_rage = float(train_report["recommended_thresholds"]["rage"])
    th_anx = float(train_report["recommended_thresholds"]["anxiety"])

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    hf = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).cpu().eval()
    wrap = LogitsWrapper(hf).eval()

    fp32 = out_dir / "model_fp32.onnx"
    int8 = out_dir / "model_int8.onnx"
    ids = torch.ones((1, args.seq_len), dtype=torch.long)
    mask = torch.ones((1, args.seq_len), dtype=torch.long)
    torch.onnx.export(wrap, (ids, mask), str(fp32), input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=args.opset, do_constant_folding=True, dynamo=False)
    shapes = check_static(fp32, 1, args.seq_len)
    quantize_dynamic(str(fp32), str(int8), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
    check_static(int8, 1, args.seq_len)
    (out_dir / "vocab.txt").write_bytes((model_dir / "vocab.txt").read_bytes())

    rows = [json.loads(l) for l in Path(args.golden_file).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    m_fp32, p_fp32 = eval_onnx(fp32, rows, tok, args.seq_len, th_rage, th_anx)
    m_int8, p_int8 = eval_onnx(int8, rows, tok, args.seq_len, th_rage, th_anx)
    f1_drop_rage = m_fp32["rage"]["f1"] - m_int8["rage"]["f1"]
    f1_drop_anx = m_fp32["anxiety"]["f1"] - m_int8["anxiety"]["f1"]
    mae = float(np.mean(np.abs(p_fp32 - p_int8)))
    int8_mb = round(int8.stat().st_size / (1024 * 1024), 2)

    report = {
        "static_shapes": shapes,
        "output_heads": ["rage_bait", "anxiety_bait"],
        "recommended_thresholds": {"rage": th_rage, "anxiety": th_anx},
        "fp32_size_mb": round(fp32.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": int8_mb,
        "golden_count": len(rows),
        "fp32": m_fp32,
        "int8": m_int8,
        "f1_drop": {"rage": round(f1_drop_rage, 4), "anxiety": round(f1_drop_anx, 4)},
        "prob_mae": round(mae, 4),
        "gate_passed": (max(f1_drop_rage, f1_drop_anx) <= args.max_f1_drop) and (int8_mb <= args.max_size_mb),
    }
    (out_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["gate_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
