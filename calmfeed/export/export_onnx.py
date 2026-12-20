"""Export CalmFeed student model to static-shape ONNX (FP32 + INT8) and run alignment gate.

Invariants enforced:
  - Fixed static input shape `[batch_size, seq_len]` (default `[1, 64]` and optional `[8, 64]`)
    so Qualcomm QNN HTP compilation never trips over dynamic axes.
  - Automatic FP32 vs INT8 alignment check on `golden_eval.jsonl`:
    fails loudly if F1 drops more than `--max-f1-drop` (default 1.5%) or INT8 size exceeds `--max-size-mb`.
"""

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


def softmax_pos(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    return probs[:, 1]


def check_static_shapes(onnx_path: Path, expected_batch: int, expected_seq: int) -> dict:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    shapes = {}
    for inp in model.graph.input:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        shapes[inp.name] = dims
        if dims != [expected_batch, expected_seq]:
            raise RuntimeError(f"Non-static or mismatched input shape for {inp.name}: {dims}, expected {[expected_batch, expected_seq]}")
    return shapes


def eval_onnx(onnx_path: Path, rows: list[dict], tokenizer, seq_len: int, threshold: float) -> tuple[dict, np.ndarray]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probs_list: list[float] = []
    labels: list[int] = []
    for r in rows:
        enc = tokenizer(
            r["title"],
            max_length=seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        out = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        probs_list.append(float(softmax_pos(out)[0]))
        labels.append(int(r.get("label", 1 if float(r.get("soft_score", 0.0)) >= 0.5 else 0)))

    probs = np.array(probs_list, dtype=np.float32)
    y_true = np.array(labels, dtype=np.int32)
    preds = (probs >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    metrics = {
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(fpr, 4),
    }
    return metrics, probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CalmFeed model to static-shape ONNX (FP32 + INT8).")
    parser.add_argument("--model-dir", default="artifacts/minirbt_distilled")
    parser.add_argument("--out-dir", default="artifacts/onnx")
    parser.add_argument("--golden-file", default="data/splits/golden_eval.jsonl")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--export-batch8", action="store_true", help="Also export static [8, 64] model for NPU batching.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--max-f1-drop", type=float, default=0.015)
    parser.add_argument("--max-size-mb", type=float, default=40.0)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    hf_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).cpu().eval()
    wrapper = LogitsWrapper(hf_model).eval()

    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"
    dummy_ids = torch.ones((args.batch_size, args.seq_len), dtype=torch.long)
    dummy_mask = torch.ones((args.batch_size, args.seq_len), dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    shapes = check_static_shapes(fp32_path, args.batch_size, args.seq_len)

    # Dynamic INT8 quantization excluding LayerNormalization / Softmax sensitivity by default (MatMul/Gemm only)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    check_static_shapes(int8_path, args.batch_size, args.seq_len)

    # Copy vocab.txt alongside ONNX for zero-heavy-dependency client tokenization
    vocab_src = model_dir / "vocab.txt"
    if vocab_src.exists():
        (out_dir / "vocab.txt").write_bytes(vocab_src.read_bytes())

    # Optional static batch=8 export for QNN NPU pre-fetching
    batch8_info = None
    if args.export_batch8:
        fp32_b8 = out_dir / "model_fp32_b8.onnx"
        int8_b8 = out_dir / "model_int8_b8.onnx"
        d_ids8 = torch.ones((8, args.seq_len), dtype=torch.long)
        d_mask8 = torch.ones((8, args.seq_len), dtype=torch.long)
        torch.onnx.export(
            wrapper,
            (d_ids8, d_mask8),
            str(fp32_b8),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
        quantize_dynamic(
            model_input=str(fp32_b8),
            model_output=str(int8_b8),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
        check_static_shapes(int8_b8, 8, args.seq_len)
        batch8_info = {"int8_b8_mb": round(int8_b8.stat().st_size / (1024 * 1024), 2)}

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    report: dict = {
        "static_shapes": shapes,
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "batch8": batch8_info,
    }

    golden_path = Path(args.golden_file)
    if golden_path.exists() and args.batch_size == 1:
        rows = [json.loads(l) for l in golden_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        fp32_m, fp32_p = eval_onnx(fp32_path, rows, tokenizer, args.seq_len, args.threshold)
        int8_m, int8_p = eval_onnx(int8_path, rows, tokenizer, args.seq_len, args.threshold)
        f1_drop = fp32_m["f1"] - int8_m["f1"]
        prob_mae = float(np.mean(np.abs(fp32_p - int8_p)))
        prob_max = float(np.max(np.abs(fp32_p - int8_p)))
        report.update(
            {
                "golden_count": len(rows),
                "fp32_metrics": fp32_m,
                "int8_metrics": int8_m,
                "f1_drop": round(f1_drop, 4),
                "prob_mae": round(prob_mae, 4),
                "prob_max_diff": round(prob_max, 4),
            }
        )
        gate_ok = (f1_drop <= args.max_f1_drop) and (int8_mb <= args.max_size_mb)
        report["gate_passed"] = gate_ok
        (out_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not gate_ok:
            print(f"[FAIL] Quantization gate failed: f1_drop={f1_drop:.4f} (max {args.max_f1_drop}), int8_mb={int8_mb:.2f} (max {args.max_size_mb})", file=sys.stderr)
            sys.exit(2)
    else:
        (out_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
