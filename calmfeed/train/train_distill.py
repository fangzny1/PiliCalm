"""CalmFeed student distillation training script.

Distills teacher soft probabilities (`soft_score`) + hard labels (`label`) into a lightweight
Chinese BERT encoder (default `hfl/minirbt-h256-pt`) using:
    loss = alpha_kd * KL(student_T || teacher_T) * T^2 + (1 - alpha_kd) * CE(student, hard_label)

Designed to run comfortably inside 8GB VRAM (FP16 AMP + optional gradient accumulation).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


class TitleDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int = 64) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        enc = self.tokenizer(
            r["title"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        soft = float(r.get("soft_score", r.get("label", 0)))
        soft = max(1e-4, min(1.0 - 1e-4, soft))
        label = int(r.get("label", 1 if soft >= 0.5 else 0))
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "soft_score": torch.tensor(soft, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
        }


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.60) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def distillation_loss(
    logits: torch.Tensor,
    soft_scores: torch.Tensor,
    hard_labels: torch.Tensor,
    temperature: float = 2.0,
    alpha_kd: float = 0.7,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    weight = torch.tensor([1.0, pos_weight], device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits, hard_labels, weight=weight)
    # Construct 2-class teacher soft distribution [1 - p, p]
    teacher_probs = torch.stack([1.0 - soft_scores, soft_scores], dim=-1)
    # Apply slight temperature sharpening/smoothing in logit space
    teacher_logits = torch.log(teacher_probs.clamp(min=1e-6, max=1.0)) / temperature
    teacher_soft = F.softmax(teacher_logits, dim=-1)
    student_log_soft = F.log_softmax(logits / temperature, dim=-1)
    kd = F.kl_div(student_log_soft, teacher_soft, reduction="batchmean") * (temperature ** 2)
    return alpha_kd * kd + (1.0 - alpha_kd) * ce


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.60) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels)
    return compute_binary_metrics(labels_arr, probs_arr, threshold=threshold), labels_arr, probs_arr


def main() -> None:
    parser = argparse.ArgumentParser(description="CalmFeed KL+CE distillation trainer.")
    parser.add_argument("--train-file", default="data/splits/train.jsonl")
    parser.add_argument("--val-file", default="data/splits/val.jsonl")
    parser.add_argument("--golden-file", default="data/splits/golden_eval.jsonl")
    parser.add_argument("--model-name", default="hfl/minirbt-h256")
    parser.add_argument("--output-dir", default="artifacts/minirbt_distilled")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha-kd", type=float, default=0.7)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.fp16 and device.type == "cuda")

    train_rows = load_jsonl(Path(args.train_file))
    val_rows = load_jsonl(Path(args.val_file))
    golden_path = Path(args.golden_file)
    golden_rows = load_jsonl(golden_path) if golden_path.exists() else []

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)

    train_loader = DataLoader(TitleDataset(train_rows, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TitleDataset(val_rows, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=False)
    golden_loader = (
        DataLoader(TitleDataset(golden_rows, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=False)
        if golden_rows
        else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // max(1, args.grad_accum)) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(total_steps * 0.1)), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            soft_scores = batch["soft_score"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = distillation_loss(logits, soft_scores, labels, temperature=args.temperature, alpha_kd=args.alpha_kd, pos_weight=args.pos_weight)
                loss = loss / max(1, args.grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * max(1, args.grad_accum)

            if step % max(1, args.grad_accum) == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_metrics, _, _ = evaluate(model, val_loader, device, threshold=args.threshold)
        epoch_info = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(train_loader)), 4),
            "val": val_metrics,
        }
        history.append(epoch_info)
        print(json.dumps(epoch_info, ensure_ascii=False))

        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    # Reload best checkpoint for final report
    best_model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    report: dict = {
        "model_name": args.model_name,
        "device": str(device),
        "amp_fp16": use_amp,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "golden_count": len(golden_rows),
        "best_val_at_threshold": evaluate(best_model, val_loader, device, threshold=args.threshold)[0],
        "history": history,
    }
    if golden_loader is not None:
        g_metrics_05, _, _ = evaluate(best_model, golden_loader, device, threshold=0.50)
        g_metrics_06, _, _ = evaluate(best_model, golden_loader, device, threshold=0.60)
        report["golden_eval_0_50"] = g_metrics_05
        report["golden_eval_0_60"] = g_metrics_06

    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL REPORT:", json.dumps(report["best_val_at_threshold"], ensure_ascii=False))
    if "golden_eval_0_60" in report:
        print("GOLDEN@0.60:", json.dumps(report["golden_eval_0_60"], ensure_ascii=False))


if __name__ == "__main__":
    main()
