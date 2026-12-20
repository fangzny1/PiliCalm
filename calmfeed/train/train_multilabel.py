"""CalmFeed 2-head Multi-Label distillation trainer (`[rage_bait, anxiety_bait]`).

Uses a SINGLE lightweight encoder (`hfl/minirbt-h256`, `num_labels=2`) with independent
BCEWithLogitsLoss heads distilled directly against continuous `gemini-decision-2` soft
probabilities `[soft_rage, soft_anxiety]`, keeping inference latency identical (~2.1ms on SM8650).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

WS_RE = re.compile(r"\s+")
STRIP_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_fp(text: str) -> str:
    return STRIP_RE.sub("", WS_RE.sub(" ", unicodedata.normalize("NFKC", text).strip()).lower())


def split_leak_free(rows: list[dict], sim_threshold: float = 0.85, val_ratio: float = 0.12, test_ratio: float = 0.12, seed: int = 42):
    seen: set[str] = set()
    uniq: list[dict] = []
    for r in rows:
        h = r.get("title_hash") or hashlib.sha1(r["title"].encode("utf-8")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        uniq.append(r)

    # Collapse near duplicates via inverted trigram index
    fps = [_norm_fp(r["title"]) for r in uniq]
    idx_map: dict[str, list[int]] = defaultdict(list)
    kept: list[dict] = []
    kept_fps: list[str] = []
    for i, (r, fp) in enumerate(zip(uniq, fps)):
        grams = {fp[k : k + 3] for k in range(max(0, len(fp) - 2))} if len(fp) >= 3 else {fp}
        cands: dict[int, int] = defaultdict(int)
        for g in grams:
            b = idx_map[g]
            if len(b) > 200:
                continue
            for j in b:
                cands[j] += 1
        dup = False
        min_shared = max(1, int(len(grams) * 0.45))
        for j, hits in cands.items():
            if hits >= min_shared and SequenceMatcher(None, fp, kept_fps[j]).ratio() >= sim_threshold:
                dup = True
                break
        if dup:
            continue
        kid = len(kept)
        kept.append(r)
        kept_fps.append(fp)
        for g in grams:
            idx_map[g].append(kid)

    # Stratify by bitmask (rage*1 + anxiety*2)
    rng = random.Random(seed)
    buckets: dict[int, list[dict]] = defaultdict(list)
    for r in kept:
        mask = int(r["label_rage"]) + 2 * int(r["label_anxiety"])
        buckets[mask].append(r)

    train, val, test = [], [], []
    for _, items in sorted(buckets.items()):
        rng.shuffle(items)
        n = len(items)
        n_te = max(1, round(n * test_ratio)) if n >= 6 else 0
        n_va = max(1, round(n * val_ratio)) if n >= 6 else 0
        test.extend(items[:n_te])
        val.extend(items[n_te : n_te + n_va])
        train.extend(items[n_te + n_va :])
    return train, val, test, {"input": len(rows), "uniq": len(uniq), "after_near_dedup": len(kept)}


class MultiLabelTitleDataset(Dataset):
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
        soft = torch.tensor([float(r["soft_rage"]), float(r["soft_anxiety"])], dtype=torch.float32)
        hard = torch.tensor([int(r["label_rage"]), int(r["label_anxiety"])], dtype=torch.float32)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "soft": soft.clamp(1e-4, 1.0 - 1e-4),
            "hard": hard,
        }


def metrics_for_head(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": threshold,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def find_best_threshold_under_fpr(y_true: np.ndarray, probs: np.ndarray, max_fpr: float = 0.048) -> dict:
    best = None
    for th in np.arange(0.35, 0.86, 0.05):
        m = metrics_for_head(y_true, probs, round(float(th), 2))
        if m["fpr"] <= max_fpr:
            if best is None or m["f1"] > best["f1"]:
                best = m
    return best or metrics_for_head(y_true, probs, 0.60)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, th_rage: float = 0.60, th_anx: float = 0.60):
    model.eval()
    probs_all, labels_all = [], []
    for b in loader:
        logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(b["hard"].numpy().astype(int))
    p = np.concatenate(probs_all, axis=0)
    y = np.concatenate(labels_all, axis=0)
    return {
        "rage": metrics_for_head(y[:, 0], p[:, 0], th_rage),
        "anxiety": metrics_for_head(y[:, 1], p[:, 1], th_anx),
        "macro_f1": round(0.5 * (metrics_for_head(y[:, 0], p[:, 0], th_rage)["f1"] + metrics_for_head(y[:, 1], p[:, 1], th_anx)["f1"]), 4),
    }, y, p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/labeled/all_multi_decision2.jsonl")
    parser.add_argument("--splits-dir", default="data/splits_multi")
    parser.add_argument("--model-name", default="hfl/minirbt-h256")
    parser.add_argument("--output-dir", default="artifacts/minirbt_multi_v1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--alpha-soft", type=float, default=0.6)
    parser.add_argument("--pos-weight-rage", type=float, default=4.0)
    parser.add_argument("--pos-weight-anxiety", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    train_rows, val_rows, test_rows, dedup_stats = split_leak_free(rows, seed=args.seed)

    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [("train.jsonl", train_rows), ("val.jsonl", val_rows), ("golden_eval.jsonl", test_rows)]:
        (splits_dir / name).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in data) + "\n", encoding="utf-8")

    print("SPLIT:", json.dumps({
        **dedup_stats,
        "train": len(train_rows), "val": len(val_rows), "golden": len(test_rows),
        "train_rage_pos": sum(r["label_rage"] for r in train_rows),
        "train_anx_pos": sum(r["label_anxiety"] for r in train_rows),
        "golden_rage_pos": sum(r["label_rage"] for r in test_rows),
        "golden_anx_pos": sum(r["label_anxiety"] for r in test_rows),
    }, ensure_ascii=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.fp16 and device.type == "cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, problem_type="multi_label_classification"
    ).to(device)

    tr_loader = DataLoader(MultiLabelTitleDataset(train_rows, tokenizer), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(MultiLabelTitleDataset(val_rows, tokenizer), batch_size=args.batch_size, shuffle=False)
    te_loader = DataLoader(MultiLabelTitleDataset(test_rows, tokenizer), batch_size=args.batch_size, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(tr_loader) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(total_steps * 0.1)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_w = torch.tensor([args.pos_weight_rage, args.pos_weight_anxiety], device=device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_macro = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for b in tr_loader:
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
                soft = b["soft"].to(device)
                hard = b["hard"].to(device)
                loss_soft = F.binary_cross_entropy_with_logits(logits, soft, pos_weight=pos_w)
                loss_hard = F.binary_cross_entropy_with_logits(logits, hard, pos_weight=pos_w)
                loss = args.alpha_soft * loss_soft + (1.0 - args.alpha_soft) * loss_hard
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())

        val_m, _, _ = evaluate(model, va_loader, device, 0.60, 0.60)
        print(json.dumps({"epoch": epoch, "loss": round(loss_sum / max(1, len(tr_loader)), 4), "val": val_m}, ensure_ascii=False))
        if val_m["macro_f1"] >= best_macro:
            best_macro = val_m["macro_f1"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    best_model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    _, vy, vp = evaluate(best_model, va_loader, device)
    best_th_rage = find_best_threshold_under_fpr(vy[:, 0], vp[:, 0], max_fpr=0.048)
    best_th_anx = find_best_threshold_under_fpr(vy[:, 1], vp[:, 1], max_fpr=0.048)

    g_m, _, _ = evaluate(best_model, te_loader, device, best_th_rage["threshold"], best_th_anx["threshold"])
    report = {
        "model_name": args.model_name,
        "recommended_thresholds": {
            "rage": best_th_rage["threshold"],
            "anxiety": best_th_anx["threshold"],
        },
        "val_at_recommended": {"rage": best_th_rage, "anxiety": best_th_anx},
        "golden_at_recommended": g_m,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL:", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
