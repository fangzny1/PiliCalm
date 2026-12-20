"""Clean, deduplicate (exact + near-duplicate grouping), and stratify-split CalmFeed JSONL datasets.

Invariant: near-duplicate titles (similarity > threshold) are ALWAYS assigned to the same split
so news-wire paraphrases never leak between train, val, and golden_eval.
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
from typing import Iterable

WHITESPACE_RE = re.compile(r"\s+")
STRIP_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)


def normalize_title(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip()
    return WHITESPACE_RE.sub(" ", text)


def fingerprint_text(text: str) -> str:
    norm = STRIP_PUNCT_RE.sub("", normalize_title(text).lower())
    return norm


def title_hash(text: str) -> str:
    return hashlib.sha1(normalize_title(text).encode("utf-8")).hexdigest()[:16]


def char_ngrams(text: str, n: int = 3) -> set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def cluster_near_duplicates(records: list[dict], similarity_threshold: float = 0.85) -> list[list[dict]]:
    """Group records whose normalized titles are exact matches or near-duplicates (> threshold).

    Uses inverted character-trigram index to avoid full O(N^2) comparisons on large sets.
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    fps = [fingerprint_text(r["title"]) for r in records]
    exact_owner: dict[str, int] = {}
    ngram_index: dict[str, list[int]] = defaultdict(list)

    for i, fp in enumerate(fps):
        if fp in exact_owner:
            union(i, exact_owner[fp])
            continue
        exact_owner[fp] = i

        grams = char_ngrams(fp, 3)
        candidate_hits: dict[int, int] = defaultdict(int)
        for g in grams:
            bucket = ngram_index[g]
            if len(bucket) > 200:
                continue
            for j in bucket:
                candidate_hits[j] += 1

        if grams:
            min_shared = max(1, int(len(grams) * 0.45))
            for j, hits in candidate_hits.items():
                if hits < min_shared:
                    continue
                if SequenceMatcher(None, fp, fps[j]).ratio() >= similarity_threshold:
                    union(i, j)

        for g in grams:
            ngram_index[g].append(i)

    clusters: dict[int, list[dict]] = defaultdict(list)
    for i, rec in enumerate(records):
        clusters[find(i)].append(rec)
    return list(clusters.values())


def load_jsonl(paths: Iterable[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, raw in enumerate(f, 1):
                line = raw.strip()
                if not line or line.startswith("```"):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f"[warn] skipping invalid JSON at {path}:{line_no}: {exc}")
                    continue
                title = normalize_title(str(obj.get("title", "")))
                if len(title) < 2:
                    continue
                obj["title"] = title
                obj.setdefault("id", f"row_{len(records):06d}")
                obj["title_hash"] = title_hash(title)
                records.append(obj)
    return records


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dedup_and_split(
    records: list[dict],
    similarity: float = 0.85,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    keep_one_per_cluster: bool = True,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    # First remove exact normalized title duplicates
    seen_hashes: set[str] = set()
    unique_records: list[dict] = []
    exact_dropped = 0
    for rec in records:
        h = rec["title_hash"]
        if h in seen_hashes:
            exact_dropped += 1
            continue
        seen_hashes.add(h)
        unique_records.append(rec)

    clusters = cluster_near_duplicates(unique_records, similarity_threshold=similarity)
    if keep_one_per_cluster:
        clusters = [[c[0]] for c in clusters]
    near_dup_groups = sum(1 for c in clusters if len(c) > 1)

    # Stratify clusters by majority binary label (0/1) if present
    rng = random.Random(seed)
    by_label: dict[int, list[list[dict]]] = defaultdict(list)
    for cl in clusters:
        lbls = [int(r.get("label", 1 if float(r.get("soft_score", 0.0)) >= 0.5 else 0)) for r in cl]
        maj = 1 if sum(lbls) >= (len(lbls) / 2.0) else 0
        by_label[maj].append(cl)

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []

    for lbl, cl_list in sorted(by_label.items()):
        rng.shuffle(cl_list)
        total = len(cl_list)
        n_test = max(1, round(total * test_ratio)) if total >= 5 else 0
        n_val = max(1, round(total * val_ratio)) if total >= 5 else 0
        if n_test + n_val >= total:
            n_test = 1 if total >= 3 else 0
            n_val = 1 if total >= 4 else 0
        for idx, cl in enumerate(cl_list):
            if idx < n_test:
                test.extend(cl)
            elif idx < n_test + n_val:
                val.extend(cl)
            else:
                train.extend(cl)

    stats = {
        "input_records": len(records),
        "exact_dropped": exact_dropped,
        "unique_records": len(unique_records),
        "clusters": len(clusters),
        "near_dup_groups_multi": near_dup_groups,
        "train_count": len(train),
        "val_count": len(val),
        "golden_eval_count": len(test),
        "train_pos": sum(int(r.get("label", 0)) for r in train),
        "val_pos": sum(int(r.get("label", 0)) for r in val),
        "golden_pos": sum(int(r.get("label", 0)) for r in test),
    }
    return train, val, test, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and split CalmFeed JSONL dataset.")
    parser.add_argument("--input", nargs="+", required=True, help="Input JSONL file(s).")
    parser.add_argument("--out-dir", default="data/splits", help="Output split directory.")
    parser.add_argument("--similarity", type=float, default=0.85, help="Near-duplicate similarity threshold.")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-cluster-members", action="store_true", help="Keep all near-dups inside the same split instead of collapsing to 1.")
    args = parser.parse_args()

    records = load_jsonl([Path(p) for p in args.input])
    train, val, test, stats = dedup_and_split(
        records,
        similarity=args.similarity,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        keep_one_per_cluster=not args.keep_cluster_members,
    )
    out_dir = Path(args.out_dir)
    save_jsonl(out_dir / "train.jsonl", train)
    save_jsonl(out_dir / "val.jsonl", val)
    save_jsonl(out_dir / "golden_eval.jsonl", test)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
