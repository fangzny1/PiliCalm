import json
from collections import Counter
from pathlib import Path

rows = [json.loads(l) for l in Path("data/labeled/bili_decision2.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
print("TOTAL:", len(rows))
print("CATEGORIES:", dict(Counter(r["category"] for r in rows)))
print("LABEL_0_1:", dict(Counter(r["label"] for r in rows)))
print("\n--- TOP 10 HIGH RISK ---")
for r in sorted(rows, key=lambda x: -x["soft_score"])[:10]:
    print(f"  {r['soft_score']:.4f} [{r['category']}] {r['title']}")
print("\n--- 8 BORDERLINE (~0.50) ---")
for r in sorted(rows, key=lambda x: abs(x["soft_score"] - 0.5))[:8]:
    print(f"  {r['soft_score']:.4f} [{r['category']}] {r['title']}")
print("\n--- 6 LOW RISK ---")
for r in sorted(rows, key=lambda x: x["soft_score"])[:6]:
    print(f"  {r['soft_score']:.4f} [{r['category']}] {r['title']}")
