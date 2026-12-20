"""Generate diverse Bilibili-style anxiety / fear-mongering / lead-gen titles (free Gemini key)
plus realistic neutral career/finance/health contrast titles so the anxiety head learns to
distinguish real panic-bait from calm tutorials/news (keeping FPR < 5%).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

TOKEN_PATH = Path(r"c:\Users\Administrator\Desktop\token (2).txt")
OUT_PATH = Path("data/raw/gemini_synth_anxiety.jsonl")
PROXY = "http://127.0.0.1:10808"

BATCHES = [
    ("职场年龄焦虑", "35岁危机、裁员潮、毕业即失业、再不转型就完蛋、普通打工人没有出路", 40, 15),
    ("搞钱副业引流", "信息差暴利、副业月入过万、底层逻辑认知觉醒、穷人思维富人思维、普通人最后翻身机会", 40, 15),
    ("AI淘汰恐慌", "AI马上取代80%的人、再不学这个工具就被淘汰、马上删速看、留给普通人的时间不多了", 35, 15),
    ("健康消费恐慌", "千万别再吃了正在毁掉身体、99%的人都不知道的致命习惯、专家不敢说的真相、中产返贫陷阱", 35, 15),
    ("学历育儿焦虑", "学历彻底贬值成废纸、寒门再难出贵子、普通家庭孩子输在起跑线、考不上XX人生就毁了", 35, 15),
]


def title_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def main() -> None:
    keys = [l.strip() for l in TOKEN_PATH.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    free_key, paid_key = keys[1], keys[0]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    items: list[dict] = []

    with httpx.Client(proxy=PROXY, timeout=45.0) as client:
        for name, hint, n_pos, n_neg in BATCHES:
            prompt = (
                f"请生成中文 B 站视频标题，主题围绕「{name}」（参考：{hint}）。\n"
                f"- 前 {n_pos} 条：明显贩卖焦虑、制造恐慌/紧迫感、暗示信息差卖课引流的标题（不要脏话）\n"
                f"- 后 {n_neg} 条：同一主题但客观理性、平实科普、无恐慌钩子的标题（用于控制误杀率）\n"
                "- 每行只输出一条标题，不要编号、不要分组标题、不要解释"
            )
            url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
            body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.9}}
            text = ""
            for key in (free_key, paid_key):
                r = client.post(url, headers={"x-goog-api-key": key}, json=body)
                if r.status_code == 200:
                    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    break
                if r.status_code == 429:
                    continue
                print(f"[warn] {name} status={r.status_code}: {r.text[:120]}")
                break

            for raw_line in text.splitlines():
                t = raw_line.strip().lstrip("0123456789.-*、 ").strip()
                if len(t) < 8 or len(t) > 70:
                    continue
                h = title_hash(t)
                if h in seen:
                    continue
                seen.add(h)
                items.append({"id": f"gsanx_{h}", "title": t, "title_hash": h, "domain": name, "source": "gemini_synth_anxiety"})

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(json.dumps({"generated": len(items), "output": str(OUT_PATH)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
