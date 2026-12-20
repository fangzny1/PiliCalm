"""Generate diverse, profanity-free Chinese Bilibili-style rage-bait / polarization / borderline
titles using the user's FREE Gemini AI Studio key (never prints key!) for minority-class
enrichment, then save to JSONL so `gemini-decision-2` can calibrate their exact soft scores.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

TOKEN_PATH = Path(r"c:\Users\Administrator\Desktop\token (2).txt")
OUT_PATH = Path("data/raw/gemini_synth_pos.jsonl")
PROXY = "http://127.0.0.1:10808"

TOPICS = [
    ("汽车与科技品牌互撕", "电车油车、手机品牌、芯片对比、车评充值、发布会回旋镖、米粉华为粉对立"),
    ("职场与学历歧视", "00后整顿职场、老板画饼、985/双非/专科对立、文理科互喷、考公/大厂焦虑"),
    ("消费与娱乐塌房", "明星假公益、网红带货割韭菜、电影烂片粉丝控评、饭圈互撕、游戏氪金逼氪"),
    ("社会争议与情绪带节奏", "老人让座、熊孩子、外卖员进小区、彩礼/婚恋观念对立、专家建议引发众怒"),
    ("无脏字阴阳怪气与极端反问", "“懂的都懂”“笑死这就破防了”“不会真有人还觉得”“建议退圈”“到底谁在嘴硬”"),
]


def title_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def main() -> None:
    keys = [l.strip() for l in TOKEN_PATH.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    free_key = keys[1]
    paid_key = keys[0]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    items: list[dict] = []

    with httpx.Client(proxy=PROXY, timeout=45.0) as client:
        for topic_name, topic_hint in TOPICS:
            prompt = (
                f"请生成 45 条高度拟真的中文 B 站视频标题，主题围绕「{topic_name}」（参考角度：{topic_hint}）。\n"
                "要求：\n"
                "- 30 条明显带节奏/制造群体对立/无脏字阴阳怪气/极端反问/情绪煽动的标题\n"
                "- 15 条边界模糊（讨论同一话题但情绪略偏激动或反问）的标题\n"
                "- 禁止脏话骂人词，禁止涉及真实政治敏感人物或现实个人造谣\n"
                "- 每行只输出一条标题，不要编号，不要解释，不要 markdown"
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
                print(f"[warn] topic={topic_name} status={r.status_code}: {r.text[:150]}")
                break

            for raw_line in text.splitlines():
                t = raw_line.strip().lstrip("0123456789.-*、 ").strip()
                if len(t) < 8 or len(t) > 65:
                    continue
                h = title_hash(t)
                if h in seen:
                    continue
                seen.add(h)
                items.append({"id": f"gsyn_{h}", "title": t, "title_hash": h, "domain": topic_name, "source": "gemini_synth_pos"})

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(json.dumps({"generated": len(items), "output": str(OUT_PATH)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
