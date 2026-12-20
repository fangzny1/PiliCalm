"""Polite Bilibili title collector for CalmFeed training data.

Reads Netscape-format cookies file (NEVER prints cookie values!) and gathers diverse,
real Chinese video titles across:
  - Popular feed (/x/web-interface/popular)
  - Weekly precious / hot rankings (/x/web-interface/ranking/v2 across partitions)
  - Home recommendations (/x/web-interface/index/top/feed/rcmd)
  - Targeted search queries covering BOTH neutral/normal topics AND controversial/hot-topic
    domains so the classifier gets a balanced view of normal vs rage-bait titles.

Outputs append-only JSONL to `data/raw/bili_titles.jsonl` (deduplicated by bvid / normalized title).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import httpx

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")

# Multi-domain ranking partition IDs (Bilibili v2 ranking)
RANK_RIDS = [
    (0, "全站"),
    (1, "动画"),
    (3, "音乐"),
    (4, "游戏"),
    (5, "娱乐"),
    (36, "知识"),
    (188, "科技"),
    (160, "生活"),
    (211, "美食"),
    (119, "鬼畜"),
    (129, "舞蹈"),
    (155, "时尚"),
    (223, "汽车"),
    (234, "运动"),
    (181, "影视"),
]

# Balanced search keywords: half neutral/science/daily, half heated/opinionated/debate topics
SEARCH_KEYWORDS = [
    # Neutral / objective / science / tutorial / review (anchors FPR < 5%)
    "科普 辟谣",
    "纪录片 社会观察",
    "评测 对比 实测",
    "教程 入门 指南",
    "家常菜 做法",
    "财报 数据 分析",
    "新闻 发布会",
    "历史 讲解",
    "旅游 攻略",
    "开源 项目",
    "健身 动作",
    "数码 拆解",
    # Controversial / opinionated / heated discourse (finds real borderline & rage-bait)
    "热搜 争议",
    "评论区 吵翻",
    "到底谁的错",
    "破防 急了",
    "懂的都懂",
    "理性讨论",
    "翻车 塌房",
    "洗地 带节奏",
    "男女 对立",
    "学历 歧视",
    "职场 整顿",
    "彩礼 争议",
    "专家 建议",
    "这波 怎么看",
    "为什么 越来越",
    "离谱 无语",
    "智商税",
    "吃相 难看",
    "格局 炸裂",
    "逆天 评价",
    "双标 虚伪",
    "真相 曝光",
    "集体 沉默",
    "难怪 没人",
    "果然 还是",
    "这也配",
    "笑死 真的",
    "反转 来了",
    "吐槽 锐评",
    "对线 吵架",
    "风波 回应",
]


def load_netscape_cookies(path: Path) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, _, _, _, _, name, value = parts[:7]
        if "bilibili" in domain:
            cookies[name] = value
    return cookies


def clean_title(raw: str) -> str:
    t = HTML_TAG_RE.sub("", raw or "")
    return WS_RE.sub(" ", t).strip()


def title_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect diverse real Bilibili titles for CalmFeed.")
    parser.add_argument("--cookies", required=True, help="Path to Netscape cookies.txt file.")
    parser.add_argument("--out", default="data/raw/bili_titles.jsonl")
    parser.add_argument("--max-items", type=int, default=2200)
    parser.add_argument("--popular-pages", type=int, default=10)
    parser.add_argument("--rcmd-pages", type=int, default=8)
    parser.add_argument("--search-pages", type=int, default=2)
    args = parser.parse_args()

    cookies = load_netscape_cookies(Path(args.cookies))
    if not cookies.get("SESSDATA"):
        raise RuntimeError("Missing SESSDATA cookie in cookies file")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_bvid: set[str] = set()
    seen_hash: set[str] = set()

    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if obj.get("bvid"):
                    seen_bvid.add(obj["bvid"])
                if obj.get("title_hash"):
                    seen_hash.add(obj["title_hash"])
            except json.JSONDecodeError:
                pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Referer": "https://www.bilibili.com/",
        "Accept": "application/json, text/plain, */*",
    }

    written = 0
    counts: dict[str, int] = {}

    def record_item(out_f, bvid: str, raw_title: str, source_tag: str, domain: str) -> bool:
        nonlocal written
        if written >= args.max_items:
            return False
        t = clean_title(raw_title)
        if len(t) < 6 or len(t) > 90:
            return False
        h = title_hash(t)
        if (bvid and bvid in seen_bvid) or h in seen_hash:
            return False
        if bvid:
            seen_bvid.add(bvid)
        seen_hash.add(h)
        rec = {
            "id": f"bili_{bvid or h}",
            "bvid": bvid,
            "title": t,
            "title_hash": h,
            "domain": domain,
            "source": source_tag,
        }
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written += 1
        counts[source_tag] = counts.get(source_tag, 0) + 1
        return True

    # Direct connect to Bilibili (no proxy needed for domestic site)
    with httpx.Client(headers=headers, cookies=cookies, timeout=15.0, trust_env=False) as client:
        with out_path.open("a", encoding="utf-8") as out_f:
            # 1. Popular feed
            for pn in range(1, args.popular_pages + 1):
                if written >= args.max_items:
                    break
                try:
                    r = client.get("https://api.bilibili.com/x/web-interface/popular", params={"pn": pn, "ps": 20})
                    data = r.json()
                    if data.get("code") == 0:
                        for v in data.get("data", {}).get("list", []):
                            record_item(out_f, v.get("bvid", ""), v.get("title", ""), "popular", v.get("tname", "综合"))
                except Exception as exc:
                    print(f"[warn] popular pn={pn}: {exc}")
                time.sleep(0.25)

            # 2. Home recommendations (logged-in cookie)
            for idx in range(1, args.rcmd_pages + 1):
                if written >= args.max_items:
                    break
                try:
                    r = client.get(
                        "https://api.bilibili.com/x/web-interface/index/top/feed/rcmd",
                        params={"fresh_idx": idx, "ps": 20, "version": 1},
                    )
                    data = r.json()
                    if data.get("code") == 0:
                        for v in data.get("data", {}).get("item", []):
                            record_item(out_f, v.get("bvid", ""), v.get("title", ""), "rcmd", v.get("tname", "推荐"))
                except Exception as exc:
                    print(f"[warn] rcmd idx={idx}: {exc}")
                time.sleep(0.25)

            # 3. Partition rankings
            for rid, rname in RANK_RIDS:
                if written >= args.max_items:
                    break
                try:
                    r = client.get("https://api.bilibili.com/x/web-interface/ranking/v2", params={"rid": rid, "type": "all"})
                    data = r.json()
                    if data.get("code") == 0:
                        for v in data.get("data", {}).get("list", []):
                            record_item(out_f, v.get("bvid", ""), v.get("title", ""), "ranking", rname)
                except Exception as exc:
                    print(f"[warn] ranking rid={rid}: {exc}")
                time.sleep(0.2)

            # 4. Balanced keyword search
            for kw in SEARCH_KEYWORDS:
                if written >= args.max_items:
                    break
                for pn in range(1, args.search_pages + 1):
                    if written >= args.max_items:
                        break
                    try:
                        r = client.get(
                            "https://api.bilibili.com/x/web-interface/search/type",
                            params={"search_type": "video", "keyword": kw, "page": pn, "page_size": 20},
                        )
                        data = r.json()
                        if data.get("code") == 0:
                            for v in data.get("data", {}).get("result", []):
                                record_item(out_f, v.get("bvid", ""), v.get("title", ""), "search", kw)
                        elif data.get("code") in (-412, -352):
                            print(f"[warn] search rate-limited code={data.get('code')} on kw={kw}, pausing...")
                            time.sleep(2.0)
                    except Exception as exc:
                        print(f"[warn] search kw={kw} pn={pn}: {exc}")
                    time.sleep(0.35)

            out_f.flush()

    print(json.dumps({"total_written_now": written, "by_source": counts, "output": str(out_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
