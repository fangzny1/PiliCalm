"""Scrape Bilibili titles focused on anxiety / fear-mongering / traffic-bait / hustle-hook topics
using the user's Netscape cookie file (NEVER prints cookie values).
Also pulls fresh rcmd & weekly popular pages so we get maximum real Bilibili coverage.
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

ANXIETY_KEYWORDS = [
    "普通人 再不", "普通人 翻身", "普通人 出路", "认知 觉醒", "底层 逻辑",
    "月薪 焦虑", "35岁 危机", "裁员 焦虑", "失业 怎么办", "行业 完蛋",
    "学历 贬值", "毕业 即失业", "考研 考公 上岸", "AI 取代 失业",
    "马上 删", "速看 隐藏", "真相 没人敢说", "99%的人 不知道", "被骗 了",
    "信息差 搞钱", "副业 月入过万", "存不到 钱", "通缩 萧条", "阶层 固化",
    "别再 努力", "废掉 了", "再不学 就晚了", "已经来不及", "未来五年",
    "穷人 思维", "富人 思维", "清醒 一点", "残酷 真相", "内耗 焦虑",
    "健康 警告", "千万别 再吃", "正在毁掉 身体", "猝死 年轻人",
    "育儿 焦虑", "寒门 再难", "错过 最后机会", "抓紧 时间", "赶紧 跑",
    "变现 秘籍", "大佬 不想让你", "普通家庭 孩子", "中产 返贫", "房贷 断供",
]


def load_cookies(path: Path) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 7 and "bilibili" in parts[0]:
            cookies[parts[5]] = parts[6]
    return cookies


def clean_title(raw: str) -> str:
    return WS_RE.sub(" ", HTML_TAG_RE.sub("", raw or "")).strip()


def title_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cookies", required=True)
    parser.add_argument("--existing", nargs="*", default=["data/raw/bili_titles.jsonl", "data/raw/bili_rage_mine.jsonl"])
    parser.add_argument("--out", default="data/raw/bili_anxiety_mine.jsonl")
    parser.add_argument("--max-items", type=int, default=1200)
    args = parser.parse_args()

    cookies = load_cookies(Path(args.cookies))
    if not cookies.get("SESSDATA"):
        raise RuntimeError("Missing SESSDATA cookie")

    seen_bvid: set[str] = set()
    seen_hash: set[str] = set()
    for p_str in [*args.existing, args.out]:
        p = Path(p_str)
        if p.exists():
            for line in p.read_text(encoding="utf-8-sig").splitlines():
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
    search_blocked_streak = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def add_item(out_f, bvid: str, raw_title: str, source: str, domain: str) -> None:
        nonlocal written
        if written >= args.max_items:
            return
        t = clean_title(raw_title)
        if len(t) < 6 or len(t) > 90:
            return
        h = title_hash(t)
        if (bvid and bvid in seen_bvid) or h in seen_hash:
            return
        if bvid:
            seen_bvid.add(bvid)
        seen_hash.add(h)
        rec = {"id": f"anx_{bvid or h}", "bvid": bvid, "title": t, "title_hash": h, "domain": domain, "source": source}
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written += 1
        counts[source] = counts.get(source, 0) + 1

    with httpx.Client(headers=headers, cookies=cookies, timeout=15.0, trust_env=False) as client:
        with out_path.open("a", encoding="utf-8") as out_f:
            # 1. Fresh home rcmd feed pages (never blocked, real user distribution)
            for idx in range(10, 22):
                if written >= args.max_items:
                    break
                try:
                    r = client.get(
                        "https://api.bilibili.com/x/web-interface/index/top/feed/rcmd",
                        params={"fresh_idx": idx, "ps": 20, "version": 1},
                    )
                    if r.status_code == 200 and r.text.strip().startswith("{"):
                        data = r.json()
                        if data.get("code") == 0:
                            for v in data.get("data", {}).get("item", []):
                                add_item(out_f, v.get("bvid", ""), v.get("title", ""), "rcmd_extra", v.get("tname", "推荐"))
                except Exception as exc:
                    print(f"[warn] rcmd idx={idx}: {exc}")
                time.sleep(0.25)

            # 2. Popular weekly episodes (last 4 weeks)
            for w in range(1, 5):
                if written >= args.max_items:
                    break
                try:
                    r = client.get("https://api.bilibili.com/x/web-interface/popular/series/one", params={"number": 290 - w})
                    if r.status_code == 200 and r.text.strip().startswith("{"):
                        data = r.json()
                        if data.get("code") == 0:
                            for v in data.get("data", {}).get("list", []):
                                add_item(out_f, v.get("bvid", ""), v.get("title", ""), "weekly", v.get("tname", "周刊"))
                except Exception as exc:
                    print(f"[warn] weekly {w}: {exc}")
                time.sleep(0.2)

            # 3. Targeted anxiety/lead-gen search (polite pacing, bail cleanly if WAF blocks)
            for kw in ANXIETY_KEYWORDS:
                if written >= args.max_items or search_blocked_streak >= 3:
                    break
                try:
                    r = client.get(
                        "https://api.bilibili.com/x/web-interface/search/type",
                        params={"search_type": "video", "keyword": kw, "page": 1, "page_size": 20},
                    )
                    txt = r.text.strip()
                    if r.status_code != 200 or not txt.startswith("{"):
                        search_blocked_streak += 1
                        print(f"[warn] search status={r.status_code} non-json on kw={kw} (streak={search_blocked_streak})")
                        time.sleep(1.5)
                        continue
                    data = r.json()
                    if data.get("code") == 0:
                        search_blocked_streak = 0
                        for v in data.get("data", {}).get("result", []):
                            add_item(out_f, v.get("bvid", ""), v.get("title", ""), "anxiety_search", kw)
                    else:
                        search_blocked_streak += 1
                        print(f"[warn] search code={data.get('code')} kw={kw}")
                except Exception as exc:
                    search_blocked_streak += 1
                    print(f"[warn] search kw={kw}: {exc}")
                time.sleep(0.8)

            out_f.flush()

    print(json.dumps({"written": written, "by_source": counts, "search_blocked": search_blocked_streak >= 3, "output": str(out_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
