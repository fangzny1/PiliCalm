"""Targeted positive-mining Bilibili scraper for CalmFeed.

Searches controversial / opinionated / fan-war / flame-bait Chinese discourse topics
to enrich the minority positive class (`rage_bait` / `extreme` / `borderline`) before
labeling with `gemini-decision-2`.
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

MINING_KEYWORDS = [
    "彻底破防", "急了 破防", "嘴硬", "回旋镖", "双标 恶心", "吃相太难看", "塌房 爆料",
    "翻车 骂", "洗白 甩锅", "孝子 洗地", "粉丝 互撕", "粉圈 对立", "饭圈 吵翻",
    "男女对立", "打拳 普信", "捞女 彩礼", "结婚 怨种", "原生家庭 炸裂",
    "学历 贬值 垃圾", "985 废物", "专科 本科 歧视", "文科 理科 对立",
    "地域黑 素质", "素质 低下 丢人", "外地人 本地人",
    "小米 华为 互喷", "苹果 安卓 智商税", "电车 油车 吵翻", "遥遥领先 破防",
    "国产 崇洋媚外", "水军 充值 车评", "懂车帝 充值",
    "专家 建议 闭嘴", "砖家 建议", "资本 做局 割韭菜", "韭菜 智商税",
    "职场 霸凌 牛马", "00后 整顿 职场", "老板 压榨 恶心",
    "公知 精日", "反思 赢麻", "润人 破防", "小粉红 互骂",
    "建议 退圈 滚蛋", "停止 卖惨 恶心", "假公益 真", "人设 崩塌",
    "抄袭 融梗 死不承认", "无脑 吹", "无脑 黑", "踩一捧一",
    "到底谁急了", "还有谁敢说", "不会真有人", "典中典 绷不住", "笑死 也就这样",
    "评论区 沦陷", "全网 怒骂", "众怒 活该", "大快人心 活该",
    "教育 毁了", "家长 巨婴", "熊孩子 活该", "老人 坏人 变老",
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
    parser.add_argument("--existing", default="data/raw/bili_titles.jsonl")
    parser.add_argument("--out", default="data/raw/bili_rage_mine.jsonl")
    parser.add_argument("--max-items", type=int, default=1400)
    parser.add_argument("--pages", type=int, default=2)
    args = parser.parse_args()

    cookies = load_cookies(Path(args.cookies))
    seen_bvid: set[str] = set()
    seen_hash: set[str] = set()
    for p in (Path(args.existing), Path(args.out)):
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
    }
    written = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers=headers, cookies=cookies, timeout=15.0, trust_env=False) as client:
        with out_path.open("a", encoding="utf-8") as f:
            for kw in MINING_KEYWORDS:
                if written >= args.max_items:
                    break
                for pn in range(1, args.pages + 1):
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
                                bvid = v.get("bvid", "")
                                t = clean_title(v.get("title", ""))
                                if len(t) < 6 or len(t) > 90:
                                    continue
                                h = title_hash(t)
                                if (bvid and bvid in seen_bvid) or h in seen_hash:
                                    continue
                                if bvid:
                                    seen_bvid.add(bvid)
                                seen_hash.add(h)
                                rec = {"id": f"mine_{bvid or h}", "bvid": bvid, "title": t, "title_hash": h, "domain": kw, "source": "rage_mine"}
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                written += 1
                        elif data.get("code") in (-412, -352):
                            print(f"[warn] rate-limited {data.get('code')} kw={kw}")
                            time.sleep(2.0)
                    except Exception as exc:
                        print(f"[warn] kw={kw} pn={pn}: {exc}")
                    time.sleep(0.28)
            f.flush()
    print(json.dumps({"written": written, "output": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
