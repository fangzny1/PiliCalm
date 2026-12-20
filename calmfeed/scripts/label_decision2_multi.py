"""Resumable, free-first Gemini Decision 2 MULTI-LABEL batch labeler for CalmFeed.

Evaluates BOTH dimensions in a SINGLE Decisions API request per title (ZERO output tokens!):
  - `rage_bait`:    引战 / 群体对立 / 情绪煽动 / 断章取义 / 无脏字阴阳怪气带节奏
  - `anxiety_bait`: 贩卖焦虑 / 恐慌引流 / 卖课搞钱钩子 / 制造阶层/年龄/职场/健康恐慌

Strictly preserves free-first key rotation (Line 2 free -> Line 1 paid on HTTP 429).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import httpx

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"

RAGE_INSTRUCTIONS = (
    "判断这条中文B站视频标题是否属于“引战/群体对立/情绪煽动/断章取义/无脏字阴阳怪气带节奏”。"
    "重点识别：地域/性别/学历/职业/粉圈/品牌互撕对立、贴标签攻击、“破防/急了/洗地/懂的都懂/这也配”等带节奏框架。"
    "豁免：客观新闻、科普辟谣、理性评测对比、教程攻略、美食生活宠物分享、无恶意自嘲玩梗、中性探讨现象。"
)

ANXIETY_INSTRUCTIONS = (
    "判断这条中文B站视频标题是否属于“贩卖焦虑/恐慌引流/卖课搞钱钩子”。"
    "重点识别：制造年龄/职场/裁员/学历/阶层/AI取代/健康恐慌或紧迫感，例如“普通人再不醒悟就完了”“月薪不到X真的废了”"
    "“35岁彻底完蛋”“99%的人都被骗了”“马上删速看”“副业月入过万信息差”“底层逻辑认知觉醒”“再不学就被淘汰”“千万别再吃否则”。"
    "豁免：客观行业/财报分析、平实的技能教程、理性职业建议、真实健康科普、正常新闻报道、无恐慌钩子的日常Vlog/娱乐/美食。"
)


def title_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def load_keys(token_file: Path) -> tuple[str, str]:
    lines = [l.strip() for l in token_file.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    if len(lines) == 1:
        return lines[0], lines[0]
    paid_key, free_key = lines[0], lines[1]
    return free_key, paid_key


def load_existing(out_path: Path) -> tuple[set[str], set[str]]:
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    if not out_path.exists():
        return seen_ids, seen_hashes
    for raw in out_path.read_text(encoding="utf-8-sig").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if obj.get("id"):
            seen_ids.add(str(obj["id"]))
        if obj.get("title_hash"):
            seen_hashes.add(str(obj["title_hash"]))
    return seen_ids, seen_hashes


async def call_one(
    client: httpx.AsyncClient,
    item: dict,
    free_key: str,
    paid_key: str,
    stats: dict,
    free_cooldown_until: list[float],
    semaphore: asyncio.Semaphore,
    max_retries: int = 4,
) -> dict | None:
    payload = {
        "model": "gemini-decision-2",
        "input": f"标题：{item['title']}",
        "questions": {
            "rage_bait": {"type": "noul", "instructions": RAGE_INSTRUCTIONS},
            "anxiety_bait": {"type": "noul", "instructions": ANXIETY_INSTRUCTIONS},
        },
    }
    async with semaphore:
        for attempt in range(max_retries + 1):
            now = time.monotonic()
            use_free = (now >= free_cooldown_until[0]) and (free_key != "")
            key = free_key if use_free else paid_key
            key_tag = "free" if use_free else "paid"
            try:
                r = await client.post(
                    ENDPOINT,
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=30.0,
                )
                if r.status_code == 200:
                    body = r.json()
                    ans = body["answers"]
                    p_rage = float(ans["rage_bait"]["noul"])
                    p_anx = float(ans["anxiety_bait"]["noul"])
                    tokens = int(body.get("usage", {}).get("total_input_tokens", 0))
                    stats[f"{key_tag}_ok"] += 1
                    stats["total_input_tokens"] += tokens
                    return {
                        "id": item["id"],
                        "bvid": item.get("bvid", ""),
                        "title": item["title"],
                        "title_hash": item["title_hash"],
                        "domain": item.get("domain", ""),
                        "source": item.get("source", ""),
                        "soft_rage": round(p_rage, 6),
                        "soft_anxiety": round(p_anx, 6),
                        "label_rage": 1 if p_rage >= 0.50 else 0,
                        "label_anxiety": 1 if p_anx >= 0.50 else 0,
                        "teacher_backend": f"gemini-decision-2-multi:{key_tag}",
                        "labeled_at": int(time.time()),
                    }
                if r.status_code == 429:
                    if use_free:
                        free_cooldown_until[0] = time.monotonic() + 8.0
                        stats["free_429"] += 1
                        continue
                    stats["paid_429"] += 1
                    await asyncio.sleep(1.5 * (2 ** attempt))
                    continue
                if r.status_code >= 500:
                    await asyncio.sleep(1.0 * (2 ** attempt))
                    continue
                stats["errors"] += 1
                print(f"[warn] id={item.get('id')} key={key_tag} status={r.status_code}: {r.text[:160]}")
                return None
            except Exception as exc:
                if attempt >= max_retries:
                    stats["errors"] += 1
                    print(f"[warn] id={item.get('id')} failed: {exc}")
                    return None
                await asyncio.sleep(1.0 * (2 ** attempt))
        stats["errors"] += 1
        return None


async def run(args: argparse.Namespace) -> None:
    free_key, paid_key = load_keys(Path(args.token_file))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_ids, seen_hashes = load_existing(out_path)

    pending: list[dict] = []
    for inp_str in args.input:
        in_path = Path(inp_str)
        if not in_path.exists():
            continue
        for raw in in_path.read_text(encoding="utf-8-sig").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            t = str(obj.get("title", "")).strip()
            if not t:
                continue
            h = str(obj.get("title_hash") or title_hash(t))
            item_id = str(obj.get("id") or h)
            if h in seen_hashes or item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            seen_hashes.add(h)
            obj["id"] = item_id
            obj["title"] = t
            obj["title_hash"] = h
            pending.append(obj)

    if args.limit > 0:
        pending = pending[: args.limit]
    print(json.dumps({"pending": len(pending), "concurrency": args.concurrency}, ensure_ascii=False))
    if not pending:
        return

    stats = {"free_ok": 0, "paid_ok": 0, "free_429": 0, "paid_429": 0, "errors": 0, "total_input_tokens": 0}
    free_cooldown_until = [0.0]
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    write_lock = asyncio.Lock()
    t0 = time.monotonic()
    written = 0

    async with httpx.AsyncClient(proxy=args.proxy or None) as client:
        with out_path.open("a", encoding="utf-8") as out_f:
            async def worker(it: dict) -> None:
                nonlocal written
                res = await call_one(client, it, free_key, paid_key, stats, free_cooldown_until, semaphore)
                if res is not None:
                    async with write_lock:
                        out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        written += 1
                        if written % 200 == 0:
                            out_f.flush()
                            dt = time.monotonic() - t0
                            print(f"[progress] {written}/{len(pending)} ({written / max(dt, 0.1):.1f}/s) free={stats['free_ok']} paid={stats['paid_ok']} free429={stats['free_429']} err={stats['errors']}")

            await asyncio.gather(*(worker(it) for it in pending))
            out_f.flush()

    dt = time.monotonic() - t0
    est_paid_usd = (stats["total_input_tokens"] * (stats["paid_ok"] / max(1, stats["free_ok"] + stats["paid_ok"]))) / 1_000_000.0 * 0.10
    print(json.dumps({"written": written, "elapsed_sec": round(dt, 2), "stats": stats, "est_paid_usd": round(est_paid_usd, 6), "output": str(out_path)}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--proxy", default="http://127.0.0.1:10808")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
