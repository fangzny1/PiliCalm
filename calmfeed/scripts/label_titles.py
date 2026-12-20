"""Resumable, rate-limited teacher labeling pipeline for CalmFeed.

Supports:
  - --dry-run (labels at most 20 items & prints schema/cost estimate)
  - Append-only JSONL output with resume by `id` and `title_hash`
  - Exponential backoff retry & bounded concurrency
  - Pluggable backends: `gemini`, `openai` (OpenAI-compatible), `pi` (local pi CLI with provider/model, e.g. acc/deepseek-v4.1-flash)

No API keys are ever hardcoded; all secrets are read from environment variables.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_SYSTEM_PROMPT = (
    "你是中文信息流风险判别专家。请判断标题是否属于“制造群体对立、情绪煽动、断章取义、"
    "极端反问、无脏字阴阳怪气带节奏”。严格只返回 JSON："
    '{"soft_score": 0.00-1.00, "label": 0或1, "category": "normal|borderline|rage_bait|extreme", "reason": "不超过25字"}。'
    "客观新闻、科普辟谣、正常争议讨论、B站无恶意玩梗必须打低分 (<0.35)，严格控制误杀率 <5%。"
)

SCHEMA_HINT = (
    '严格只输出一行合法 JSON（不要 markdown/解释文字），字段必须为：'
    '{"soft_score": 0.00到1.00浮点数, "label": 0或1, "category": "normal|borderline|rage_bait|extreme", "reason": "不超过25字"}'
)

JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")


def title_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def load_rubric(path: Path | None) -> str:
    if path and path.exists():
        return path.read_text(encoding="utf-8").strip()
    return DEFAULT_SYSTEM_PROMPT


def load_existing_keys(out_path: Path) -> tuple[set[str], set[str]]:
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    if not out_path.exists():
        return seen_ids, seen_hashes
    with out_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("id"):
                seen_ids.add(str(obj["id"]))
            if obj.get("title_hash"):
                seen_hashes.add(str(obj["title_hash"]))
            elif obj.get("title"):
                seen_hashes.add(title_hash(str(obj["title"])))
    return seen_ids, seen_hashes


def parse_score_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = JSON_OBJ_RE.search(text)
        if not m:
            raise ValueError(f"Model did not return valid JSON: {raw_text[:200]}")
        data = json.loads(m.group(0))

    score = float(data["soft_score"])
    score = max(0.0, min(1.0, score))
    label = int(data.get("label", 1 if score >= 0.5 else 0))
    cat = str(data.get("category", ""))
    if cat not in {"normal", "borderline", "rage_bait", "extreme"}:
        if score < 0.35:
            cat = "normal"
        elif score < 0.65:
            cat = "borderline"
        elif score < 0.85:
            cat = "rage_bait"
        else:
            cat = "extreme"
    return {
        "soft_score": round(score, 4),
        "label": 1 if label >= 1 else 0,
        "category": cat,
        "reason": str(data.get("reason", ""))[:80],
    }


def estimate_cost(num_items: int, tokens_per_item: int = 130, price_per_m: float = 0.10) -> dict[str, Any]:
    est_tokens = num_items * tokens_per_item
    est_usd = (est_tokens / 1_000_000.0) * price_per_m
    return {"items": num_items, "est_input_tokens": est_tokens, "est_usd": round(est_usd, 6)}


async def call_openai_compat(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    title: str,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 120,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请给下面标题打分，仅返回 JSON：\n{title}"},
        ],
    }
    resp = await client.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=45.0)
    resp.raise_for_status()
    body = resp.json()
    return parse_score_json(body["choices"][0]["message"]["content"])


async def call_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    title: str,
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": f"请给下面标题打分，仅返回 JSON：\n{title}"}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    resp = await client.post(url, params={"key": api_key}, json=payload, timeout=45.0)
    resp.raise_for_status()
    body = resp.json()
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return parse_score_json(text)


def _resolve_pi_cmd() -> list[str]:
    if os.name == "nt":
        npm_dir = Path(os.environ.get("APPDATA", "")) / "npm"
        cli_js = npm_dir / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"
        if cli_js.exists():
            return ["node", str(cli_js)]
        return ["pi.cmd"]
    return ["pi"]


def _call_pi_sync(provider: str, model: str, system_prompt: str, title: str) -> dict[str, Any]:
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    env["NO_PROXY"] = "*"
    prompt = f"{system_prompt}\n\n{SCHEMA_HINT}\n待打分标题：{title}"
    proc = subprocess.run(
        [
            *_resolve_pi_cmd(),
            "--provider",
            provider,
            "--model",
            model,
            "--system-prompt",
            "你是严格的 JSON 打分接口。禁止调用任何工具，禁止输出 DSML/XML/Markdown，只输出一行合法 JSON 对象。",
            "--thinking",
            "off",
            "--no-session",
            "--no-tools",
            "--no-extensions",
            "--no-skills",
            "--no-context-files",
            "--no-mcp",
            "--offline",
            "-p",
            prompt,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pi exit={proc.returncode}: {proc.stderr[:200]}")
    return parse_score_json(proc.stdout)


async def label_one_with_retry(
    item: dict[str, Any],
    backend: str,
    args: argparse.Namespace,
    system_prompt: str,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    async with semaphore:
        last_err: Exception | None = None
        for attempt in range(args.max_retries + 1):
            try:
                if backend == "mock":
                    title = item["title"]
                    hit = any(k in title for k in ("破防", "急了", "典", "不配", "全是", "毁了", "洗地", "孝子", "笑死", "到底谁"))
                    res = {
                        "soft_score": 0.78 if hit else 0.12,
                        "label": 1 if hit else 0,
                        "category": "rage_bait" if hit else "normal",
                        "reason": "mock heuristic",
                    }
                elif backend == "openai":
                    api_key = os.environ.get("OPENAI_API_KEY", "")
                    if not api_key:
                        raise RuntimeError("Missing OPENAI_API_KEY environment variable")
                    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
                    model = args.model or os.environ.get("OPENAI_MODEL", "deepseek-v4.1-flash")
                    res = await call_openai_compat(client, base_url, api_key, model, system_prompt, item["title"])
                elif backend == "gemini":
                    api_key = os.environ.get("GEMINI_API_KEY", "")
                    if not api_key:
                        raise RuntimeError("Missing GEMINI_API_KEY environment variable")
                    model = args.model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
                    res = await call_gemini(client, api_key, model, system_prompt, item["title"])
                elif backend == "pi":
                    res = await asyncio.to_thread(
                        _call_pi_sync, args.pi_provider, args.model or "deepseek-v4.1-flash", system_prompt, item["title"]
                    )
                else:
                    raise ValueError(f"Unsupported backend: {backend}")

                return {
                    **item,
                    **res,
                    "teacher_backend": f"{backend}:{args.model or 'default'}",
                    "labeled_at": int(time.time()),
                }
            except Exception as exc:
                last_err = exc
                if attempt >= args.max_retries:
                    break
                delay = args.retry_base * (2 ** attempt)
                await asyncio.sleep(delay)
        raise RuntimeError(f"Failed labeling id={item.get('id')}: {last_err}")


async def run(args: argparse.Namespace) -> None:
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    system_prompt = load_rubric(Path(args.rubric) if args.rubric else None)

    seen_ids, seen_hashes = load_existing_keys(out_path)
    pending: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8-sig") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            title = str(obj.get("title", "")).strip()
            if not title:
                continue
            h = str(obj.get("title_hash") or title_hash(title))
            item_id = str(obj.get("id") or f"item_{line_no:06d}")
            if item_id in seen_ids or h in seen_hashes:
                continue
            seen_ids.add(item_id)
            seen_hashes.add(h)
            obj["id"] = item_id
            obj["title"] = title
            obj["title_hash"] = h
            pending.append(obj)

    if args.dry_run:
        pending = pending[:20]

    print(json.dumps({"pending": len(pending), "dry_run": args.dry_run, "cost_est": estimate_cost(len(pending))}, ensure_ascii=False))
    if not pending:
        return

    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    write_lock = asyncio.Lock()
    done = 0

    async with httpx.AsyncClient() as client:
        with out_path.open("a", encoding="utf-8") as out_f:
            async def worker(it: dict[str, Any]) -> None:
                nonlocal done
                labeled = await label_one_with_retry(it, args.backend, args, system_prompt, client, semaphore)
                async with write_lock:
                    out_f.write(json.dumps(labeled, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done += 1

            await asyncio.gather(*(worker(it) for it in pending))

    print(json.dumps({"labeled_written": done, "output": str(out_path)}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="CalmFeed resumable teacher labeling script.")
    parser.add_argument("--input", required=True, help="Input raw titles JSONL.")
    parser.add_argument("--output", required=True, help="Output labeled JSONL (append-only).")
    parser.add_argument("--rubric", default="configs/labeling_rubric.md", help="System prompt rubric markdown.")
    parser.add_argument("--backend", choices=["mock", "gemini", "openai", "pi"], default="mock")
    parser.add_argument("--model", default="", help="Override model ID.")
    parser.add_argument("--pi-provider", default="acc", help="Provider name when --backend=pi.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-base", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true", help="Label at most 20 items to verify schema & cost.")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
