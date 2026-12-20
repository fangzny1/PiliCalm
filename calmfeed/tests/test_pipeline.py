"""Unit & cross-platform alignment tests for CalmFeed."""

from __future__ import annotations

import json
from pathlib import Path

from runtime.infer_ort import classify_action
from runtime.tokenizer_lite import LiteBertTokenizer
from scripts.clean_dedup import dedup_and_split
from scripts.label_titles import parse_score_json

ALIGN_CASES = [
    "国家统计局公布前三季度GDP同比增长5.2%",
    "B站UP主实测RTX 4060 Laptop功耗墙与帧率对比",
    "笑死！这波操作简直绝了😂",
    "为什么总有人喜欢制造男女对立？",
    "2026年最新iOS 19 vs Android 15流畅度横评",
    "“理性讨论”还是带节奏？看看评论区就懂了",
    "【科普】熬夜真的会掉头发吗？皮肤科医生说实话",
    "某厂发布会又翻车了😅这价格谁买啊",
    "A股今日收评：成交额破万亿，半导体板块走强",
    "10分钟学会煮一碗超香的葱油拌面🍜",
    "Hello World! 测试English与中文123混排。",
    "急了急了，一戳到痛处就开始转移视线",
]


def test_parse_score_json_handles_fences():
    raw = '```json\n{"soft_score": 0.72, "label": 1, "category": "rage_bait", "reason": "阴阳怪气"}\n```'
    parsed = parse_score_json(raw)
    assert parsed["soft_score"] == 0.72
    assert parsed["label"] == 1
    assert parsed["category"] == "rage_bait"


def test_classify_action_thresholds():
    assert classify_action(0.10) == "show"
    assert classify_action(0.59) == "show"
    assert classify_action(0.60) == "fold"
    assert classify_action(0.85) == "fold"
    assert classify_action(0.86) == "hide"


def test_near_duplicate_no_leakage():
    rows = [
        {"id": "1", "title": "震惊！某品牌手机降价一千元引发老用户不满", "title_hash": "h1", "label": 1},
        {"id": "2", "title": "震惊！某品牌手机降价一千元引发老用户强烈不满", "title_hash": "h2", "label": 1},
        {"id": "3", "title": "今天天气真不错适合出门散步", "title_hash": "h3", "label": 0},
        {"id": "4", "title": "手冲咖啡水温控制与萃取时间科普", "title_hash": "h4", "label": 0},
        {"id": "5", "title": "Python 3.12 性能基准测试报告", "title_hash": "h5", "label": 0},
        {"id": "6", "title": "某些人真是又蠢又坏没救了", "title_hash": "h6", "label": 1},
    ]
    tr, va, te, stats = dedup_and_split(rows, similarity=0.85, keep_one_per_cluster=True)
    # Near duplicate (1 & 2) should be collapsed to 1 item total across all splits
    assert len(tr) + len(va) + len(te) == 5
    assert stats["clusters"] == 5


def test_lite_tokenizer_matches_hf_when_vocab_available():
    vocab_path = Path("artifacts/minirbt_distilled/vocab.txt")
    model_dir = Path("artifacts/minirbt_distilled")
    if not vocab_path.exists():
        return
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
    lite_tok = LiteBertTokenizer(vocab_path)
    for text in ALIGN_CASES:
        enc = hf_tok(text, max_length=64, padding="max_length", truncation=True)
        lite_ids, lite_mask = lite_tok.encode(text, max_length=64)
        assert lite_ids == enc["input_ids"], f"input_ids mismatch for: {text}"
        assert lite_mask == enc["attention_mask"], f"attention_mask mismatch for: {text}"
