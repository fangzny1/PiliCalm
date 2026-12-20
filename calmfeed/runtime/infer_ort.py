"""CalmFeed ONNX Runtime inference wrapper with Tier 1 (QNN) -> Tier 2 (XNNPACK) -> Tier 3 (CPU) fallback."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from runtime.tokenizer_lite import LiteBertTokenizer

PROVIDER_PRIORITY = [
    ("QNNExecutionProvider", {"backend_path": "QnnHtp.dll" if False else "libQnnHtp.so"}),
    ("XnnpackExecutionProvider", {}),
    ("CPUExecutionProvider", {}),
]


def classify_action(score: float, normal_max: float = 0.60, fold_max: float = 0.85) -> str:
    if score < normal_max:
        return "show"
    if score <= fold_max:
        return "fold"
    return "hide"


class CalmFeedEngine:
    def __init__(self, model_path: str | Path, vocab_path: str | Path, seq_len: int = 64, prefer_npu: bool = True) -> None:
        self.model_path = str(model_path)
        self.seq_len = seq_len
        self.tokenizer = LiteBertTokenizer(vocab_path)
        self.active_provider = "none"
        self.fallback_log: list[str] = []
        self.session = self._create_session_with_fallback(prefer_npu=prefer_npu)

    def _create_session_with_fallback(self, prefer_npu: bool) -> ort.InferenceSession:
        available = set(ort.get_available_providers())
        candidates = PROVIDER_PRIORITY if prefer_npu else PROVIDER_PRIORITY[1:]
        last_err: Exception | None = None

        for provider_name, provider_opts in candidates:
            if provider_name not in available:
                self.fallback_log.append(f"skip {provider_name}: not compiled into runtime")
                continue
            try:
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if provider_opts:
                    sess = ort.InferenceSession(self.model_path, sess_options=sess_opts, providers=[(provider_name, provider_opts)])
                else:
                    sess = ort.InferenceSession(self.model_path, sess_options=sess_opts, providers=[provider_name])
                self.active_provider = sess.get_providers()[0]
                return sess
            except Exception as exc:
                last_err = exc
                self.fallback_log.append(f"fallback from {provider_name}: {exc}")

        raise RuntimeError(f"All ONNX Runtime execution providers failed: {last_err}")

    def score_title(self, title: str) -> dict:
        ids, mask = self.tokenizer.encode(title, max_length=self.seq_len)
        inp_ids = np.array([ids], dtype=np.int64)
        inp_mask = np.array([mask], dtype=np.int64)
        t0 = time.perf_counter()
        logits = self.session.run(None, {"input_ids": inp_ids, "attention_mask": inp_mask})[0][0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        prob = float(exp[1] / np.sum(exp))
        return {
            "title": title,
            "score": round(prob, 4),
            "action": classify_action(prob),
            "latency_ms": round(dt_ms, 3),
            "provider": self.active_provider,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="CalmFeed ONNX inference demo & latency benchmark.")
    parser.add_argument("--model", default="artifacts/onnx/model_int8.onnx")
    parser.add_argument("--vocab", default="artifacts/onnx/vocab.txt")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--no-npu", action="store_true")
    parser.add_argument("--title", action="append", default=[])
    args = parser.parse_args()

    engine = CalmFeedEngine(args.model, args.vocab, seq_len=args.seq_len, prefer_npu=not args.no_npu)
    titles = args.title or [
        "国家统计局公布前三季度GDP同比增长数据",
        "实测三款百元耳机，到底哪款更适合通勤？",
        "某些人真是又蠢又坏，稍微动动脑子行不行？",
        "笑死，这下某群体又要集体破防跳脚了",
    ]
    results = [engine.score_title(t) for t in titles]

    # Latency benchmark
    sample = titles[0]
    for _ in range(10):
        engine.score_title(sample)
    times = [engine.score_title(sample)["latency_ms"] for _ in range(args.bench_iters)]
    times_sorted = sorted(times)
    p50 = times_sorted[len(times_sorted) // 2]
    p95 = times_sorted[int(len(times_sorted) * 0.95)]
    mean = sum(times) / len(times)

    print(
        json.dumps(
            {
                "available_providers": ort.get_available_providers(),
                "active_provider": engine.active_provider,
                "fallback_log": engine.fallback_log,
                "latency_ms": {"mean": round(mean, 3), "p50": round(p50, 3), "p95": round(p95, 3), "iters": args.bench_iters},
                "samples": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
