import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time
from typing import Any, Dict, List, Optional

from hybrid_wealth_advisor_langgraph import create_wealth_advisor_workflow
from schema import init_db
from callback import TraceHandler




def recall_at_k(gold: Optional[List[str]], got: List[str], k: int = 3) -> Optional[float]:
    if not gold:
        return None
    return len(set(gold) & set(got[:k])) / len(set(gold))


def hit_at_k(gold: Optional[List[str]], got: List[str], k: int = 3) -> Optional[float]:
    if not gold:
        return None
    return 1.0 if set(gold) & set(got[:k]) else 0.0


def avg(rows: List[Dict[str, Any]], key: str) -> float:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else 0.0


def p95(lats: List[float]) -> float:
    if not lats:
        return 0.0
    s = sorted(lats)
    idx = min(int(len(s) * 0.95), len(s) - 1)
    return s[idx]


def run(app, cases: List[Dict[str, Any]], k: int = 3) -> Dict[str, Any]:
    con = init_db()
    rows: List[Dict[str, Any]] = []

    for c in cases:
        h = TraceHandler(con)
        t0 = time.time()
        try:
            app.invoke(
                {
                    "user_query": c["question"],
                    "customer_profile": c.get("customer_profile", {}),
                    "messages": [],
                },
                config={"callbacks": [h]},
            )
        except Exception as e:
            # 单条挂了不中断整轮评测，记一笔延迟和拒答位
            print(f"[eval] case failed: {c.get('question')} -> {e}", file=sys.stderr)
        lat_ms = (time.time() - t0) * 1000.0
        h.flush(badcase_tag=None)

        got = list(h.row.get("retrieved_chunk_ids") or [])
        gold = c.get("expected_chunk_ids") or []
        rows.append(
            {
                "q": c["question"],
                "lat_ms": lat_ms,
                "recall3": recall_at_k(gold, got, k),
                "hit3": hit_at_k(gold, got, k),
                "refused": int(bool(h.row.get("refused"))),
                "expect_refuse": int(bool(c.get("expect_refuse", False))),
                "tok": int(h.row.get("prompt_tokens") or 0)
                + int(h.row.get("completion_tokens") or 0),
            }
        )

    n = len(rows) or 1
    refuse_hit = sum(1 for r in rows if r["refused"] == r["expect_refuse"]) / n

    return {
        "recall@3": round(avg(rows, "recall3"), 4),
        "hit@3": round(avg(rows, "hit3"), 4),
        "refuse_acc": round(refuse_hit, 4),
        "p95_lat_ms": round(p95([r["lat_ms"] for r in rows]), 1),
        "avg_tok": round(avg(rows, "tok"), 1),
        "n": len(rows),
    }


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
        override=False,
    )

    golden_path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") and os.path.exists(sys.argv[1]) else "golden.json"
    out = sys.argv[2] if len(sys.argv) > 2 else (
        sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].endswith(".json") else "eval_baseline.json"
    )

    with open(golden_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    app = create_wealth_advisor_workflow()  # 懒加载，import 本文件不建图
    base = run(app, cases)
    print("BASELINE", base)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(base, f, indent=2, ensure_ascii=False)