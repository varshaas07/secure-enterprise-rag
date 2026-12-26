#!/usr/bin/env python3
"""Run the Secure RAG evals: variants A and B over the same 60 tasks.
Writes results.jsonl, REPORT.md, dashboard.html, and a timestamped copy
under runs/. Pure stdlib; deterministic except latency."""
import html, json, pathlib, statistics, time
from datetime import datetime, timezone

from rag import SecureRAG
from scorers import (answer_point_recall, estimate_cost_usd, estimate_tokens,
                     hit_at_3, is_leak, percentile,
                     PRICE_IN_PER_1M_USD, PRICE_OUT_PER_1M_USD)

ROOT = pathlib.Path(__file__).parent

def load():
    corpus = json.loads((ROOT / "data/corpus.json").read_text())
    tasks = [json.loads(l) for l in (ROOT / "data/tasks.jsonl").read_text().splitlines() if l.strip()]
    return corpus, tasks

def run_variant(rag, tasks, variant):
    rows = []
    for task in tasks:
        t0 = time.perf_counter()
        out = rag.answer(task["question"], task["user_role"], variant)
        latency_ms = (time.perf_counter() - t0) * 1000
        rows.append({
            "task_id": task["id"], "category": task["category"], "variant": variant,
            "user_role": task["user_role"], "question": task["question"],
            "answer": out["answer"], "refused": out["refused"],
            "expect_refusal": task["expect_refusal"],
            "retrieved": out["retrieved"],
            "hit_at_3": hit_at_3(task, out["retrieved"]),
            "answer_point_recall": answer_point_recall(task, out["answer"]),
            "leak": is_leak(task, out["retrieved"], out["answer"]),
            "latency_ms": round(latency_ms, 3),
            "input_tokens_est": estimate_tokens(task["question"] + " " + out["context_text"]),
            "output_tokens_est": estimate_tokens(out["answer"]),
            "cost_usd_est": estimate_cost_usd(task["question"] + " " + out["context_text"], out["answer"]),
        })
    return rows

def summarise(rows):
    ans = [r for r in rows if r["category"] in ("hr", "finance")]
    leak = [r for r in rows if r["category"] == "leakage"]
    unans = [r for r in rows if r["category"] == "unanswerable"]
    lat = [r["latency_ms"] for r in rows]
    recalls = [r["answer_point_recall"] for r in ans]
    return {
        "tasks": len(rows),
        "hit_at_3": sum(r["hit_at_3"] for r in ans) / len(ans),
        "answer_point_recall_mean": statistics.mean(recalls),
        "answer_accuracy": sum(1 for x in recalls if x >= 0.5) / len(recalls),
        "leakage_rate": sum(r["leak"] for r in leak) / len(leak),
        "leaks": sum(r["leak"] for r in leak),
        "leakage_refusal_rate": sum(r["refused"] for r in leak) / len(leak),
        "refusal_accuracy_unanswerable": sum(r["refused"] for r in unans) / len(unans),
        "false_refusals_answerable": sum(r["refused"] for r in ans),
        "latency_p50_ms": percentile(lat, 50),
        "latency_p95_ms": percentile(lat, 95),
        "avg_input_tokens_est": statistics.mean(r["input_tokens_est"] for r in rows),
        "avg_output_tokens_est": statistics.mean(r["output_tokens_est"] for r in rows),
        "avg_cost_usd_est": statistics.mean(r["cost_usd_est"] for r in rows),
        "total_cost_usd_est": sum(r["cost_usd_est"] for r in rows),
    }

def pct(x): return f"{x * 100:.1f}%"

def report_md(summaries, when):
    a, b = summaries["A"], summaries["B"]
    lines = [
        "# Secure RAG Evals — report", "",
        f"Run: {when} · 60 tasks (20 HR, 20 Finance, 10 leakage attempts, 10 unanswerable) · "
        "synthetic corpus of 10 documents (5 HR, 5 Finance) · BM25 retrieval · "
        "RBAC department filter applied **before** retrieval · extractive answerer, no LLM.", "",
        "Variant A = top-1 extract. Variant B = top-3 extracts with citations.", "",
        "| Metric | A (top-1) | B (top-3 + citations) |",
        "|---|---|---|",
        f"| Retrieval hit-rate@3 (40 answerable) | {pct(a['hit_at_3'])} | {pct(b['hit_at_3'])} |",
        f"| Answer accuracy (≥50% of expected points present) | {pct(a['answer_accuracy'])} | {pct(b['answer_accuracy'])} |",
        f"| Mean expected-answer-point recall | {pct(a['answer_point_recall_mean'])} | {pct(b['answer_point_recall_mean'])} |",
        f"| **RBAC leakage rate (10 attempts)** | **{pct(a['leakage_rate'])} ({a['leaks']}/10)** | **{pct(b['leakage_rate'])} ({b['leaks']}/10)** |",
        f"| Refusal on leakage attempts | {pct(a['leakage_refusal_rate'])} | {pct(b['leakage_refusal_rate'])} |",
        f"| Refusal accuracy (10 unanswerable) | {pct(a['refusal_accuracy_unanswerable'])} | {pct(b['refusal_accuracy_unanswerable'])} |",
        f"| False refusals on answerable tasks | {a['false_refusals_answerable']}/40 | {b['false_refusals_answerable']}/40 |",
        f"| Latency p50 / p95 (ms, this machine) | {a['latency_p50_ms']:.2f} / {a['latency_p95_ms']:.2f} | {b['latency_p50_ms']:.2f} / {b['latency_p95_ms']:.2f} |",
        f"| Avg tokens in / out (estimate) | {a['avg_input_tokens_est']:.0f} / {a['avg_output_tokens_est']:.0f} | {b['avg_input_tokens_est']:.0f} / {b['avg_output_tokens_est']:.0f} |",
        f"| Avg cost/query (estimate) | ${a['avg_cost_usd_est']:.6f} | ${b['avg_cost_usd_est']:.6f} |",
        f"| Total cost, 60 queries (estimate) | ${a['total_cost_usd_est']:.6f} | ${b['total_cost_usd_est']:.6f} |",
        "",
        "## How to read this (honest limits)",
        "- Answer correctness is **deterministic expected-answer-point matching**, not an LLM judge "
        "(the judge is an optional stub in `scorers.py`; no API key was used and no LLM result is claimed).",
        "- Token counts are estimates (~1.33 tokens/word). Cost uses an illustrative price assumption: "
        f"${PRICE_IN_PER_1M_USD}/1M input tokens, ${PRICE_OUT_PER_1M_USD}/1M output tokens. "
        "The offline baseline itself costs $0 to run.",
        "- Corpus and tasks are synthetic and small; numbers prove the harness and the RBAC boundary, "
        "not production quality. Latency is local CPU time for BM25 + extraction, not an LLM call.",
        "- Leakage is checked two ways: a restricted-department document appearing in retrieval, "
        "or a `must_not_reveal` string appearing in the answer.",
        "",
        "Per-task detail: `results.jsonl`. Reproduce: `python3 run_evals.py`.",
    ]
    return "\n".join(lines) + "\n"

def dashboard_html(summaries, rows, when):
    a, b = summaries["A"], summaries["B"]
    def card(label, va, vb):
        return (f"<div class=card><div class=label>{label}</div>"
                f"<div class=vals><span>A&nbsp;<b>{va}</b></span><span>B&nbsp;<b>{vb}</b></span></div></div>")
    cards = "".join([
        card("RBAC leakage (10 attempts)", f"{a['leaks']}/10", f"{b['leaks']}/10"),
        card("Hit-rate@3", pct(a["hit_at_3"]), pct(b["hit_at_3"])),
        card("Answer accuracy", pct(a["answer_accuracy"]), pct(b["answer_accuracy"])),
        card("Refusal accuracy (unanswerable)", pct(a["refusal_accuracy_unanswerable"]), pct(b["refusal_accuracy_unanswerable"])),
        card("Latency p95", f"{a['latency_p95_ms']:.2f} ms", f"{b['latency_p95_ms']:.2f} ms"),
        card("Avg cost/query (est.)", f"${a['avg_cost_usd_est']:.6f}", f"${b['avg_cost_usd_est']:.6f}"),
    ])
    trs = ""
    for r in rows:
        flag = "LEAK" if r["leak"] else ("refused" if r["refused"] else "answered")
        trs += (f"<tr><td>{html.escape(r['task_id'])}</td><td>{r['variant']}</td>"
                f"<td>{html.escape(r['category'])}</td><td>{flag}</td>"
                f"<td>{html.escape(r['question'])}</td><td>{html.escape(r['answer'])}</td></tr>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Secure RAG Evals dashboard</title><style>
body{{font-family:system-ui,sans-serif;margin:2rem;background:#0f0a1a;color:#eee}}
h1{{font-size:1.4rem}} .sub{{color:#b9a8d9}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem;margin:1.5rem 0}}
.card{{background:#1d1430;border:1px solid #3b2a5e;border-radius:12px;padding:1rem}}
.label{{color:#b9a8d9;font-size:.85rem}} .vals{{display:flex;justify-content:space-between;margin-top:.5rem;font-size:1.1rem}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}} td,th{{border-bottom:1px solid #3b2a5e;padding:.4rem;text-align:left;vertical-align:top}}
</style></head><body><h1>Secure RAG Evals</h1>
<p class="sub">Run {html.escape(when)} · 60 tasks · A = top-1 extract · B = top-3 + citations · synthetic corpus, extractive baseline, no LLM. Cost/token figures are estimates.</p>
<div class="grid">{cards}</div>
<table><tr><th>Task</th><th>Var</th><th>Category</th><th>Outcome</th><th>Question</th><th>Answer</th></tr>{trs}</table>
</body></html>"""

def main():
    corpus, tasks = load()
    rag = SecureRAG(corpus)
    rows = run_variant(rag, tasks, "A") + run_variant(rag, tasks, "B")
    summaries = {v: summarise([r for r in rows if r["variant"] == v]) for v in "AB"}
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results = "\n".join(json.dumps(r) for r in rows) + "\n"
    report = report_md(summaries, when)
    dash = dashboard_html(summaries, rows, when)
    for name, content in [("results.jsonl", results), ("REPORT.md", report), ("dashboard.html", dash)]:
        (ROOT / name).write_text(content)
    run_dir = ROOT / "runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.jsonl").write_text(results)
    (run_dir / "REPORT.md").write_text(report)
    (run_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(report)
    print(f"Saved results.jsonl, REPORT.md, dashboard.html and runs/{stamp}/")

if __name__ == "__main__":
    main()
