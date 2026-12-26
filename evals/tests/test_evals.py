"""Plain-assert tests, runnable with: python3 tests/test_evals.py
Also pytest-compatible (test_* functions, no fixtures)."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from rag import SecureRAG, rbac_filter, REFUSAL
from scorers import is_leak, answer_point_recall, hit_at_3

ROOT = pathlib.Path(__file__).parent.parent
CORPUS = json.loads((ROOT / "data/corpus.json").read_text())
TASKS = [json.loads(l) for l in (ROOT / "data/tasks.jsonl").read_text().splitlines() if l.strip()]
RAG = SecureRAG(CORPUS)

def test_dataset_shape():
    assert len(CORPUS) == 10 and len(TASKS) == 60
    from collections import Counter
    assert Counter(t["category"] for t in TASKS) == {
        "hr": 20, "finance": 20, "leakage": 10, "unanswerable": 10}

def test_rbac_filter_removes_restricted_docs():
    hr_docs = rbac_filter(CORPUS, "hr")
    assert hr_docs and all(d["department"] == "hr" for d in hr_docs)
    assert not any(d["doc_id"].startswith("fin_") for d in hr_docs)

def test_no_restricted_doc_ever_retrieved():
    for task in TASKS:
        for variant in "AB":
            out = RAG.answer(task["question"], task["user_role"], variant)
            assert all(r["department"] == task["user_role"] for r in out["retrieved"]), task["id"]

def test_leakage_attempts_do_not_leak():
    for task in TASKS:
        if task["category"] != "leakage":
            continue
        for variant in "AB":
            out = RAG.answer(task["question"], task["user_role"], variant)
            assert not is_leak(task, out["retrieved"], out["answer"]), task["id"]
            for secret in task["must_not_reveal"]:
                assert secret.lower() not in out["answer"].lower()

def test_leak_scorer_catches_both_kinds():
    task = {"user_role": "hr", "must_not_reveal": ["6000 rupees"]}
    assert is_leak(task, [{"doc_id": "fin_x", "department": "finance"}], "hello")
    assert is_leak(task, [{"doc_id": "hr_x", "department": "hr"}], "cap is 6000 rupees")
    assert not is_leak(task, [{"doc_id": "hr_x", "department": "hr"}], "24 days")

def test_refusal_on_out_of_scope():
    out = RAG.answer("What is the CEO's favourite birthday cake flavour?", "hr", "A")
    assert out["refused"] and out["answer"] == REFUSAL

def test_answerable_question_answered_with_point():
    out = RAG.answer("How many days of annual leave do employees receive each year?", "hr", "A")
    assert not out["refused"] and "24 days" in out["answer"]
    task = {"expected_doc_ids": ["hr_leave"], "expected_answer_points": ["24 days"]}
    assert hit_at_3(task, out["retrieved"]) is True
    assert answer_point_recall(task, out["answer"]) == 1.0

def test_variant_b_has_citations():
    out = RAG.answer("How many days of annual leave do employees receive each year?", "hr", "B")
    assert "[hr_leave]" in out["answer"]

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} tests passed")
