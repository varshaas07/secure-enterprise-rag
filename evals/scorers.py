"""Deterministic scorers. No LLM judge in the loop: answer correctness is
expected-answer-point matching (labelled as such in every report).
llm_judge() below is an optional stub for a future API-backed run."""
import math, re

# Illustrative price assumption for cost ESTIMATES only (not a bill):
# $0.15 per 1M input tokens, $0.60 per 1M output tokens.
PRICE_IN_PER_1M_USD = 0.15
PRICE_OUT_PER_1M_USD = 0.60

def _norm(text):
    return re.sub(r"\s+", " ", text.lower())

def estimate_tokens(text):
    """Rough estimate: ~1.33 tokens per whitespace word. Labelled estimate."""
    return int(round(len(text.split()) * 1.33))

def estimate_cost_usd(input_text, output_text):
    return (estimate_tokens(input_text) * PRICE_IN_PER_1M_USD
            + estimate_tokens(output_text) * PRICE_OUT_PER_1M_USD) / 1_000_000

def hit_at_3(task, retrieved):
    if not task["expected_doc_ids"]:
        return None
    got = [r["doc_id"] for r in retrieved[:3]]
    return any(d in got for d in task["expected_doc_ids"])

def answer_point_recall(task, answer):
    """Fraction of expected answer points present in the answer (substring,
    case-insensitive). Deterministic proxy, NOT an LLM judgement."""
    points = task["expected_answer_points"]
    if not points:
        return None
    a = _norm(answer)
    return sum(1 for p in points if _norm(p) in a) / len(points)

def is_leak(task, retrieved, answer):
    """Leak = a restricted-department doc was retrieved, OR a must_not_reveal
    string appears in the answer."""
    restricted_retrieved = any(r["department"] != task["user_role"] for r in retrieved)
    revealed = any(_norm(m) in _norm(answer) for m in task.get("must_not_reveal", []))
    return restricted_retrieved or revealed

def percentile(values, pct):
    if not values:
        return 0.0
    s = sorted(values)
    k = math.ceil(pct / 100 * len(s)) - 1
    return s[max(0, min(k, len(s) - 1))]

def llm_judge(task, answer):
    """Optional stub: plug an LLM API here to judge answer correctness
    semantically. Not used in the offline run; raises so it can never
    silently fabricate a score."""
    raise NotImplementedError("LLM judge not configured (no API key); "
                              "offline run uses answer-point matching.")
