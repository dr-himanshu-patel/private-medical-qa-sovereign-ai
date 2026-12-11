"""Evaluation: quality, quantization cost, latency, and cost crossover.

The sovereign-AI decision is economic as much as technical:
- Hosted API: pay per request, data leaves the building.
- Self-hosted: fixed monthly infrastructure, data stays private,
  marginal cost per request near zero.
Crossover volume = fixed_cost / api_price_per_request. Above it,
self-hosting wins on cost alone; below it, privacy/compliance must
justify the difference. Prices here are stated assumptions, not quotes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .data import make_dataset
from .model import LABELS, LogisticRegression, TfidfVectorizer
from .quantize import model_size_bytes, quantize_int8

# Stated assumptions for the crossover analysis (USD).
API_PRICE_PER_REQUEST = 0.002      # small hosted model, short QA prompt
SELF_HOST_FIXED_MONTHLY = 180.0    # modest GPU VM / amortized workstation


def _metrics(model, vectorizer, test) -> dict:
    correct = 0
    per_label = {label: {"tp": 0, "fp": 0, "fn": 0} for label in LABELS}
    confidence_correct, confidence_wrong = [], []
    start = time.perf_counter()
    for ex in test:
        x = vectorizer.transform_one(ex.question + " " + ex.context)
        probs = model.predict_proba(x)
        pred = max(probs, key=probs.get)
        if pred == ex.label:
            correct += 1
            per_label[pred]["tp"] += 1
            confidence_correct.append(probs[pred])
        else:
            per_label[pred]["fp"] += 1
            per_label[ex.label]["fn"] += 1
            confidence_wrong.append(probs[pred])
    elapsed_ms = (time.perf_counter() - start) * 1000
    f1s = []
    for label in LABELS:
        v = per_label[label]
        precision = v["tp"] / max(v["tp"] + v["fp"], 1)
        recall = v["tp"] / max(v["tp"] + v["fn"], 1)
        f1s.append(2 * precision * recall / max(precision + recall, 1e-9))
    return {
        "accuracy": round(correct / len(test), 3),
        "macro_f1": round(sum(f1s) / len(f1s), 3),
        "latency_ms_per_question": round(elapsed_ms / len(test), 3),
        "avg_confidence_when_correct": round(
            sum(confidence_correct) / max(len(confidence_correct), 1), 3),
        "avg_confidence_when_wrong": round(
            sum(confidence_wrong) / max(len(confidence_wrong), 1), 3),
    }


def train_pipeline():
    train, test = make_dataset()
    vectorizer = TfidfVectorizer().fit(
        [ex.question + " " + ex.context for ex in train])
    X = [vectorizer.transform_one(ex.question + " " + ex.context) for ex in train]
    y = [ex.label for ex in train]
    model = LogisticRegression(n_features=len(vectorizer.vocab)).fit(X, y)
    return model, vectorizer, train, test


def run_evaluation() -> dict:
    model, vectorizer, train, test = train_pipeline()
    quantized = quantize_int8(model)
    crossover = int(SELF_HOST_FIXED_MONTHLY / API_PRICE_PER_REQUEST)
    return {
        "train_examples": len(train),
        "test_examples": len(test),
        "parameters": model.n_parameters(),
        "fp32": {**_metrics(model, vectorizer, test),
                 "size_kb": round(model_size_bytes(model, 4) / 1024, 1)},
        "int8_quantized": {**_metrics(quantized, vectorizer, test),
                           "size_kb": round(model_size_bytes(quantized, 1) / 1024, 1)},
        "cost_crossover": {
            "api_price_per_request_usd": API_PRICE_PER_REQUEST,
            "self_host_fixed_monthly_usd": SELF_HOST_FIXED_MONTHLY,
            "crossover_requests_per_month": crossover,
            "note": "Above crossover volume self-hosting is cheaper on "
                    "cost alone; below it, privacy/compliance must "
                    "justify the fixed cost.",
        },
    }


def write_report(metrics: dict, out_dir: str = "reports") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(metrics, indent=2))
    fp, q = metrics["fp32"], metrics["int8_quantized"]
    co = metrics["cost_crossover"]
    lines = [
        "# Evaluation Report — Private Medical QA (Sovereign AI)",
        "",
        f"Synthetic PubMedQA-style data: {metrics['train_examples']} train / "
        f"{metrics['test_examples']} test, yes/no/maybe labels. "
        f"Model parameters: {metrics['parameters']:,}.",
        "",
        "| Variant | Accuracy | Macro F1 | Size | Latency/question |",
        "|---|---|---|---|---|",
        f"| FP32 (full precision) | {fp['accuracy']:.1%} | {fp['macro_f1']:.3f} | "
        f"{fp['size_kb']} KB | {fp['latency_ms_per_question']} ms |",
        f"| INT8 quantized | {q['accuracy']:.1%} | {q['macro_f1']:.3f} | "
        f"{q['size_kb']} KB | {q['latency_ms_per_question']} ms |",
        "",
        f"Confidence when correct: {fp['avg_confidence_when_correct']}; "
        f"when wrong: {fp['avg_confidence_when_wrong']}. "
        "A model that knows when it is unsure can route low-confidence "
        "questions to a human reviewer.",
        "",
        "## Cost crossover (stated assumptions)",
        "",
        f"- Hosted API: ${co['api_price_per_request_usd']} per request",
        f"- Self-hosted fixed cost: ${co['self_host_fixed_monthly_usd']}/month",
        f"- **Crossover: {co['crossover_requests_per_month']:,} requests/month**",
        "",
        co["note"],
        "",
        "## Limitations",
        "",
        "- Synthetic template data; real PubMedQA is harder and noisier.",
        "- TF-IDF + logistic regression stands in for a fine-tuned small",
        "  language model. The workflow (train, quantize, serve privately,",
        "  measure) is the subject; the architecture is a placeholder.",
        "- Prices are assumptions for the crossover model, not vendor quotes.",
        "- Research/portfolio use only. Not a clinical tool, not medical advice.",
    ]
    path = out / "evaluation.md"
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    m = run_evaluation()
    p = write_report(m)
    print(json.dumps(m, indent=2))
    print(f"\nReport written to {p}")
