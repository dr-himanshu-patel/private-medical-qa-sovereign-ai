"""Ask the locally trained model a biomedical yes/no/maybe question.

Usage:
    PYTHONPATH=src python -m medical_qa.cli
    PYTHONPATH=src python -m medical_qa.cli --quantized
"""
from __future__ import annotations

import argparse

from .evaluate import train_pipeline
from .quantize import quantize_int8

DEMO = [
    ("Does telemonitoring improve hospital readmissions in patients "
     "with heart failure?",
     "A randomized study enrolled 240 patients with heart failure. "
     "Participants received telemonitoring or standard care. After "
     "follow-up, results showed a significant improvement in hospital "
     "readmissions."),
    ("Does vitamin D supplementation improve migraine frequency?",
     "A randomized study enrolled 96 patients with migraine. After "
     "follow-up, no significant difference was found between groups."),
    ("Does probiotic treatment improve irritable bowel syndrome symptoms?",
     "A small pilot study enrolled 48 patients. A trend toward "
     "improvement was seen but did not reach significance."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantized", action="store_true",
                        help="use the int8-quantized model")
    args = parser.parse_args()

    model, vectorizer, _, _ = train_pipeline()
    if args.quantized:
        model = quantize_int8(model)
        print("(int8 quantized model)\n")
    for question, context in DEMO:
        x = vectorizer.transform_one(question + " " + context)
        probs = model.predict_proba(x)
        pred = max(probs, key=probs.get)
        print(f"Q: {question}")
        print(f"A: {pred}  " + "  ".join(
            f"{k}={v:.2f}" for k, v in sorted(probs.items())) + "\n")


if __name__ == "__main__":
    main()
