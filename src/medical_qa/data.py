"""Synthetic biomedical QA data, PubMedQA-style (yes / no / maybe).

I generated this instead of downloading PubMedQA so the repo runs
offline with known ground truth. Each example is a research question
plus a short abstract-like context; the label follows from the evidence
phrasing in the context, the same way PubMedQA labels follow from
paper conclusions.

TODO: swap in real PubMedQA and re-run. The model/eval code should
not need to change. This data must never be used for medical advice.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

TREATMENTS = ["metformin", "statin therapy", "vitamin D supplementation",
              "cognitive behavioural therapy", "telemonitoring",
              "probiotic treatment", "aerobic exercise", "low-dose aspirin"]
CONDITIONS = ["type 2 diabetes", "hypertension", "chronic back pain",
              "heart failure", "insomnia", "irritable bowel syndrome",
              "postoperative recovery", "migraine frequency"]
OUTCOMES = ["symptom scores", "hospital readmissions", "blood pressure",
            "quality of life", "disease progression", "recovery time"]

EVIDENCE = {
    "yes": [
        "results showed a significant improvement in {outcome}",
        "the treatment group improved significantly compared with control",
        "a statistically significant benefit was observed for {outcome}",
        "patients receiving treatment had better {outcome} at follow-up",
    ],
    "no": [
        "no significant difference was found between groups",
        "the intervention did not improve {outcome} compared with placebo",
        "outcomes were similar in treatment and control groups",
        "the study found no benefit for {outcome}",
    ],
    "maybe": [
        "results were inconclusive and further trials are needed",
        "a trend toward improvement was seen but did not reach significance",
        "evidence remains mixed across subgroups",
        "the small sample size limits conclusions about {outcome}",
    ],
}


@dataclass
class Example:
    question: str
    context: str
    label: str  # yes | no | maybe


def make_example(rng: random.Random) -> Example:
    treatment = rng.choice(TREATMENTS)
    condition = rng.choice(CONDITIONS)
    outcome = rng.choice(OUTCOMES)
    label = rng.choice(["yes", "no", "maybe"])
    n = rng.choice([48, 96, 120, 240, 512, 1024])
    evidence = rng.choice(EVIDENCE[label]).format(outcome=outcome)
    question = (f"Does {treatment} improve {outcome} in patients "
                f"with {condition}?")
    context = (
        f"A randomized study enrolled {n} patients with {condition}. "
        f"Participants received {treatment} or standard care. "
        f"After follow-up, {evidence}. "
        f"Adverse events were monitored throughout the study period."
    )
    return Example(question, context, label)


def make_dataset(n: int = 900, seed: int = 42) -> tuple[list[Example], list[Example]]:
    rng = random.Random(seed)
    examples = [make_example(rng) for _ in range(n)]
    rng.shuffle(examples)
    split = int(n * 0.8)
    return examples[:split], examples[split:]
