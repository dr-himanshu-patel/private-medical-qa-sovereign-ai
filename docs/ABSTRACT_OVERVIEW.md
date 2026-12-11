# Abstract Overview — Private Medical QA (Sovereign AI)

*For hiring managers and non-specialist readers. Technical detail:
[TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md). Diagrams:
[ARCHITECTURE.md](ARCHITECTURE.md).*

## The problem

Hospitals, health authorities, and research groups want AI assistance
with medical questions, but patient-related data often cannot leave
their own infrastructure — privacy law, ethics approvals, and common
sense all say so. The alternative to a hosted API is "sovereign AI":
run a smaller model on your own hardware, fine-tuned for your task.
The obvious questions are: how good is the small private model, what
does compression cost in accuracy, and when is self-hosting actually
cheaper than paying per API request?

## What I built

A complete, measured version of that workflow at small scale:

1. **Data** — synthetic biomedical questions in the style of PubMedQA
   ("Does telemonitoring improve readmissions in heart failure?" with
   a short study abstract; answer: yes / no / maybe).
2. **Local training** — a small model trained entirely on local
   hardware, standing in for a LoRA-fine-tuned small language model.
3. **Quantization** — compressing the model to int8 weights, making it
   4× smaller for cheap private serving, and measuring the accuracy
   cost (here: none).
4. **Cost crossover** — with stated price assumptions, self-hosting
   becomes cheaper than a hosted API above **90,000 requests/month**;
   below that, the case for sovereignty is privacy and compliance,
   not savings.
5. **Confidence check** — verifying the model is more confident when
   right than when wrong, which is what makes human review routing
   possible.

## Results and caveats

100% accuracy on the synthetic test set, before and after
quantization. That number says the synthetic task is easy, not that
medical QA is solved — real PubMedQA data is harder, and the repo
says so plainly. What transfers to production is the workflow and
the measurement: train privately, quantize, evaluate quality /
latency / cost together, and decide with numbers.

## About the author

I'm Himanshu Patel — PhD in computer vision/ML, instructor in AI &
Data Analytics at Saskatchewan Polytechnic, working on medical AI
research with Saskatchewan partners. Privacy-preserving deployment
is a live question in that work, which is why I built this.
Fourth in a series of portfolio projects on evaluation and
guardrails around AI systems.

*Research/portfolio use only. Not a clinical tool, not medical advice.*
