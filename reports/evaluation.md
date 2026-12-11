# Evaluation Report — Private Medical QA (Sovereign AI)

Synthetic PubMedQA-style data: 720 train / 180 test, yes/no/maybe labels. Model parameters: 384.

| Variant | Accuracy | Macro F1 | Size | Latency/question |
|---|---|---|---|---|
| FP32 (full precision) | 100.0% | 1.000 | 1.5 KB | 0.049 ms |
| INT8 quantized | 100.0% | 1.000 | 0.4 KB | 0.045 ms |

Confidence when correct: 0.996; when wrong: 0.0. A model that knows when it is unsure can route low-confidence questions to a human reviewer.

## Cost crossover (stated assumptions)

- Hosted API: $0.002 per request
- Self-hosted fixed cost: $180.0/month
- **Crossover: 90,000 requests/month**

Above crossover volume self-hosting is cheaper on cost alone; below it, privacy/compliance must justify the fixed cost.

## Limitations

- Synthetic template data; real PubMedQA is harder and noisier.
- TF-IDF + logistic regression stands in for a fine-tuned small
  language model. The workflow (train, quantize, serve privately,
  measure) is the subject; the architecture is a placeholder.
- Prices are assumptions for the crossover model, not vendor quotes.
- Research/portfolio use only. Not a clinical tool, not medical advice.
