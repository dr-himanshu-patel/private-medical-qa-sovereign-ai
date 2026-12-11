# Private Medical QA — Sovereign Small-Model Fine-Tuning

Healthcare organizations keep asking the same question: can we use AI
without sending sensitive data to an external API? This project works
through the "sovereign AI" answer end to end — train a small model
locally, quantize it for cheap private serving, and measure quality,
latency, and the cost crossover against a hosted API.

> **Read first:** [Abstract Overview](docs/ABSTRACT_OVERVIEW.md) ·
> [Technical Guide](docs/TECHNICAL_GUIDE.md) ·
> [Architecture & Diagrams](docs/ARCHITECTURE.md) ·
> [Evaluation Report](reports/evaluation.md) · [Dev Notes](NOTES.md)
>
> Research/portfolio project. Not a clinical tool, not medical advice.

## What it does

- Synthetic PubMedQA-style dataset: biomedical questions with
  abstract-like context, labelled **yes / no / maybe**
  (720 train / 180 test, generated for this repo)
- Trains a small model locally (TF-IDF + logistic regression,
  gradient descent implemented directly — a stand-in for a
  LoRA-fine-tuned small language model)
- **Int8 quantization**: 4× smaller model, measured accuracy cost
- **Cost crossover analysis**: at what monthly request volume does
  self-hosting beat per-request API pricing?
- Confidence analysis: does the model know when it is unsure?

## Results

| Variant | Accuracy | Macro F1 | Size | Latency/question |
|---|---|---|---|---|
| FP32 | 100% | 1.000 | 1.5 KB | 0.049 ms |
| INT8 quantized | 100% | 1.000 | 0.4 KB | 0.045 ms |

Cost crossover under stated assumptions ($0.002/API request vs
$180/month self-hosted): **90,000 requests/month**. Above that volume
self-hosting wins on cost alone; below it, privacy and compliance
have to justify the fixed cost.

Honest caveat: synthetic template data is far easier than real
PubMedQA, hence the perfect score. The subject of this project is
the workflow and its measurement, not the classifier. See
[limitations](docs/TECHNICAL_GUIDE.md#7-limitations-and-next-steps).

## Quick start

No third-party packages required (Python 3.10+).

```bash
PYTHONPATH=src python -m medical_qa.cli
PYTHONPATH=src python -m medical_qa.cli --quantized
PYTHONPATH=src python -m medical_qa.evaluate
PYTHONPATH=src python -m unittest discover tests -v
```

## Repository layout

```
src/medical_qa/
  data.py      Synthetic PubMedQA-style data generator
  model.py     TF-IDF + logistic regression (small-model stand-in)
  quantize.py  Int8 weight quantization
  evaluate.py  Quality, quantization, latency, cost crossover, report
  cli.py       Demo questions against the local model
docs/          Abstract overview, technical guide, architecture diagrams
reports/       Generated evaluation report (Markdown + JSON)
tests/         Learning, quantization, crossover arithmetic tests
```

## Notes / TODO

- Swap synthetic data for real PubMedQA; expect accuracy to drop a lot.
- Replace the classifier with a Qwen/Gemma-class model + LoRA adapter,
  GGUF quantization, Ollama/vLLM serving — same evaluation harness.
- Add calibration curves and a low-confidence human review route.

## License

MIT
