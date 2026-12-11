# Technical Guide — Private Medical QA (Sovereign AI)

*Engineering deep-dive. Short version: [ABSTRACT_OVERVIEW.md](ABSTRACT_OVERVIEW.md).
Diagrams: [ARCHITECTURE.md](ARCHITECTURE.md).*

## 1. The decision this project supports

"Should we self-host a small model or call a hosted API?" is usually
argued from vibes. It decomposes into measurable parts:

- **Quality gap** — how much accuracy does the small private model
  lose against the task requirement?
- **Compression cost** — what does quantization do to accuracy,
  size, and latency?
- **Economics** — at what request volume does fixed self-host cost
  beat per-request API pricing?
- **Privacy/compliance** — the non-negotiable constraint that often
  decides before economics gets a vote.

This repo implements each part at small scale with the same
interfaces a production version would use.

## 2. Data

Synthetic PubMedQA-style examples (`data.py`): a treatment/condition
question plus an abstract-like context whose evidence sentence
determines the yes/no/maybe label. 720 train / 180 test, seeded.
Template data is linearly separable, hence the perfect test score —
useful for validating the pipeline, useless as a quality claim.
Real PubMedQA (expert-labelled, noisy, longer contexts) is the v2 swap.

## 3. Model: stand-in, honestly labelled

TF-IDF (≤800 features) + multinomial logistic regression, gradient
descent implemented directly (`model.py`). 384 parameters in the
current run. The mapping to production:

| This repo | Production |
|---|---|
| TF-IDF + logistic regression | Qwen/Gemma-class small LM |
| Full weight training | LoRA / QLoRA fine-tuning |
| Int8 weight round-trip | GGUF / AWQ quantization |
| In-process predict | Ollama / vLLM private serving |

Keeping the stand-in dependency-free means the whole workflow —
train, quantize, evaluate, crossover — runs anywhere in seconds,
and the evaluation harness is ready to judge the real model.

## 4. Quantization

Per-row symmetric int8 (`quantize.py`): scale = max|w|/127, round to
integers in [-127, 127], dequantize on use. Storage 4 bytes → 1 byte
per weight. Measured effect here: accuracy 100% → 100%, size
1.5 KB → 0.4 KB. On real language models the same pattern holds
approximately — small quality loss for large memory savings — which
is exactly why quantized local serving is practical. The harness
measures the drop instead of assuming it; the test suite fails if
quantization ever costs more than 2 points of accuracy.

## 5. Confidence and human review

The evaluation reports average confidence when correct vs when wrong.
A model whose confidence separates right from wrong answers can route
low-confidence questions to a human reviewer — the standard pattern
for clinical-adjacent tools. On synthetic data confidence is ~0.996
when correct; the wrong-answer bucket is empty, so calibration claims
wait for real data. The routing design is in the architecture doc.

## 6. Cost crossover model

```
crossover_requests = fixed_monthly_cost / api_price_per_request
                   = $180 / $0.002 = 90,000 requests/month
```

Assumptions are stated in code (`evaluate.py`) and the report, not
hidden: $0.002/request for a small hosted model with short prompts,
$180/month for a modest GPU VM or amortized workstation. Change the
assumptions and the crossover moves linearly — the model's job is to
make that sensitivity explicit. Below crossover, sovereignty must be
justified by privacy/compliance; above it, self-hosting wins on cost
alone and privacy comes free.

## 7. Limitations and next steps

- Synthetic data, perfect score, tiny model. Quality numbers validate
  the pipeline only.
- No calibration curve yet; confidence analysis needs real errors.
- Serving is in-process; no API, batching, or KV-cache concerns —
  those arrive with a real LM and vLLM.
- Next: real PubMedQA, Qwen/Gemma + LoRA fine-tune, GGUF quantization
  via llama.cpp, Ollama serving, calibration + review routing,
  audit logging for compliance.

## 8. Running it

```bash
PYTHONPATH=src python -m medical_qa.cli
PYTHONPATH=src python -m medical_qa.cli --quantized
PYTHONPATH=src python -m medical_qa.evaluate
PYTHONPATH=src python -m unittest discover tests -v
```

Standard library only, Python 3.10+. Research/portfolio use only —
not a clinical tool, not medical advice.
