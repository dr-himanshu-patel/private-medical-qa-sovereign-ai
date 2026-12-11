# Dev notes

## 2026-12-10
- Framing decision: the workflow is the project, not the classifier.
  TF-IDF + logistic regression is a labelled stand-in for a LoRA
  fine-tuned small LM. I would rather be explicit than dress it up.
- Synthetic data gives 100% accuracy. Fine for pipeline validation,
  meaningless as a quality claim. README and report both say so.
- Quantization: int8 round-trip costs nothing here. Test guards the
  drop at <= 2 points so a future real model gets judged properly.
- Crossover math is trivial (fixed / per-request) but people rarely
  write it down with assumptions attached. 90k requests/month under
  my assumptions; sensitivity is linear and stated.
- Confidence-when-wrong is empty because there are no errors. Need
  real PubMedQA before calibration means anything.
- TODO: real PubMedQA, Qwen/Gemma + LoRA, GGUF/Ollama serving,
  calibration curve, low-confidence review routing, audit log.
