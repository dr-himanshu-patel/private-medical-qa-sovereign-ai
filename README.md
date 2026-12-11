# Private Medical QA — Sovereign Small-Model Fine-Tuning

Independent portfolio project by Dr. Himanshu Patel (2026).

## Problem
Healthcare organizations need AI assistance without sending sensitive data to external APIs. This project fine-tunes and quantizes a small open-weight model for biomedical question answering and benchmarks it against a hosted API baseline.

## Approach
- Fine-tune a small open-weight model (Qwen/Gemma class) with LoRA/QLoRA on PubMedQA
- Quantize for local serving (GGUF/Ollama or vLLM)
- Compare quality, latency, memory, privacy, and cost with a hosted API

## Evaluation
- Accuracy/F1 and calibration
- Tokens per second and memory footprint
- Quality loss after quantization
- Cost crossover volume: self-hosted vs API

## Planned stack
Python, Hugging Face Transformers, PEFT, TRL, bitsandbytes, MLflow

## Status
In development. Research/portfolio use only; not a clinical tool. Model card and responsible-use notes will be included.
