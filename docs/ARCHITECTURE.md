# Architecture — Private Medical QA (Sovereign AI)

Diagrams are Mermaid; GitHub renders them natively.

## 1. System block diagram

```mermaid
flowchart TB
    subgraph Private["Private infrastructure (data never leaves)"]
        DATA["Biomedical QA data<br/>(synthetic PubMedQA-style)"]
        TRAIN["Local training<br/>small model fine-tuning"]
        QUANT["Int8 quantization<br/>4x smaller"]
        SERVE["Private serving<br/>local inference"]
        DATA --> TRAIN --> QUANT --> SERVE
    end

    subgraph Compare["Decision analysis"]
        EVAL["Evaluation<br/>accuracy · F1 · latency<br/>confidence"]
        COST["Cost crossover model<br/>API per-request vs<br/>fixed self-host cost"]
    end

    USER["Clinician / researcher<br/>question + abstract"]
    API["Hosted API alternative<br/>pay per request<br/>data leaves building"]

    USER --> SERVE
    SERVE --> EVAL
    EVAL --> COST
    API -.->|"compared in analysis"| COST
```

## 2. Training and quantization flowchart

```mermaid
flowchart TD
    A["Generate / load QA dataset"] --> B["Split train / test"]
    B --> C["Fit TF-IDF vocabulary<br/>on train only"]
    C --> D["Train classifier<br/>gradient descent"]
    D --> E["Evaluate FP32 model<br/>accuracy, F1, latency"]
    E --> F["Quantize weights to int8<br/>per-row scale factors"]
    F --> G["Re-evaluate quantized model"]
    G --> H{"Accuracy drop<br/>acceptable?"}
    H -->|"Yes"| I["Serve quantized model privately"]
    H -->|"No"| J["Keep FP32 or use<br/>mixed precision"]
    I --> K["Cost crossover analysis<br/>vs hosted API"]
    J --> K
```

## 3. Sequence diagram

```mermaid
sequenceDiagram
    participant U as Researcher
    participant S as Private Model Service
    participant M as Quantized Model
    participant H as Human Reviewer

    U->>S: Question + abstract context
    S->>M: Encode + predict
    M-->>S: yes/no/maybe + confidence
    alt confidence high
        S-->>U: Answer with confidence
    else confidence low
        S->>H: Route for human review
        H-->>U: Reviewed answer
    end
    Note over S,M: No data leaves private infrastructure
```

## 4. Component map

| Component | File | Responsibility |
|---|---|---|
| Data | `src/medical_qa/data.py` | Synthetic PubMedQA-style generator |
| Model | `src/medical_qa/model.py` | TF-IDF + logistic regression |
| Quantization | `src/medical_qa/quantize.py` | Int8 weight compression |
| Evaluation | `src/medical_qa/evaluate.py` | Quality, latency, confidence, cost crossover |
| CLI | `src/medical_qa/cli.py` | Demo questions, FP32 or quantized |
| Tests | `tests/test_medical_qa.py` | Learning, quantization, crossover tests |

## 5. Production evolution path

```mermaid
flowchart LR
    V1["v1 (this repo)<br/>synthetic data<br/>TF-IDF classifier<br/>int8 simulation"]
    V2["v2<br/>real PubMedQA<br/>Qwen/Gemma + LoRA<br/>GGUF quantization"]
    V3["v3<br/>Ollama/vLLM serving<br/>calibration + review routing<br/>audit logging"]
    V1 --> V2 --> V3
```

The evaluation harness and crossover model carry over unchanged;
only the data and model implementation are swapped.
