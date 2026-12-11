"""Small trainable model: TF-IDF features + multinomial logistic regression.

This is the honest stand-in for a fine-tuned small language model.
The point of the project is the sovereign-AI workflow around the
model — train locally, quantize, serve privately, measure quality /
latency / cost against a hosted API — not the model architecture.
Gradient descent is implemented directly so there are no dependencies
and every step is inspectable.

Mapping to the production version:
- this classifier        -> Qwen/Gemma-class model + LoRA adapter
- full weight training   -> LoRA/QLoRA fine-tuning
- int8 weight quantize   -> GGUF/AWQ quantization for local serving
"""
from __future__ import annotations

import math
import re
from collections import Counter

LABELS = ["yes", "no", "maybe"]
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class TfidfVectorizer:
    def __init__(self, max_features: int = 800):
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: list[str]) -> "TfidfVectorizer":
        df: Counter = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        top = [t for t, _ in df.most_common(self.max_features)]
        self.vocab = {t: i for i, t in enumerate(top)}
        n = len(texts)
        self.idf = [math.log(1 + n / (1 + df[t])) for t in top]
        return self

    def transform_one(self, text: str) -> dict[int, float]:
        counts = Counter(t for t in tokenize(text) if t in self.vocab)
        vec = {self.vocab[t]: (1 + math.log(c)) * self.idf[self.vocab[t]]
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {i: v / norm for i, v in vec.items()}


class LogisticRegression:
    """Multinomial logistic regression over sparse TF-IDF features."""

    def __init__(self, n_features: int, lr: float = 0.5, epochs: int = 60,
                 l2: float = 1e-4):
        self.weights = [[0.0] * n_features for _ in LABELS]
        self.bias = [0.0] * len(LABELS)
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def _scores(self, x: dict[int, float]) -> list[float]:
        return [self.bias[k] + sum(self.weights[k][i] * v for i, v in x.items())
                for k in range(len(LABELS))]

    @staticmethod
    def _softmax(scores: list[float]) -> list[float]:
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]

    def fit(self, X: list[dict[int, float]], y: list[str]) -> "LogisticRegression":
        y_idx = [LABELS.index(label) for label in y]
        for _ in range(self.epochs):
            for x, target in zip(X, y_idx):
                probs = self._softmax(self._scores(x))
                for k in range(len(LABELS)):
                    grad = probs[k] - (1.0 if k == target else 0.0)
                    wk = self.weights[k]
                    for i, v in x.items():
                        wk[i] -= self.lr * (grad * v + self.l2 * wk[i])
                    self.bias[k] -= self.lr * grad
        return self

    def predict_proba(self, x: dict[int, float]) -> dict[str, float]:
        return dict(zip(LABELS, self._softmax(self._scores(x))))

    def predict(self, x: dict[int, float]) -> str:
        probs = self.predict_proba(x)
        return max(probs, key=probs.get)

    def n_parameters(self) -> int:
        return sum(len(w) for w in self.weights) + len(self.bias)
